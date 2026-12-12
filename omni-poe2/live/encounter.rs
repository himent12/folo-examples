//! Optional CPU critic trained on the current enemy layout. Uses boxes already decoded by the
//! detector, before HUD clipping. It has no temporal state and cannot issue inputs by itself.

use std::path::Path;

use folo_core::{Device, Tensor, no_grad, with_autocast};
use folo_omni::{OmniActorCritic, load_omni_actor_critic};
use folo_vision::nms::Detection;

use crate::{NUM_ACTIONS, action_space};

pub(super) const MAX_BOXES: usize = 24;
pub(super) const DIM: usize = 14;
type Error = Box<dyn std::error::Error>;

/// Each member uses independent initialization, the same feature ordering and raw input scale.
pub(super) struct EncounterPolicy(Vec<OmniActorCritic>);

impl EncounterPolicy {
    pub(super) fn load(dir: &Path, count: usize) -> Result<Self, Error> {
        if !(1..=3).contains(&count) {
            return Err("expected one to three encounter critics".into());
        }
        let mut models = Vec::with_capacity(count);
        for i in 1..=count {
            let file = dir.join("encounter_q").join(format!("{i}.folo"));
            let (model, meta) = load_omni_actor_critic(&file, Device::Cpu)?;
            if meta.action_space != action_space()
                || !meta.config.use_q_critic
                || meta.config.feature_dim != DIM
            {
                return Err(format!(
                    "{} needs {DIM} features and the PoE2 discrete Q action order",
                    file.display()
                )
                .into());
            }
            models.push(model);
        }
        Ok(Self(models))
    }

    pub(super) fn adjust(&self, features: [f32; DIM], scores: &mut [f32]) -> Result<(), Error> {
        let gate = ((features[0] - 0.14) / 0.21).clamp(0.0, 1.0);
        // No spatial support means no model evaluations or changes to the original policy.
        if gate == 0.0 || scores.len() != NUM_ACTIONS {
            return Ok(());
        }
        let _guard = no_grad();
        let input = Tensor::from_slice(&features, [1, DIM])?;
        let mut total = [0f32; NUM_ACTIONS];
        for model in &self.0 {
            let values = with_autocast(false, || model.predict_q_values(&input))?.to_vec::<f32>()?;
            if values.len() != NUM_ACTIONS {
                return Err("encounter critic returned the wrong number of actions".into());
            }
            for (sum, v) in total.iter_mut().zip(values) {
                *sum += v / self.0.len() as f32;
            }
        }
        blend(scores, total, gate);
        Ok(())
    }
}

fn blend(scores: &mut [f32], values: [f32; NUM_ACTIONS], gate: f32) {
    if values.iter().chain(scores.iter()).any(|v| !v.is_finite()) {
        return;
    }
    for (base, q) in scores.iter_mut().zip(values) {
        *base = (1.0 - 0.75 * gate) * *base + 0.75 * gate * q;
    }
    // A roll interrupts an attack. Require a margin for this decision only.
    scores[5] -= 0.20 * gate;
}

#[derive(Clone, Copy, Default)]
struct Enemy {
    x: f64,
    y: f64,
    r: f64,
    h: f64,
    score: f64,
    gate: f64,
}

/// Transform model pixels back to 16:9 screen geometry. Inference may reshape the input.
/// Live NMS provides descending confidence, capped at MAX_BOXES. Keep the strongest
/// representative of each center before choosing the nearest two confident enemies.
pub(super) fn encode(dets: &[Detection], width: f32, height: f32) -> [f32; DIM] {
    let (w, h) = (f64::from(width), f64::from(height));
    let mut enemies = [Enemy::default(); MAX_BOXES];
    let mut n = 0;
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return [0.0; DIM];
    }
    for d in dets.iter().take(MAX_BOXES) {
        if d.class != 1 || !d.score.is_finite() || d.score <= 0.14 {
            continue;
        }
        let b = &d.bbox;
        let x = ((f64::from(b.x1) + f64::from(b.x2)) * (0.5 / w) - 0.50) * (16.0 / 9.0);
        let y = (f64::from(b.y1) + f64::from(b.y2)) * (0.5 / h) - 0.45;
        let r = x.hypot(y);
        if !r.is_finite() || r > 0.85 || enemies[..n].iter().any(|e| (x - e.x).hypot(y - e.y) < 0.045) {
            continue;
        }
        let score = f64::from(d.score);
        enemies[n] = Enemy {
            x,
            y,
            r,
            h: ((f64::from(b.y2) - f64::from(b.y1)) / h).max(0.),
            score,
            gate: ((score - 0.12) / 0.33).clamp(0., 1.),
        };
        n += 1;
    }
    summarize(&enemies[..n]).map(|x| x as f32)
}

fn gaussian(r: f64, sigma: f64) -> f64 {
    let t = r / sigma;
    (-(t * t)).exp()
}

fn summarize(enemies: &[Enemy]) -> [f64; DIM] {
    let mut f = [0.0f64; DIM];
    let (mut nearest, mut second, mut fallback) = (None::<&Enemy>, None::<&Enemy>, None::<&Enemy>);
    for e in enemies {
        if e.r <= 0.60 {
            if e.score >= 0.30 {
                if nearest.is_none_or(|a| e.r < a.r) {
                    second = nearest;
                    nearest = Some(e);
                } else if second.is_none_or(|b| e.r < b.r) {
                    second = Some(e);
                }
            } else if fallback.is_none_or(|b| e.score > b.score || (e.score == b.score && e.r < b.r)) {
                fallback = Some(e);
            }
        }
        if e.r < 0.20 {
            f[6] += e.gate;
        }
        if e.r < 0.53 {
            f[7] += e.gate;
        }
        if e.r < 0.16 {
            f[8] = f[8].max(e.h * e.gate);
        }
        f[10] += e.gate * gaussian(e.r, 0.16);
        f[11] += e.gate * gaussian(e.r, 0.40);
        let pressure = e.gate * gaussian(e.r, 0.30) / (e.r + 0.05);
        f[12] += pressure * e.x;
        f[13] += pressure * e.y;
    }
    let proximity = |e: &Enemy| e.gate * (1. - e.r / 0.55).clamp(0., 1.);
    if let Some(e) = nearest.or(fallback) {
        f[0] = e.score;
        f[1] = e.gate * e.x / (e.r + 1.0e-4);
        f[2] = e.gate * e.y / (e.r + 1.0e-4);
        f[3] = proximity(e);
        f[4] = e.gate * gaussian(e.r, 0.16);
        f[5] = e.gate * e.h;
    }
    f[6] /= 4.0;
    f[7] /= 6.0;
    f[9] = second.map_or(0.0, proximity);
    for (v, scale) in f[10..].iter_mut().zip([3.0, 4.0, 2.0, 2.0]) {
        *v = (*v / scale).tanh();
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_vision::boxes::Xyxy;

    #[test]
    fn matches_training_features_after_resizing_and_mirroring() {
        // Hand fixture includes two overlapping proposals and a third, weak enemy.
        let raw = [
            (131., 91., 145., 119., 0.8),
            (130., 92., 146., 120., 0.7),
            (93., 111., 107., 139., 0.5),
            (118., 120., 138., 144., 0.225),
        ];
        let reference = [
            0.8,
            0.8662924,
            -0.49703526,
            0.8544312,
            0.77849495,
            0.109375,
            0.57954544,
            0.38636363,
            0.109375,
            0.6396783,
            0.39778656,
            0.4724353,
            -0.0046013463,
            -0.0067139342,
        ];
        for (w, h) in [(256., 256.), (512., 288.), (448., 448.)] {
            for flip in [true, false] {
                let boxes = raw.map(|(l, t, r, b, score)| {
                    let (l, r) = if flip { (256. - r, 256. - l) } else { (l, r) };
                    Detection {
                        class: 1,
                        score,
                        bbox: Xyxy::new(l * w / 256., t * h / 256., r * w / 256., b * h / 256.),
                    }
                });
                for (j, (got, want)) in encode(&boxes, w, h).into_iter().zip(reference).enumerate() {
                    let expected = if flip && matches!(j, 1 | 12) { -want } else { want };
                    assert!((got - expected).abs() < 1e-6, "feature {j}: {got} vs {expected}");
                }
            }
        }
    }

    #[test]
    fn non_enemies_and_noise_cannot_override_the_base_policy() {
        let mut sample = Detection { class: 0, score: 0.94, bbox: Xyxy::new(128., 100., 148., 135.) };
        assert_eq!(encode(&[sample], 256., 256.), [0.; DIM]);
        sample.class = 1;
        for bad in [0.14, 0.12, f32::NAN] {
            sample.score = bad;
            assert_eq!(encode(&[sample], 256., 256.), [0.; DIM]);
        }
        sample.score = 0.24;
        assert_eq!(encode(&[sample], 256., 256.)[0], 0.24);
        let mut scores = [0.5; NUM_ACTIONS];
        blend(&mut scores, [f32::NAN; NUM_ACTIONS], 1.);
        blend(&mut scores, [1.; NUM_ACTIONS], 0.);
        assert_eq!(scores, [0.5; NUM_ACTIONS]);
        blend(&mut scores, [1.; NUM_ACTIONS], 1.);
        assert_eq!(scores[0], 0.875);
        assert!((scores[5] - 0.675).abs() < 1e-6);
    }
}
