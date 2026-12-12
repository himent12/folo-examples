//! Offline CPU distillation of a small, optional Q policy from fully scored encounters.
//! Keep clips disjoint and use only detector outputs (or the same 14 simulated features) as input.
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
};

use folo_core::{Tensor, no_grad, rng::Rng};
use folo_nn::{
    Module,
    optim::{AdamW, GradAccumulator, Optimizer, StandardGroups},
};
use folo_omni::{
    OmniActorCritic, OmniActorCriticConfig, OmniCriticAgg, OmniRlFeatureMode,
    write_omni_actor_critic_to_bytes,
};
use folo_vision::nms::Detection;
use folo_world::{SymlogTwoHot, WorldActionConfig};
use serde::Deserialize;
use serde_json::json;

use super::encounter::{DIM, encode};
use crate::{
    NUM_ACTIONS, action_space, parse_arg, parse_arg_str, validate_known_flags, validate_subdir_name,
    work_dir_from_args,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Features = [f32; DIM];
type Values = [f32; NUM_ACTIONS];

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Split {
    Train,
    Val,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scene {
    clip: String,
    split: Split,
    values: Values,
    weight: Option<f32>,
    features: Option<Features>,
    size: Option<[u32; 2]>,
    detections: Option<Vec<Detection>>,
}

struct Example {
    features: Features,
    values: Values,
    weight: f32,
}

#[derive(Default)]
struct Dataset {
    train: Vec<Example>,
    val: Vec<Example>,
}

impl Scene {
    fn example(self) -> Result<Example> {
        let features = match (self.features, self.size, self.detections) {
            (Some(x), None, None) => x,
            (None, Some([w, h]), Some(mut boxes)) if w > 0 && h > 0 => {
                for det in &boxes {
                    let b = &det.bbox;
                    if !(0.0..=1.0).contains(&det.score)
                        || ![b.x1, b.y1, b.x2, b.y2].iter().all(|x| x.is_finite())
                        || b.x2 <= b.x1
                        || b.y2 <= b.y1
                        || det.class as usize >= crate::NUM_CLASSES
                    {
                        return Err("invalid detector record".into());
                    }
                }
                boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
                encode(&boxes, w as f32, h as f32)
            }
            _ => {
                return Err("provide either features or detections and a positive [width,height]".into());
            }
        };
        let weight = self.weight.unwrap_or(1.0);
        if !features.iter().chain(&self.values).all(|v| v.is_finite()) || !weight.is_finite() || weight < 0. {
            return Err("expected finite scores and features and a nonnegative finite weight".into());
        }
        Ok(Example { features, values: self.values, weight })
    }
}

fn read_scenes(reader: impl BufRead) -> Result<Dataset> {
    let mut data = Dataset::default();
    let mut clips = HashMap::new();
    for (i, line) in reader.lines().enumerate() {
        let n = i + 1;
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let scene: Scene = serde_json::from_str(&line).map_err(|e| format!("scene {n}: {e}"))?;
        let clip = scene.clip.trim();
        if clip.is_empty() || clips.insert(clip.to_owned(), scene.split).is_some_and(|s| s != scene.split) {
            return Err(format!("scene {n}: use nonempty clip names and disjoint train/val clips").into());
        }
        let dest = match scene.split {
            Split::Train => &mut data.train,
            Split::Val => &mut data.val,
        };
        dest.push(scene.example().map_err(|e| format!("scene {n}: {e}"))?);
    }
    if data.val.is_empty() || !data.train.iter().any(|r| r.weight > 0.0) {
        return Err("need training examples with positive weight and a held-out validation clip".into());
    }
    Ok(data)
}

fn statistics(rows: &[Example]) -> (Features, Features) {
    let mut mean = [0f64; DIM];
    let mut m2 = [0f64; DIM];
    for (i, row) in rows.iter().enumerate() {
        for (j, &x) in row.features.iter().enumerate() {
            let x = f64::from(x);
            let delta = x - mean[j];
            mean[j] += delta / (i + 1) as f64;
            m2[j] += delta * (x - mean[j]);
        }
    }
    (mean.map(|x| x as f32), m2.map(|x| (x / rows.len() as f64).sqrt().max(0.01) as f32))
}

fn inputs(rows: &[Example], mean: &Features, std: &Features) -> Result<Tensor> {
    let mut x = Vec::with_capacity(rows.len() * DIM);
    for row in rows {
        for (j, &v) in row.features.iter().enumerate() {
            x.push((v - mean[j]) / std[j]);
        }
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err("normalizing features overflowed".into());
    }
    Ok(Tensor::from_vec(x, [rows.len(), DIM])?)
}

fn train(rows: &[Example], x: &Tensor, seed: u64, steps: usize) -> Result<OmniActorCritic> {
    let n = rows.len();
    let y = Tensor::from_vec(rows.iter().flat_map(|r| r.values).collect(), [n, NUM_ACTIONS])?;
    let weights = Tensor::from_vec(rows.iter().map(|r| r.weight).collect(), [n])?;
    let cfg = OmniActorCriticConfig {
        action: WorldActionConfig::Discrete { num_actions: NUM_ACTIONS },
        feature_mode: OmniRlFeatureMode::GeoSpatial,
        feature_dim: DIM,
        hidden_dim: 64,
        num_layers: 2,
        num_critics: 2,
        use_q_critic: true,
        critic_agg: OmniCriticAgg::Mean,
        twohot: SymlogTwoHot::new(33, 1.4)?,
        ..Default::default()
    };
    let ac = OmniActorCritic::new(cfg, &mut Rng::seed(seed))?;
    let groups = |m: &dyn Module| StandardGroups::from_module(m).into_groups(0.003, 0.9, 0.001);
    let mut params = ac.actor.parameters();
    params.extend(ac.critic_parameters());
    let mut optim_groups = groups(&ac.actor);
    let mut critics = groups(ac.active_critics_module());
    for group in &mut critics {
        group.name = format!("critic.{}", group.name);
        for (name, _) in &mut group.params {
            *name = format!("critic.{name}");
        }
    }
    optim_groups.extend(critics);
    let mut opt = AdamW::new(optim_groups)?;
    let mut accum = GradAccumulator::new(&params);
    for i in 0..steps {
        let (actor, q) = ac.distill_action_values(x, &y, 0.19, Some(&weights))?;
        let total = actor.add(&q)?;
        let grads = total.backward()?;
        accum.add(&grads)?;
        if !accum.unscale_clip(1., 5.)? {
            return Err(format!("non-finite gradient at step {}", i + 1).into());
        }
        opt.step(&accum)?;
        accum.zero();
    }
    ac.ema_update_targets(1.)?;
    Ok(ac)
}

fn validate_export(
    model: &OmniActorCritic,
    folded: &OmniActorCritic,
    rows: &[Example],
    mean: &Features,
    std: &Features,
) -> Result<serde_json::Value> {
    let _guard = no_grad();
    let mut max_err = 0.0f32;
    let mut regret = 0f64;
    let mut matches = 0;
    // Bound validation memory even when a long replay is used for calibration.
    for chunk in rows.chunks(256) {
        let x = inputs(chunk, mean, std)?;
        let raw = inputs(chunk, &[0.; DIM], &[1.; DIM])?;
        let q = folded.predict_q_values(&raw)?.to_vec::<f32>()?;
        let pi = folded.forward_actor(&raw)?.discrete_probs()?.to_vec::<f32>()?;
        let reference = model.predict_q_values(&x)?.to_vec::<f32>()?;
        let probs = model.forward_actor(&x)?.discrete_probs()?.to_vec::<f32>()?;
        for (&a, &b) in q.iter().chain(&pi).zip(reference.iter().chain(&probs)) {
            let err = (a - b).abs();
            if !err.is_finite() || err > 1e-3 {
                return Err(format!("unsafe normalization fold: error {err}").into());
            }
            max_err = max_err.max(err);
        }
        for (values, r) in q.as_chunks::<NUM_ACTIONS>().0.iter().zip(chunk) {
            let best = (1..NUM_ACTIONS).fold(0, |i, j| if values[j] > values[i] { j } else { i });
            let optimum = r.values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            matches += usize::from(optimum == r.values[best]);
            regret += f64::from(optimum) - f64::from(r.values[best]);
        }
    }
    Ok(
        json!({"held_out":rows.len(),"best_action_matches":matches,"mean_regret":regret/rows.len() as f64,"max_fold_error":max_err}),
    )
}

// A concurrent run may finish after the early existence check. Only link the
// complete file into place, and never fall back to a replacing rename.
fn publish_member(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let stage = path.with_extension(format!("{}.part", std::process::id()));
    let mut file = File::create_new(&stage)?;
    let written = file.write_all(bytes).and_then(|_| file.sync_all());
    drop(file);
    let published = written.and_then(|_| fs::hard_link(&stage, path));
    let cleanup = fs::remove_file(stage);
    published.and(cleanup)
}

/// Fit a numbered encounter critic on CPU. Validation never selects a checkpoint.
pub fn run(args: &[String]) -> Result<()> {
    validate_known_flags(
        args,
        &["--work-dir", "--out-subdir", "--scenes", "--member", "--steps", "--seed"],
        &[],
    )?;
    let scenes = PathBuf::from(parse_arg_str(args, "--scenes")?.ok_or("expected --scenes <file.jsonl>")?);
    let member = parse_arg(args, "--member", 1usize)?;
    let steps = parse_arg(args, "--steps", 150usize)?;
    if !(1..=3).contains(&member) || steps == 0 {
        return Err("use --member 1..3 and a positive step count".into());
    }
    let seed = parse_arg(args, "--seed", [295_u64, 519, 853][member - 1])?;
    let folder = validate_subdir_name(
        "--out-subdir",
        &parse_arg_str(args, "--out-subdir")?.unwrap_or_else(|| "out".into()),
    )?;
    let dir = work_dir_from_args(args)?.join(folder).join("encounter_q");
    let path = dir.join(format!("{member}.folo"));
    if path.try_exists()? {
        return Err(format!("{} already exists, use a fresh output directory", path.display()).into());
    }
    let data = read_scenes(BufReader::new(File::open(scenes)?))?;
    let (mean, std) = statistics(&data.train);
    let x = inputs(&data.train, &mean, &std)?;
    let ac = train(&data.train, &x, seed, steps)?;
    let folded = ac.with_folded_input_normalization(&mean, &std)?;
    let metrics = validate_export(&ac, &folded, &data.val, &mean, &std)?;
    let report = json!({"method":"encounter_q","seed":seed,"member":member,"steps":steps,"train":data.train.len(),"validation":metrics});
    std::fs::create_dir_all(&dir)?;
    let bytes = write_omni_actor_critic_to_bytes(&folded, &action_space(), Some(report.clone()))?;
    publish_member(&path, &bytes)?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(split: &str, clip: &str, score: f32) -> serde_json::Value {
        json!({"clip":clip,"split":split,"size":[512,288],"detections":[
            {"x1":224.,"x2":250.,"y1":100.,"y2":160.,"class":1,"score":score}],
            "values":[1.,0.,0.,0.,0.,-1.,0.,0.]})
    }

    #[test]
    fn split_and_scale_use_training_clips_only() {
        let a = sample("train", "t", 0.65);
        let b = sample("val", "v", 0.85);
        let data = read_scenes(format!("{a}\n{b}").as_bytes()).unwrap();
        let (mean, std) = statistics(&data.train);
        assert_eq!(mean[0], 0.65);
        assert_eq!(std, [0.01; DIM]);
        assert_eq!(data.val[0].features[0], 0.85);
        let conflict = sample("val", "t", 0.9);
        assert!(read_scenes(format!("{a}\n{conflict}").as_bytes()).is_err());
        for (field, value) in [
            ("weight", json!(-1.)),
            ("size", json!([0, 512])),
            ("features", json!(vec![0.0f32; DIM])),
            ("values", json!([1.])),
        ] {
            let mut bad = a.clone();
            bad[field] = value;
            assert!(read_scenes(format!("{bad}\n{b}").as_bytes()).is_err());
        }
    }

    #[test]
    fn concurrent_exports_publish_only_one_complete_member() {
        let td = folo_test_support::TestDir::new("poe2-concurrent-member");
        let path = td.path().join("1.folo");
        let a = vec![1; 32768];
        let b = vec![2; 32768];
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| publish_member(&path, &a));
            let second = publish_member(&path, &b);
            let first = writer.join().unwrap();
            assert_ne!(first.is_ok(), second.is_ok());
            assert_eq!(fs::read(&path).unwrap(), if first.is_ok() { &a } else { &b }.as_slice());
        });
        assert_eq!(fs::read_dir(td.path()).unwrap().count(), 1);
        assert_eq!(publish_member(&path, b"replacement").unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&path).unwrap().len(), 32768);
    }

    #[test]
    fn trained_member_reloads_in_live_policy() {
        let td = folo_test_support::TestDir::new("poe2-train-encounter");
        let path = td.path().join("input.jsonl");
        let a = sample("train", "one", 0.65);
        let b = sample("val", "two", 0.66);
        let c = json!({"clip":"sim","split":"train","features":vec![0.0f32;DIM],"values":[0.,0.,0.,1.,0.,0.,0.,0.]});
        std::fs::write(&path, format!("{a}\n{b}\n{c}\n")).unwrap();
        let args =
            ["--work-dir", td.path().to_str().unwrap(), "--scenes", path.to_str().unwrap(), "--steps", "2"]
                .map(str::to_owned);
        run(&args).unwrap();
        assert!(run(&args).is_err());
        let policy = crate::live::encounter::EncounterPolicy::load(&td.path().join("out"), 1).unwrap();
        let mut scores = [0.; NUM_ACTIONS];
        let mut x = [0.; DIM];
        x[0] = 0.6;
        policy.adjust(x, &mut scores).unwrap();
        assert!(scores.iter().all(|x| x.is_finite()));
        assert!(scores.iter().any(|&x| x != 0.));
    }
}
