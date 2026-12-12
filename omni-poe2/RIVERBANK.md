# Riverbank field guide

The starter Monk profile reads a 16:9 screen. It combines FOLO detections and action
scores with the current corner map, enemy outlines, life bars, flask level and quest HUD.
You can inspect its decisions on a recording before using a game window. The examples
below run from the repository root.

## Replay a clip

Build the matching engine and put your detector (`omni_poe2.folo`) and spatial policy
(`omni_actor_critic_poe2.folo`) in `work-omni-poe2/out`. The optional encounter critics
are trained separately. This repository contains no private gameplay or checkpoints.

```sh
cargo build --release --bin omni-poe2
python omni-poe2/scripts/live_poe2_hud.py \
  --exe target/release/omni-poe2 --work-dir work-omni-poe2 --out-subdir out \
  --video riverbank.mp4 --headless-out decisions.mp4 --policy-audit \
  --campaign-step a1_riverbank --build ice_strike_monk --move-style wasd \
  --mode hybrid --enemy-proposals
```

On Windows use the path to `omni-poe2.exe`. Replay never sends desktop input. The audit
counts unique model recommendations before the campaign layer applies movement and
survival rules. Use the overlay to inspect the final decision. An offline replay cannot
tell you how a monster would have reacted to a different move.

For a live **read-only** HUD replace the three video and audit options with
`--window "Path of Exile 2"`. On Windows, `--native-window` uses the selected window
with Windows Graphics Capture. Keep the corner map visible, use the standard HUD in
Windowed Fullscreen and enable enemy mini life bars. The tests use a 60 FPS foreground
cap. The HUD leaves game settings alone.

Desktop control is a separate opt-in (`--enable-control`) for an authorized environment.
Check the rules of the game or service first. Control starts disarmed. **F8** toggles it,
**F9** and **Esc** release it. The game can also bind F8 to a screenshot. Keep the game
in the foreground and supervise the run. Releasing controls does not pause the game.
The expected bindings are WASD, basic attack on the left mouse button and life flask
on **1**. The optional Falling Thunder action expects that skill on the right mouse
button and checks its icon. The controller does not spend passive points.

Window control uses the original capture time for the input deadline, including time
spent in inference. With the default 150 ms budget, a result arriving after 140 ms
has only 10 ms left. Held inputs, glides and cached targets share that deadline.
Moving a target with camera motion does not refresh its timestamp. A late scan is
discarded before the controller commits an interaction or advances the quest.
Flask and dodge cooldowns start when the input backend accepts a press. A failed
tutorial roll can retry while the prompt is visible. Pausing clears old life
readings while preserving the cooldown of a successful flask press.

## What to look for

| HUD state | Controller behavior |
| --- | --- |
| `EXPLORE` | Tracks the pin and map scroll, then searches connected floor toward a cyan frontier. Bright blue checkpoint icons are excluded. |
| `COMBAT` | Approaches a likely enemy and checks aim before attacking. A weak proposal needs additional evidence. A bar or outline can immediately restore a target previously judged stationary. |
| `EVADE` | Looks for open space across a quill volley or Miller windup. A crowd roll needs a learned vote and distinct close enemies. |
| `LOW LIFE` | Pauses inputs when the flask appears depleted and no useful escape is visible. Check the HUD before resuming. |
| `MAP WAIT` | Stops route movement when a map fix is missing or the recorded trail ends. Check the corner map and route. |
| `INTERACT` | Waits for an eligible label and safe approach. The encampment nameplate becomes relevant after the boss bar disappears. |
| `TRANSITION`, `TOWN` | Suspends inputs during loading and area confirmation, then in town. A vanished boss bar alone cannot complete the step. |

The combat tracker compares potential targets with nearby terrain after camera
alignment. It remembers up to eight recent kills as the camera moves. A model box
over a rigid patch near a recent kill can prompt a hover, but the Monk won't chase
it or count it toward a crowd. The same check runs before choosing the Miller from
large boxes, so a fading minion cannot hide a different boss candidate. A new
outline or health bar can restore a target.
The comparison needs distinct earlier scans, even when scans slow to about four
per second. A still, unhighlighted enemy can be missed. Flash effects, a customized
HUD, occlusion, or a dark overlay can also hide cues. A visible dry bottle only says
that there is no usable dose. It does not reveal the exact remaining charge count.

During the Miller fight the Monk can circle a confirmed target while striking.
A crimson warning starts a sidestep. The controller aims to roll about 1.2 seconds
after a close warning or 0.8 seconds after a distant warning, provided the map still
shows an open lane. Range is a guess about which attack is coming. The tutorial
prompt takes priority and requests an immediate roll. Ordinary swings can arrive
without a warning, so the Monk also watches the time spent in close contact and
the time since the last hit. These timings can miss, especially in a crowd.

The Monk reserves healing for life below 57.4% during the fight. It allows
2.6 seconds for a dose to work, shortened to 1.26 seconds below 29% life.
Falling Thunder needs a safe opening, enough mana and a current target near
the Miller. A new warning interrupts the cast. The boss bar reader checks
both HUD layouts in case a flask notification hides the usual layout cues.

When a Porcupine Crab fires, the Monk can react to the windup or to a burning
quill in flight. The tracker compares successive views after accounting for camera
movement. It checks the shape, direction and bright end of a streak and discounts
stationary fire and lightning flashes. A roll needs room across the firing line.
A tree can intercept a shot after the roll begins. Point-blank shots can land
between two scans, and evasion can interrupt an attack.

With `--campaign-ocr`, the campaign tracker waits for two matching area readings.
The HUD can read the area in a confirmed town while input stays paused. A loading
screen, death or interrupted confirmation clears pending readings. Keep the area
text visible. A capture interruption clears pending votes. If a model result expires
during the scan, the controller can still read the current pixels after discarding
the old predictions. Confirmed town arrival pauses the starter route even with
OCR off. This stop survives loading, capture interruptions, Space and toggling
the macro. Press N to advance one campaign step. To replay Riverbank after
reaching town, press G and return to Riverbank manually. This also works with
OCR off. Inputs stay paused until two consecutive readings show a
combat HUD. The HUD alone cannot identify which combat area you entered.
With `--no-gui`, focus the interactive terminal to use N and G. On non-Windows
terminals, press Enter after the letter. Redirected input cannot change steps.

## Return along a route

Record a continuous walk showing the corner map. Trim out loading, menus and cuts.
The builder samples about ten maps per second and rejects discontinuities.

```sh
python omni-poe2/scripts/build_poe2_trail.py walk.mp4 coast.npz --start 1 --end 12
```

Pass `--follow-trail coast.npz` with the Riverbank step, Monk build and WASD options
above. Add `--reverse-trail` to walk in reverse. The archive stores map positions and
wall masks. Use the same map layout for recording and playback. Both the inset and
corner layouts can localize against the trail. The inset has no terrain layer for
additional crossing checks. The controller uses current map geometry, so a new instance
may require a new recording. Combat and immediate survival take priority over travel.
Guided travel skips world-label interactions. End the guided session before asking
the controller to approach a chest or the encampment gate.

## Train and use the encounter policy

The optional CPU policy learns a score for each of the eight PoE2 actions. Its inputs
come from boxes already decoded by the engine. It can change how the base policy
ranks actions, but the controller still checks the current screen. The base model can
run independently with `--encounter-q 0` (the default).

Provide one JSON object per line in `scenes.jsonl`. The following rows illustrate the
schema. They are too few for a useful model.

```jsonl
{"clip":"beach-a","split":"train","size":[512,288],"detections":[{"class":1,"score":0.87,"x1":226,"y1":104,"x2":250,"y2":155}],"values":[1.2,0,0,0.25,0,-0.4,0,0],"weight":1}
{"clip":"beach-b","split":"val","size":[512,288],"detections":[],"values":[0,0.2,0,0,0.8,-0.4,0,0]}
```

- Use separate recordings for training, validation and final testing. All variants of
  one recording belong to the same split. The loader rejects a clip shared between
  training and validation. Reserve final test clips outside this file.
- Supply post-NMS predictions in model pixels before clipping and the corresponding
  `[width,height]`. Keep weak class-1 detections above 0.14. The trainer sorts by
  score, then uses the same 24-box limit, deduplication and [14 features](live/encounter.rs)
  as live inference. A simulator can supply `features` directly in place of `size`
  and `detections`.
- Give the teacher's return for **every** action in this order — hold/attack, north,
  south, west, east, dodge, skill, flask. Use consistent reward units with the base
  policy. A logged action cannot supply its own counterfactual outcomes. Keep ground
  truth on the teacher side. The optional nonnegative training weight defaults to 1.

```sh
cargo run --release --bin omni-poe2 -- train-encounter \
  --scenes scenes.jsonl --work-dir work-omni-poe2 --out-subdir out --member 1 --steps 150
```

This fits a small full-batch CPU model. It estimates means and scales on training rows
only, uses two distributional Q critics and a soft teacher for the actor, and folds
normalization into a separate F32 export. Validation measures the mean loss in teacher
return from choosing the model's action, counts best-action matches, and compares
actor probabilities and Q scores before and after export. The run rejects nonfinite
results and absolute export differences above `0.001`. It uses the final step without
early stopping.

The resulting `out/encounter_q/1.folo` is loaded with `--encounter-q 1`. Train members
2 and 3 with the corresponding `--member` flags to average three independent
initializations (`--encounter-q 3`). The default seeds are 295, 519 and 853. An
existing member is protected even if two runs finish together. The trainer publishes
a complete checkpoint with a hard link in the output directory. Use a filesystem
that supports hard links and a new output directory for another experiment. Encounter scoring requires an actor-critic and a
reflex, hybrid or fast session. There is no online training during play.

## Compare starter Monk equipment

For the quarterstaff route, set `--build ice_strike_monk --level 2` to match a level-two Monk.
The starter profile covers levels 1–19. The controller expects Quarterstaff Strike on the left
mouse button and Falling Thunder on the right once it is socketed. The advisor can suggest a
direction on the tree. It never spends points, equips items, trades or changes key bindings.

Copy a weapon tooltip in the game and save the text in a file. Compare it with a second
tooltip from your equipped weapon, or omit `--equipped` to use the plain level-appropriate base.
This command works offline without a game window, weights directory or GPU.

```sh
python omni-poe2/scripts/live_poe2_hud.py --build ice_strike_monk --level 4 \
  --score-item drop.txt --equipped current.txt
python omni-poe2/scripts/fit_poe2_starter.py
```

The second command reproduces the six quarterstaff weights in `poe2_builds.json`.
The model learns from 6,144 simulated pairs on Wrapped and Long bases. It predicts which of two
weapons clears the same set of enemies faster with basic attacks and an optional uncharged slam.
The simulator varies resistances, enemy health, attack windows and passive bonuses. The modifier
distributions and recovery costs are assumptions. The comparison uses the displayed DPS and speed
so a local attack speed modifier is counted once. Scores between 40 and 60 are close calls.
A level warning takes precedence. Check attributes, sockets and unique effects manually.

On 1,536 fresh pairs using the held-out Gothic base, the scorer agreed with the simulator
1,505 times. Ranking by total DPS alone agreed 1,486 times. This measures how well the small
model reproduces the simulator. There is no evidence yet for a corresponding win rate in game.
Armour and passive suggestions remain curated. In particular, check for life, resistance and
movement modifiers on early drops, and consider Attack Damage toward Flow Like Water for this route.

The 1.0 references are [quarterstaff bases](https://pathofmuffins.com/items/class/warstaff),
[Quarterstaff Strike](https://poe2db.tw/us/Quarterstaff_Strike),
[Falling Thunder](https://poe2db.tw/us/Falling_Thunder),
[Flow Like Water](https://pathofmuffins.com/passives/shadow_monk_notable1) and
[Tempest Bell](https://pathofmuffins.com/gems/tempest-bell). The equipment priorities draw on the
[Monk levelling guide](https://mobalytics.gg/poe-2/builds/monk-leveling-asmodeus).

## Check the controller locally

```sh
cargo test --bin omni-poe2
python -B -m unittest discover -s omni-poe2/scripts -p 'test_live*.py'
```
