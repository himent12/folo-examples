# Courtside · FOLO-Omni sports camera

Turn one stationary, wide basketball recording into a clean 1280×720 H.264 program, a side-by-side
review monitor and a replayable log of camera decisions. Run [the Colab notebook](courtside.ipynb)
on a fresh NVIDIA L4 runtime. It downloads real clips and trains the models. Stop the runtime when done.

## What the camera sees

Every fifth frame at 29.97 fps, a joint FOLO-Omni Nano model reads the court at 320×96. Its temporal
detector supplies current players and a one-step forecast. On 4K footage a ball can shrink to three
pixels. A second, vision-only Omni Nano scans overlapping tiles, including the sidelines, at 192×192.
The tracker scores recent motion and discounts recurring stationary candidates. A ball held still for
several seconds can be lost. The camera keeps following the players when the ball is uncertain.

The director smooths the player center, gives moving play extra room, and limits pan and zoom speed.
The controller only sees current and earlier model outputs. It does not see test labels or future video.
The pipeline runs offline. The overview CLI stages sampled frames on disk and the tile pass adds
27 images per sample at the default settings. Use short constant-frame-rate recordings with no cuts.

## Run locally

Use Python 3.10+, FFmpeg with libx264, and the [FOLO CLI revision used for this run](https://github.com/himent12/folo/tree/d26acb00f531dad6e71196b5336cae51ea53d2e6)
built with `cargo build --release -p folo-cli`. Put `folo` on PATH. Run from this repository's root.
Training requires the GPU. Both inference commands accept `--device cpu` and `--folo PATH`.
The example uses the system FFmpeg or the bundled binary from imageio-ffmpeg.

```sh
python -m pip install numpy opencv-python-headless pyarrow imageio-ffmpeg
python -m unittest discover -s omni-camera
mkdir work-courtside
cd work-courtside
python ../omni-camera/teamtrack.py
python ../omni-camera/train.py --stage boxes
python ../omni-camera/tiles.py
```

An optional `python ../omni-camera/mine.py` run samples the training videos again, pairs false
detections with empty labels and fine-tunes the ball detector. This reduced the number of correct
ball localizations on both tuning clips, so the default uses the original spotter.
The optional `train.py --stage context` experiment enlarges the tiny training boxes to 12×12 model
pixels. It changes the validation targets too, so compare positions on untouched test clips.

```sh
python ../omni-camera/detect.py Q4_side_570-600.mp4 dual/weights/best.folo overview.json
python ../omni-camera/tiles.py --video Q4_side_570-600.mp4 --log overview.json --output combined.json
python ../omni-camera/render.py Q4_side_570-600.mp4 combined.json out --review --truth truth3.json
python ../omni-camera/replay.py combined.json --truth truth3.json
```

For a different recording, omit `--truth` and set `--roi LEFT TOP RIGHT BOTTOM` on `detect.py` to the
court bounds in fractions of the original frame. The default is the TeamTrack sideline view. Use a
fresh output directory per game. For the overview-only baseline, render `overview.json` directly.
To measure the effect of temporal inference, rerun detection with `--no-fusion --no-forecast`.

## Inspect a failure

- **program.mp4** contains the camera crop at source cadence and the first audio track if present.
- **review.mp4** shows the original, crop, last sampled player boxes as dots, one-step forecasts, zoom
  and ball status. Green indicates the next sample. Amber indicates the accepted ball candidate.
- **camera.jsonl** has one record per source frame. The crop is normalized left, top, right, bottom.
- **metrics.json** lists the frames with uncertain tracking. With labels it includes missed ball frames,
  coverage of player and ball centers, and a fixed camera at the same mean crop width. Lookahead-off
  keeps the temporal detector and velocity controller. Forecast error compares horizontal group position
  at the next sample to copying the current estimate, on matched samples with at least three detections.
  Ball localization counts accepted centers within 1% of the source width in Euclidean pixels, on labeled
  inference samples. Coverage can be high when direct localization fails.

## Data and scope

Credit to the [TeamTrack authors](https://atomscott.github.io/TeamTrack/) and
[TrackBench mirror](https://huggingface.co/datasets/trackbench/teamtrack/tree/284b3fc7318da887b4eefbeb935c23f2605c4008).
See the [paper](https://arxiv.org/abs/2404.13868) and follow the dataset terms. No footage or weights
are committed. The selected side-view clips label all eleven tracks as people. Track 10 follows the
ball in these clips. The loader checks the size convention before using it.

Four Q2 clips supply 720 sampled training frames. Q4 270–300 is validation. The three original test files use
Q4 510–540, 480–510 and 570–600, with `truth.json`, `truth2.json` and `truth3.json` respectively.
Each truth file carries the video SHA-256 and maps zero-based frame numbers to pixel `[x, y, width, height, class]` boxes with
0 for player and 1 for ball. We used the first two test clips to tune the camera and reserved the
third for a final check. All three share the training venue. Other courts, sports, lighting and
camera placements need their own evaluation.

## Recorded L4 run

On a Colab L4, the joint overview reached 0.4823 validation mAP50 after 14 epochs. The separate
ball detector reached 0.6362 validation mAP50 on ball and background patches. That patch score
does not measure full-frame recall. At a detection threshold of 0.4 with the original tile model,
the held-out Q4 570-600 clip gave the following results.

| Measurement | Result |
|---|---:|
| Ball center inside program crop | 900 / 900 frames |
| Ball center inside fixed crop of equal mean width | 762 / 900 frames |
| Average fraction of source width shown | 52.6% |
| Labeled player centers inside program crop | 96.7% |
| Accepted ball estimates within 38.4 source pixels | 140 / 180 samples |
| All accepted ball estimates | 158 / 180 samples |

The player-group forecast erred by 2.54% of source width on average at the next sample, compared
with 2.02% for copying the current prediction over 179 paired samples. The experiment gives no
evidence of a group anticipation advantage here. See [forecasting](https://github.com/himent12/folo/issues/1133),
[tiny ball detection](https://github.com/himent12/folo/issues/1131) and
[streaming input](https://github.com/himent12/folo/issues/1132) for follow-up work.

## Higher quality offline replay

The optional second pass uses a 640×192 overview and two tile models. It doubles the number
of tile evaluations to 54 per sample. The motion model sees red and green plus blue mixed
with the absolute change in luminance over the last two source frames. It can miss a stationary
ball. The RGB pass supplies a second estimate. Agreement within 0.5% of frame width helps
start a track. A nearby weaker candidate can keep it going. Use footage close to 30 fps.

After training the base models above, run these commands in the same working folder.

```sh
python ../omni-camera/train.py --stage wide
python ../omni-camera/tiles.py --motion
python ../omni-camera/detect.py Q4_side_570-600.mp4 widefit/weights/best.folo wide.json --wide --max-det 300
python ../omni-camera/tiles.py --video Q4_side_570-600.mp4 --log wide.json --output rgb.json
python ../omni-camera/tiles.py --video Q4_side_570-600.mp4 --log wide.json --motion --output motion.json
python ../omni-camera/consensus.py rgb.json motion.json directed.json
python ../omni-camera/render.py Q4_side_570-600.mp4 directed.json broadcast --review --truth truth3.json
python ../omni-camera/overview.py wide.json --truth truth3.json
```

On the L4 the additional training took 695 seconds for the overview and 115 seconds for
the motion model. The latter reached 0.7111 validation mAP50 on patches. On Q4 570–600,
motion alone produced 143 hits and 25 wrong calls. Combining it with RGB produced the same
number of hits with six fewer wrong calls. These trials used the same venue and ball.

| Q4 interval | RGB hits / wrong | Combined hits / wrong | Ball in program, base → upgraded | Player coverage, base → upgraded |
|---|---:|---:|---:|---:|
| 510–540 (tuning) | 118 / 22 | 135 / 19 | 900 → 900 | 95.6% → 96.9% |
| 480–510 (tuning) | 116 / 36 | 143 / 15 | 900 → 900 | 99.1% → 99.0% |
| 570–600 (original check) | 140 / 18 | 143 / 19 | 900 → 900 | 96.7% → 100% |
| 300–330 (additional check) | 120 / 32 | 142 / 20 | 884 → 900 | 97.5% → 97.2% |

Each row has 180 inference samples and 900 output frames. Unreported samples are abstentions.
The upgraded camera showed 57.5% of the original width on 570–600 and 55.1% on 300–330,
versus 52.6% and 57.3% for the base. To repeat the additional check, use the 300–330 clip
and `truth4.json`. It was left out of training and calibration.

## Measuring tiny targets and forecasts

`overview.py` excludes tile detections. It computes 101-point interpolated AP at IoU 0.5
from the emitted boxes (confidence floor 0.05), plus one-to-one center matches within
1% of source width at a default threshold of 0.25. Boxes outside the ROI still count as
targets. Enlarged training labels are evaluated against the original test boxes.

| Overview on Q4 510–540, 480–510, 570–600 | Player AP50 | Ball center hits / false positives |
|---|---|---|
| 320×96, max 30 | .939 / .891 / .911 | 0 / 0, 0 / 0, 0 / 0 |
| 320×96, max 300 | .939 / .891 / .911 | 0 / 0, 0 / 0, 0 / 0 |
| 640×192, max 300 | .962 / .913 / .941 | 0 / 6, 0 / 9, 0 / 4 |
| 320×96, 12×12 ball labels, max 30 | .938 / .883 / untested | 0 / 8, 0 / 4, untested |

Ball AP50 was zero for each of those runs. Increasing the candidate cap did not change
the peak ball scores. This experiment leaves the underlying tiny-object problem open.

`replay.py` reports the horizon, denominators, precision, recall and errors in `forecast`.
It matches predicted and labeled centers one-to-one by ascending distance up to 4% of source
width. The paired error is the mean Euclidean distance in units of image width for labeled
players matched by all three methods. The metric tracks locations only.
Velocity uses one previous sample and holds unmatched detections. Group MAE is horizontal,
using paired samples where all methods have at least three detections.

At 166.8 ms ahead on Q4 570–600 with the original model and threshold 0.4, 1,518 of
1,790 targets were matched by all methods. Copy-last, velocity and Omni errors were
0.00433, 0.00320 and 0.00299. Omni recall was 88.9% and precision was 89.8%.
Raising the threshold to 0.7 reduced the error to 0.00290 but lowered recall to 82.0%.
Repeat with `replay.py combined.json --truth truth3.json --threshold 0.7`.

Run `python ../omni-camera/action_check.py` on the prepared validation set to compare the
same images with a null previous action and with logged action zero. At threshold 0.4 on
Q4 270–300, the two group errors were 0.01587 and 0.01602. Individual errors were 0.00319
and 0.00318, with 1,574 and 1,572 paired targets. The small differences and different
pair counts give little reason to prefer either action setting.

## Streaming video

[FOLO PR #1134](https://github.com/himent12/folo/pull/1134) adds the required
`folo omni detect --stdin-rgb24` command. Check that flag is present in your CLI.
The earlier revision pinned for offline Colab training predates streaming.

`live.py` accepts packed BGR24 on stdin. It writes a 1280×720 BGR24 program on stdout,
one frame per input frame, with no header or audio. It samples the court about six times
per second and keeps one temporal model and one director alive. No PNGs or replay logs
are created. The lightweight mode follows the players. It skips both tiled ball detectors,
so the offline ball scores above do not apply.

Use a binary-safe shell such as Bash. This example takes a 16:9 source and explicitly
sets the size and cadence of the raw stream. Omit `-re` to process it as fast as possible.

```sh
set -o pipefail
ffmpeg -v error -re -i game.mp4 -vf 'fps=30000/1001,scale=1280:720' -pix_fmt bgr24 -f rawvideo - |
  python ../omni-camera/live.py dual/weights/best.folo --size 1280 720 --fps 29.97003 |
  ffmpeg -v error -f rawvideo -pixel_format bgr24 -video_size 1280x720 -framerate 30000/1001 -i - -c:v libx264 -pix_fmt yuv420p live.mp4
```

Use `--device cpu` without a supported GPU, `--wide` for the larger overview model, or
`--roi LEFT TOP RIGHT BOTTOM` to adjust the court. For a capture device, replace the first
FFmpeg input with the device and match the actual pixel format, size and frame rate.
The adapter waits for each detection before emitting that frame. It applies backpressure
and never drops frames on its own. Test throughput on your hardware before going live.

On the Q4 300–330 clip a Windows CPU run processed all 900 frames in 21.39 seconds
(42.1 fps) with the 320×96 overview and a debug FOLO build on an i7-14700KF.
This was an unpaced file replay including 4K decoding, scaling to 720p, inference,
cropping and H.264 encoding, with four FFmpeg threads for each codec. It measures
throughput. A physical capture device, network and audio path were outside this test.
