# Courtside · FOLO-Omni sports camera

Turn one stationary, wide basketball recording into a clean 1280×720 H.264 program, a side-by-side
review monitor and a replayable log of camera decisions. Run [the Colab notebook](courtside.ipynb)
on a fresh NVIDIA L4 runtime. It downloads real games and trains the models. Stop the runtime when done.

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

Four Q2 clips supply 720 sampled training frames. Q4 270–300 is validation. The three test files use
Q4 510–540, 480–510 and 570–600, with `truth.json`, `truth2.json` and `truth3.json` respectively.
Each truth file carries the video SHA-256 and maps zero-based frame numbers to pixel `[x, y, width, height, class]` boxes with
0 for player and 1 for ball. We used the first two test clips to tune the camera and reserved the
third for a final check. All three share the training venue. Other courts, sports, lighting and
camera placements need their own evaluation.

## Recorded L4 run

On a Colab L4, the joint overview reached 0.4823 validation mAP50 after 14 epochs. The separate
ball detector reached 0.6362 validation mAP50 on ball and background patches. That patch score
does not measure full-frame recall. At a detection threshold of 0.4 with the original tile model,
the held-out Q4 570?600 clip gave the following results.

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
evidence of an anticipation advantage here. See [forecasting](https://github.com/himent12/folo/issues/1133),
[tiny ball detection](https://github.com/himent12/folo/issues/1131) and
[streaming input](https://github.com/himent12/folo/issues/1132) for follow-up work.
