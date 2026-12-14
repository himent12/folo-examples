# FOLO Examples

Worked end-to-end applications, benchmarks, Colab notebooks, and real-time pipelines built on
[**FOLO**](https://github.com/himent12/folo) (a from-scratch real-time Rust vision & world-model framework).

Moving examples into this dedicated repository keeps the core [`himent12/folo`](https://github.com/himent12/folo)
engine lean while making every showcase runnable directly against `folo`'s crates.

## Included examples

| Folder / Binary | What it does |
|---|---|
| [`omni-camera/`](omni-camera/README.md) | Courtside, a virtual basketball camera with temporal player forecasts, a tiled ball detector, 720p output and a Colab notebook. |
| [`omni-poe2/`](omni-poe2/README.md) (`--bin omni-poe2`) | **Path of Exile 2 60+ Hz FOLO-Omni Co-Pilot**: single-plan GPU reflex (`177–220 Hz` on L4 with `folo-omni-m` 60.24M @ `256×256`), dual-rate Hybrid `SpatialMemoryCell`, continuous mouse-aim & keybind HUD, opt-in fail-safe Win32 `SendInput` controller, and current-meta SSF build / passive-tree / `Ctrl+C` item upgrade scorer. |
| [`omni-dashcam/`](omni-dashcam/README.md) (`--bin omni-dashcam`) | Real-world urban dashcam Vision + World Model + RL/MPC safety pipeline and HUD renderer. |
| [`omni-arena/`](omni-arena/README.md) (`--bin omni-arena`) | 6-axis unified Vision + World Model showdown (`FoloOmniModel` & `LatentOmniModel`). |
| [`world-arena/`](world-arena/README.md) (`--bin world-arena`) | Flow-matching pixel world model training and ODE rollout walkthrough. |
| [`world-game-player/`](world-game-player/README.md) (`--bin world-game-player`) | Interactive 2D & 3D world-model MPC game player and dream viewer. |
| [`shapes/`](shapes/README.md) | Synthetic shapes detector convergence gate (`folo train` / `folo val`). |
| [`coco/`](coco/README.md) | COCO `train2017` pretraining recipes and published baseline runs. |
| [`colab/`](colab/README.md) | Google Colab GPU worker notebook (`folo_worker.ipynb`) for remote training and labeling. |
| [`bench_external.py`](bench_external.py) | Reference external detector runner for `folo bench` comparisons. |

## Quickstart

```sh
# Build any example binary (pulls core FOLO crates from https://github.com/himent12/folo)
cargo build --release --bin omni-poe2

# Run the PoE2 60+ Hz Hybrid Co-Pilot HUD in dry-run mode with SSF build advisor
python omni-poe2/scripts/live_poe2_hud.py \
  --window "Path of Exile 2" --mode hybrid --reflex-stride 15 --model-hz 60 \
  --build ed_contagion_lich --level 45 \
  --work-dir work-omni-poe2 --out-subdir out_v3 --device gpu --tensor-cores --f16

# List curated PoE2 SSF builds & passive-tree checkpoints
python omni-poe2/scripts/live_poe2_hud.py --list-builds --level 45

# Run all CPU-only Python unit tests for the PoE2 pipeline
python -m unittest discover -s omni-poe2/scripts -p "test_*.py" -v
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), matching [`himent12/folo`](https://github.com/himent12/folo).
