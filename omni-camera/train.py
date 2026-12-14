"""Joint training stages for the fixed TeamTrack camera."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from teamtrack import SIZE, SPLITS, prepare


def context_data(source, dest):
    """Teach a small region around the ball while keeping its labeled center."""
    dest.mkdir()
    shutil.copy(source / "world.yaml", dest)
    for split in SPLITS:
        shutil.copytree(source / split, dest / split)
        labels = json.loads((source / f"{split}_boxes.json").read_text())
        for episode in labels["episodes"].values():
            for boxes in episode:
                for b in boxes:
                    if b["class_id"] == 1:
                        b["w"] = min(12 / SIZE[0], 2 * b["cx"], 2 - 2 * b["cx"])
                        b["h"] = min(12 / SIZE[1], 2 * b["cy"], 2 - 2 * b["cy"])
        (dest / f"{split}_boxes.json").write_text(json.dumps(labels))


def train(binary, dataset, output, epochs, lr, options, batch=8):
    cmd = [
        binary,
        "omni",
        "train",
        "--dataset",
        dataset,
        "--output",
        output,
        "--device",
        "gpu",
        "--tensor-cores",
        "--amp",
        "--epochs",
        str(epochs),
        "--batch",
        str(batch),
        "--context",
        "3",
        "--best-metric",
        "val-map50",
        "--val-every",
        "2",
        "--lr",
        str(lr),
        "--json",
        *options,
    ]
    with open(output + ".jsonl", "w") as log:
        subprocess.run(cmd, stdout=log, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folo", default="folo")
    parser.add_argument("--stage", choices=["boxes", "context", "both", "wide"], default="both")
    args = parser.parse_args()
    if args.stage in ("boxes", "both"):
        train(args.folo, "court", "dual", 14, 0.0006, ["--subcell-weight", "1"])
    if args.stage == "wide":
        prepare(Path("wide"), size=(640, 192))
        train(
            args.folo, "wide", "widefit", 10, 0.0003, ["--transfer-from", "dual/weights/best.folo"], batch=4
        )
    if args.stage in ("context", "both"):
        context_data(Path("court"), Path("context"))
        train(args.folo, "context", "focus", 10, 0.0003, ["--transfer-from", "dual/weights/best.folo"])
