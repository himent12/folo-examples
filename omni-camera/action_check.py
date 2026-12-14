"""Compare null and logged actions on the same prepared validation frames."""

import argparse
import json
import subprocess
from pathlib import Path

from detect import normalize
from forecast import diagnostics
from replay import plan
from teamtrack import ROI, SPLITS, STRIDE, labels


def compare(binary, model, dataset, threshold, device):
    (name,) = SPLITS["val"]
    val = dataset / "val"
    if [entry.name for entry in val.iterdir() if entry.is_dir()] != [name]:
        raise ValueError("Expected the unmodified TeamTrack validation episode")
    truth = {str(i): boxes for i, boxes in labels(name).items()}
    meta = {
        "width": 3840,
        "height": 2160,
        "fps": 30000 / 1001,
        "stride": STRIDE,
        "frames": 900,
        "roi": [x / size for x, size in zip(ROI, (3840, 2160, 3840, 2160))],
    }
    command = [
        binary,
        "omni",
        "detect",
        "--model",
        model,
        "--device",
        device,
        "--conf",
        "0.05",
        "--max-det",
        "30",
        "--no-reward-done",
        "--json",
    ]
    if device == "gpu":
        command.append("--tensor-cores")
    results = {}
    for condition, source in [
        ("null", ["--frames", dataset / "val" / name / "frames"]),
        ("fixed", ["--dataset", dataset, "--split", "val", "--episode", "0"]),
    ]:
        samples = []
        for line in subprocess.check_output(command + source, text=True).splitlines():
            row = json.loads(line)
            if row["event"] != "frame":
                continue
            if row["frame_index"] != len(samples):
                raise ValueError("Unexpected frame order")
            for key in ("detections", "anticipated_detections"):
                normalize(row[key], row["image"])
            samples.append(row)
        if len(samples) != len(range(0, meta["frames"], STRIDE)):
            raise ValueError("Expected the unmodified TeamTrack validation split")
        rows = plan({"samples": samples, "meta": meta}, threshold)
        results[condition] = diagnostics(rows, meta, truth)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="dual/weights/best.folo")
    parser.add_argument("--dataset", type=Path, choices=[Path("court"), Path("wide")], default=Path("court"))
    parser.add_argument("--folo", default="folo")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    args = parser.parse_args()
    print(json.dumps(compare(args.folo, args.model, args.dataset, args.threshold, args.device), indent=2))
