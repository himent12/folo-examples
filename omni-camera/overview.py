"""Evaluate raw overview boxes against the original full-frame test labels."""

import argparse
import json
from math import hypot
from pathlib import Path

from director import overlap
from replay import check_truth, read


def average_precision(scores, total):
    """101-point interpolated AP, conditioned on the detector's output floor."""
    if not total:
        return None
    hits = 0
    precisions = [0.0] * 101
    for rank, (_, hit) in enumerate(sorted(scores, key=lambda p: -p[0]), 1):
        if hit:
            hits += 1
            last = 100 * hits // total
            precisions[last] = max(precisions[last], hits / rank)
    for i in reversed(range(100)):
        precisions[i] = max(precisions[i], precisions[i + 1])
    return sum(precisions) / 101


def source_box(box, meta):
    left, top, right, bottom = meta["roi"]
    result = {}
    for k in ("x1", "x2"):
        result[k] = (left + (right - left) * box[k]) * meta["width"]
    for k in ("y1", "y2"):
        result[k] = (top + (bottom - top) * box[k]) * meta["height"]
    return result


def distance(a, b):
    dx = a["x1"] + a["x2"] - b["x1"] - b["x2"]
    dy = a["y1"] + a["y2"] - b["y1"] - b["y2"]
    return hypot(dx, dy) / 2


def evaluate_class(data, truth, cls, threshold):
    meta = data["meta"]
    scores = []
    total = hits = predictions = 0
    for i, row in enumerate(data["samples"]):
        boxes = truth.get(str(i * meta["stride"]))
        if boxes is None:
            continue
        targets = [{"x1": x, "y1": y, "x2": x + w, "y2": y + h} for x, y, w, h, c in boxes if c == cls]
        total += len(targets)
        centers = targets.copy()
        candidates = [b for b in row["detections"] if not b.get("tile") and b["class"] == cls]
        for b in sorted(candidates, key=lambda v: -v["score"]):
            rect = source_box(b, meta)
            match = max(targets, key=lambda v: overlap(v, rect), default=None)
            accepted = match is not None and overlap(match, rect) >= 0.5
            if accepted:
                targets.remove(match)
            scores.append((b["score"], accepted))
            if b["score"] >= threshold:
                predictions += 1
                nearest = min(centers, key=lambda v: distance(v, rect), default=None)
                if nearest is not None and distance(nearest, rect) <= meta["width"] * 0.01:
                    centers.remove(nearest)
                    hits += 1
    return {
        "ap50": average_precision(scores, total),
        "targets": total,
        "center_hits": hits,
        "center_recall": hits / total if total else None,
        "center_false_positives": predictions - hits,
        "peak_score": max((p for p, _ in scores), default=None),
    }


def overview(data, truth, threshold=0.25):
    meta = data["meta"]
    check_truth(meta, truth)
    if len(data["samples"]) != len(range(0, meta["frames"], meta["stride"])):
        raise ValueError("Incomplete detection log")
    return {name: evaluate_class(data, truth, cls, threshold) for cls, name in enumerate(("player", "ball"))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detections", type=Path)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    print(json.dumps(overview(read(args.detections), read(args.truth), args.threshold), indent=2))
