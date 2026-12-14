"""Combine independent RGB and motion ball candidates before causal tracking."""

import argparse
import json
from math import hypot
from pathlib import Path

from replay import check_truth, read


def combine(rgb, motion):
    """Retain the RGB overview and pool nearby ball scores in source coordinates."""
    meta, other = rgb["meta"], motion["meta"]
    check_truth(meta, other, "Spotter logs are missing hashes or came from different recordings")
    if (
        not meta.get("spotter")
        or meta.get("motion")
        or meta.get("consensus")
        or not other.get("spotter")
        or not other.get("motion")
        or other.get("consensus")
    ):
        raise ValueError("Expected an RGB spotter log followed by a motion spotter log")
    for key in ("width", "height", "stride", "frames", "fps", "roi"):
        if meta[key] != other[key]:
            raise ValueError(f"Spotter logs differ in {key}")
    left, top, right, bottom = meta["roi"]
    scale_x = (right - left) / 2
    scale_y = (bottom - top) / 2 * meta["height"] / meta["width"]

    def candidates(row):
        return [
            (b, (b["x1"] + b["x2"]) * scale_x, (b["y1"] + b["y2"]) * scale_y)
            for b in row["detections"]
            if b.get("tile")
        ]

    samples = []
    expected = range(0, meta["frames"], meta["stride"])
    for i, (base, alternate) in enumerate(zip(rgb["samples"], motion["samples"], strict=True)):
        if base["frame_index"] != i or alternate["frame_index"] != i:
            raise ValueError("Spotter frame order mismatch")
        detections = [b for b in base["detections"] if not b.get("tile")]
        a, b = candidates(base), candidates(alternate)
        for group, others in [(a, b), (b, a)]:
            for box, x, y in group:
                partner = max(
                    (item["score"] for item, u, v in others if hypot(x - u, y - v) < 0.005), default=0.0
                )
                score = 0.55 * box["score"] + 0.45 * partner
                detections.append({**box, "score": score})
        samples.append({**base, "detections": detections})
    if len(samples) != len(expected):
        raise ValueError("Incomplete spotter logs")
    return {"meta": {**meta, "consensus": other["spotter"]}, "samples": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rgb", type=Path)
    parser.add_argument("motion", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in (args.rgb.resolve(), args.motion.resolve()):
        parser.error("Choose a separate output file")
    result = combine(read(args.rgb), read(args.motion))
    args.output.write_text(json.dumps(result))
