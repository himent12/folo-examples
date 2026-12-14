"""Replay normalized FOLO output without a GPU. Labels are only read during scoring."""

import itertools
import json
import re
from math import sqrt
from statistics import mean

from director import BallTrack, Director, group, points


def plan(data, threshold=0.4, forecast=True):
    meta, samples = data["meta"], data["samples"]
    stride, fps = meta["stride"], meta["fps"]
    director = Director(meta["width"] / meta["height"])
    track = BallTrack() if meta.get("spotter") else None
    rows = []
    for i in range(meta["frames"]):
        if i % stride == 0:
            sample = samples[i // stride]
            players, ball = points(sample["detections"], meta["roi"], threshold, track)
            future, _ = points(sample["anticipated_detections"], meta["roi"], threshold)
            director.observe(players, ball, future if forecast else [], stride / fps)
        crop = director.tick(1 / fps)
        rows.append(
            {
                "frame": i,
                "crop": crop,
                "state": director.state,
                "players": players,
                "ball": ball,
                "forecast": future if forecast else [],
            }
        )
    return rows


def center(crop):
    left, t, r, b = crop
    return ((left + r) / 2, (t + b) / 2)


def inside(crop, point):
    x, y = point
    left, t, r, b = crop
    return left <= x <= r and t <= y <= b


def stats(rows, meta, truth=None):
    crops = [row["crop"] for row in rows]
    widths = [r - left for left, _, r, _ in crops]
    xs = [center(c)[0] for c in crops]
    steps = [b - a for a, b in itertools.pairwise(xs)]
    acc = [(b - a) * meta["fps"] ** 2 for a, b in itertools.pairwise(steps)]
    report = {
        "mean_width": mean(widths),
        "pan_distance": sum(map(abs, steps)),
        "pan_rms_acceleration": sqrt(mean([a**2 for a in acc])) if acc else 0.0,
    }
    if truth is None:
        return report
    w, h = meta["width"], meta["height"]
    errors, coverage, misses = [], [], []
    ball_misses, ball_frames = [], 0
    for i, crop in enumerate(crops):
        boxes = truth.get(str(i), [])
        if not boxes:
            continue
        pts = [((x + a / 2) / w, (y + b / 2) / h) for x, y, a, b, cls in boxes if cls == 0]
        for x, y, a, b, cls in boxes:
            if cls == 1:
                ball_frames += 1
                if not inside(crop, ((x + a / 2) / w, (y + b / 2) / h)):
                    ball_misses.append(i)
        if not pts:
            continue
        target = group(pts)[:2]
        errors.append(abs(center(crop)[0] - target[0]))
        coverage.append(mean(inside(crop, p) for p in pts))
        if not inside(crop, target):
            misses.append(i)
    if not errors:
        raise ValueError("No labeled frames overlap this video")
    report.update(
        labeled_frames=len(errors),
        player_coverage=mean(coverage),
        ball_frames=ball_frames,
        missed_ball_frames=ball_misses,
        ball_coverage=1 - len(ball_misses) / ball_frames if ball_frames else None,
        group_coverage=1 - len(misses) / len(errors),
        mean_horizontal_error=mean(errors),
        missed_group_frames=misses,
    )
    return report


def evaluate(data, rows, threshold, truth=None):
    meta = data["meta"]
    if truth is not None and (
        not re.fullmatch("[a-f0-9]{64}", str(meta.get("sha256"))) or truth.get("sha256") != meta["sha256"]
    ):
        raise ValueError("Truth labels do not match inference log")
    report = stats(rows, meta, truth)
    result = {
        "directed": report,
        "unreliable_frames": [row["frame"] for row in rows if row["state"] in ("WIDE", "HOLD")],
    }
    if truth is not None:
        # Equal mean crop width prevents a trivial full-frame baseline.
        dx = report["mean_width"] / 2
        dy = dx * meta["width"] / meta["height"] * 9 / 16
        fixed = [{"crop": (0.5 - dx, 0.5 - dy, 0.5 + dx, 0.5 + dy)}] * len(rows)
        result["fixed"] = stats(fixed, meta, truth)
        result["without_lookahead"] = stats(plan(data, threshold, False), meta, truth)
        stride = meta["stride"]
        future_errors, copy_errors = [], []
        for i in range(0, len(rows) - stride, stride):
            now = rows[i]
            boxes = truth.get(str(i + stride), [])
            if not boxes or min(len(now["forecast"]), len(now["players"])) < 3:
                continue
            pts = [
                ((x + a / 2) / meta["width"], (y + b / 2) / meta["height"])
                for x, y, a, b, cls in boxes
                if cls == 0
            ]
            if not pts:
                continue
            target = group(pts)[0]
            future_errors.append(abs(group(now["forecast"])[0] - target))
            copy_errors.append(abs(group(now["players"])[0] - target))
        # Count direct ball sightings only on inference frames. The tolerance is
        # one percent of the source width in Euclidean source-pixel distance.
        n = predicted = hits = 0
        for i in range(0, len(rows), stride):
            positions = [(x + w / 2, y + h / 2) for x, y, w, h, cls in truth.get(str(i), []) if cls == 1]
            if positions:
                n += 1
                if (p := rows[i]["ball"]) is not None:
                    predicted += 1
                    dx, dy = p[0] * meta["width"], p[1] * meta["height"]
                    hits += any(
                        (dx - x) ** 2 + (dy - y) ** 2 <= (0.01 * meta["width"]) ** 2 for x, y in positions
                    )
        result["ball_localization"] = {"labeled_samples": n, "predicted": predicted, "hits": hits}
        result["next_sample"] = {
            "pairs": len(future_errors),
            "predicted_mae": mean(future_errors) if future_errors else None,
            "copy_mae": mean(copy_errors) if copy_errors else None,
        }
    return result


def read(path):
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detections", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()
    data = read(args.detections)
    truth = read(args.truth) if args.truth else None
    print(json.dumps(evaluate(data, plan(data, args.threshold), args.threshold, truth), indent=2))
