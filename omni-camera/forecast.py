"""Causal one-step player forecasts and paired evaluation in source coordinates."""

from math import hypot
from statistics import mean

from director import group


def matches(a, b, aspect, gate=0.04):
    """Nearest-first one-to-one pairs within gate, in units of image width."""
    edges = []
    for i, (x, y) in enumerate(a):
        for j, (u, v) in enumerate(b):
            d = hypot(x - u, (y - v) / aspect)
            if d <= gate:
                edges.append((d, i, j))
    result = {}
    used = set()
    for d, i, j in sorted(edges):
        if i not in result and j not in used:
            result[i] = (j, d)
            used.add(j)
    return result


def extrapolate(previous, now, aspect):
    """One sample ahead, holding unmatched detections at their current positions."""
    result = list(now)
    for i, (j, _) in matches(now, previous, aspect).items():
        result[i] = (2 * now[i][0] - previous[j][0], 2 * now[i][1] - previous[j][1])
    return result


def diagnostics(rows, meta, truth):
    """Compare the same observed times for all methods, including detection misses."""
    stride = meta["stride"]
    w, h = meta["width"], meta["height"]
    aspect = w / h
    methods = ("copy", "velocity", "omni")
    errors = {name: [] for name in methods}
    matched = {name: 0 for name in methods}
    counts = {name: 0 for name in methods}
    targets = paired = possible = 0
    paired_errors = {name: [] for name in methods}
    for i in range(0, len(rows) - stride, stride):
        boxes = truth.get(str(i + stride))
        if boxes is None:
            continue
        pts = [((x + a / 2) / w, (y + b / 2) / h) for x, y, a, b, c in boxes if c == 0]
        targets += len(pts)
        possible += 1
        current = rows[i]["players"]
        future = rows[i]["forecast"]
        past = rows[i - stride]["players"] if i else []
        candidates = {"copy": current, "velocity": extrapolate(past, current, aspect), "omni": future}
        complete = bool(pts) and all(len(v) >= 3 for v in candidates.values())
        paired += int(complete)
        overlap = set(range(len(pts)))
        pairs = {}
        for name, pred in candidates.items():
            counts[name] += len(pred)
            pairs[name] = matches(pts, pred, aspect)
            overlap.intersection_update(pairs[name])
            matched[name] += len(pairs[name])
            if complete:
                errors[name].append(abs(group(pred)[0] - group(pts)[0]))
        for name in methods:
            paired_errors[name].extend(pairs[name][j][1] for j in sorted(overlap))

    def avg(v):
        return mean(v) if v else None

    return {
        "horizon_ms": 1000 * stride / meta["fps"],
        "frames": possible,
        "paired_frames": paired,
        "players": targets,
        "paired_players": len(paired_errors["copy"]),
        "methods": {
            k: {
                "group_mae": avg(errors[k]),
                "paired_center_error": avg(paired_errors[k]),
                "matched": matched[k],
                "predictions": counts[k],
                "recall": matched[k] / targets if targets else None,
                "precision": matched[k] / counts[k] if counts[k] else None,
            }
            for k in methods
        },
    }
