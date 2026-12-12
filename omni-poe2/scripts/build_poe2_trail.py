"""Build an optional Riverbank guide from one continuous corner-map recording."""

from __future__ import annotations

import argparse
import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
from live_poe2_capture import VideoFrameSource, phase_correlate_numpy
from live_poe2_path import MapRoute, _crop, plan_route
from live_poe2_trail import MapTrail


def sample_routes(video: Path, start: float, end: float | None) -> Iterator[MapRoute]:
    """Sample about ten maps a second. Reject gaps instead of joining disconnected routes."""
    src = VideoFrameSource(video, loop=False)
    try:
        first = math.ceil(start * src.fps)
        step = max(1, round(src.fps / 10))
        i = 0
        prior = None
        previous_band = None
        retry = False
        last_good = -1
        while end is None or i < end * src.fps:
            frame = src.read_frame()
            if frame is None:
                break
            if i >= first and (retry or (i - first) % step == 0):
                # Compression or a tooltip can obscure the pin for one frame.
                # Register the next frame directly to the last known landmark.
                # Never estimate the missing motion or splice separate maps.
                rgb = np.asarray(frame)
                route = plan_route(rgb, prior, (0, 0), None)
                crop = _crop(rgb) if route else None
                band = None
                if crop is not None:
                    # Chroma subsampling can break the thin blue walls. Check
                    # their displacement against the brighter green channel
                    # of the same map, excluding the fixed orange player pin.
                    band = crop[0][:, :, 1].copy()
                    band[85:98, 85:98] = 0
                    if previous_band is not None:
                        (dx, dy), strength = phase_correlate_numpy(previous_band, band)
                        if strength >= 0.28:
                            route = replace(route, shift=(-dx, -dy))
                if route is None or (
                    prior is not None and (route.shift is None or math.hypot(*route.shift) > 17)
                ):
                    if retry or prior is None or i + 1 - last_good > 0.22 * src.fps:
                        raise ValueError(f"no continuous corner map at {i / src.fps:.2f}s")
                    retry = True
                else:
                    yield route
                    prior, last_good, retry = route, i, False
                    previous_band = band
            i += 1
        if retry:
            raise ValueError("no continuous map at the end of the recording")
    finally:
        src.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("trail", type=Path, help="New route file (.npz)")
    parser.add_argument("--start", type=float, default=0, help="First time in seconds")
    parser.add_argument("--end", type=float, help="Stop before this time in seconds")
    args = parser.parse_args()
    if not math.isfinite(args.start) or args.start < 0:
        parser.error("invalid start time")
    if args.end is not None and (not math.isfinite(args.end) or args.end <= args.start):
        parser.error("--end must be later than --start")
    if args.trail.exists():
        parser.error(f"file already exists: {args.trail}")
    try:
        MapTrail.record(args.trail, sample_routes(args.video, args.start, args.end))
    except (RuntimeError, OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {args.trail}")


if __name__ == "__main__":
    main()
