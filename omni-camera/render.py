"""Render H.264 program output, optional review monitor and frame-level diagnostics."""

import argparse
import json
import re
import shutil
import subprocess
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from detect import check_video
from replay import evaluate, plan, read

INK = (26, 20, 14)
WHITE = (250, 248, 244)
GRAY = (176, 163, 148)
MINT = (151, 238, 92)
AMBER = (85, 201, 255)


def program(image, crop):
    h, w = image.shape[:2]
    left, t, r, b = crop
    # Sample at subpixel centers to avoid one-pixel shakes on slow pans.
    sx, sy = (r - left) * w / 1280, (b - t) * h / 720
    matrix = np.array([[sx, 0.0, left * w + (sx - 1) / 2], [0.0, sy, t * h + (sy - 1) / 2]])
    return cv2.warpAffine(
        image,
        matrix,
        (1280, 720),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def monitor(image, output, row, fps):
    screen = np.full((900, 1600, 3), INK, dtype=np.uint8)

    def text(s, x, y, size=0.55, color=WHITE, bold=1):
        cv2.putText(screen, s, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, color, bold, cv2.LINE_AA)

    def point(x, y):
        return round(24 + 768 * x), round(92 + 432 * y)

    sec = row["frame"] / fps
    text("FOLO", 24, 48, 0.94, MINT, 2)
    text("OMNI    /    COURTSIDE", 134, 47, 0.68)
    text(f"{int(sec // 60):02d}:{sec % 60:05.2f}", 1442, 48, 0.8)
    screen[92:524, 24:792] = cv2.resize(image, (768, 432), interpolation=cv2.INTER_AREA)
    screen[92:524, 808:1576] = cv2.resize(output, (768, 432), interpolation=cv2.INTER_AREA)
    left, t, r, b = row["crop"]
    dim = screen[92:524, 24:792]
    x1, y1 = point(left, t)
    x2, y2 = point(r, b)
    window = screen[y1:y2, x1:x2].copy()
    cv2.convertScaleAbs(dim, dst=dim, alpha=0.46)
    screen[y1:y2, x1:x2] = window
    cv2.rectangle(screen, (x1, y1), (x2 - 1, y2 - 1), MINT, 2)
    text("01    WIDE FEED", 24, 81, 0.45, GRAY)
    text("02    PROGRAM", 808, 81, 0.45, MINT)
    text("COURT POSITION", 24, 580, 0.52, GRAY)
    text("PLAYER BOXES", 1060, 580, 0.52, GRAY)
    text(str(len(row["players"])), 1060, 641, 1.36, WHITE, 2)
    text("ZOOM", 1260, 580, 0.52, GRAY)
    text(f"{1 / (r - left):.2f}x", 1260, 641, 1.36, WHITE, 2)
    text("CAMERA", 1060, 725, 0.52, GRAY)
    text(row["state"], 1060, 786, 1.12, MINT, 2)
    text("BALL", 1260, 725, 0.52, GRAY)
    text("FOUND" if row["ball"] else "UNSEEN", 1260, 786, 1.12, AMBER, 2)

    # A strip in original screen coordinates, with no access to evaluation labels.
    def x(v):
        return round(24 + 960 * v)

    cv2.rectangle(screen, (24, 606), (984, 786), (46, 39, 31), -1)
    cv2.rectangle(screen, (x(left), 606), (x(r), 786), (68, 67, 38), -1)
    cv2.line(screen, (504, 606), (504, 786), GRAY)
    for key, color, y in (("players", WHITE, 660), ("forecast", MINT, 736)):
        for px, py in row[key]:
            cv2.circle(screen, (x(px), y + round((py - 0.5) * 150)), 7, color, -1, cv2.LINE_AA)
    if row["ball"]:
        cv2.circle(screen, (x(row["ball"][0]), 696), 7, AMBER, -1, cv2.LINE_AA)
    text("CURRENT PLAYERS", 24, 827, 0.47)
    text("NEXT SAMPLE", 230, 827, 0.47, MINT)
    text("BALL", 420, 827, 0.47, AMBER)
    return screen


def first_timestamp(binary, video):
    """Read the presentation time of frame zero, including container edit lists."""
    probe = subprocess.run(
        [
            binary,
            "-nostdin",
            "-hide_banner",
            "-copyts",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-vf",
            "showinfo",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ],
        stderr=subprocess.PIPE,
        check=True,
    )
    match = re.search(rb"\bn:\s*0\s+pts:\s*-?\d+\s+pts_time:\s*([-\d.eE+]+)", probe.stderr)
    if match is None:
        raise ValueError(f"Cannot read video start time for {video}")
    return float(match[1])


@contextmanager
def encoder(dest, size, fps, video):
    binary = shutil.which("ffmpeg")
    if not binary:
        import imageio_ffmpeg

        binary = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        binary,
        "-loglevel",
        "error",
        "-y",
        "-copyts",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        size,
        "-r",
        str(fps),
        "-i",
        "-",
        "-itsoffset",
        f"{-first_timestamp(binary, video):.6f}",
        "-i",
        str(video),
        "-map",
        "0:v",
        "-map",
        "1:a:0?",
        "-af",
        "aresample=async=1:first_pts=0,apad",
        "-c:a",
        "aac",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-shortest",
        str(dest),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        except BaseException:
            with suppress(OSError):
                proc.stdin.close()
            raise
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Encoding {dest} failed")


def render(video, data, dest, threshold, review, truth):
    meta = data["meta"]
    check_video(video, meta)
    fps = meta["fps"]
    rows = plan(data, threshold)
    report = evaluate(data, rows, threshold, truth)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "program.mp4"
    if video.resolve() in (target.resolve(), (dest / "review.mp4").resolve()):
        raise ValueError("Choose an output directory separate from the source video")
    with TemporaryDirectory(dir=dest) as staging:
        folder = Path(staging)
        export(video, rows, fps, meta, folder, review)
        outputs = ["program.mp4", "metrics.json", "camera.jsonl"]
        if review:
            outputs.append("review.mp4")
        (folder / "metrics.json").write_text(json.dumps(report, indent=2))
        with (folder / "camera.jsonl").open("w") as file:
            for row in rows:
                file.write(json.dumps(row) + "\n")
        for name in outputs:
            (folder / name).replace(dest / name)
    print(target, {k: v for k, v in report["directed"].items() if not isinstance(v, list)})


def export(video, rows, fps, meta, dest, review):
    target = dest / "program.mp4"
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(video))
        stack.callback(cap.release)
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.01:
            raise ValueError("Video does not match inference FPS")
        clean = stack.enter_context(encoder(target, "1280x720", fps, video))
        if review:
            debug = stack.enter_context(encoder(dest / "review.mp4", "1600x900", fps, video))
        for row in rows:
            ok, image = cap.read()
            if not ok or image.shape[:2] != (meta["height"], meta["width"]):
                raise ValueError(f"Source mismatch at frame {row['frame']}")
            output = program(image, row["crop"])
            clean.write(output.tobytes())
            if review:
                debug.write(monitor(image, output, row, fps).tobytes())
        if cap.grab():
            raise ValueError("Source longer than inference log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("detections", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()
    render(
        args.video,
        read(args.detections),
        args.output,
        args.threshold,
        args.review,
        read(args.truth) if args.truth else None,
    )
