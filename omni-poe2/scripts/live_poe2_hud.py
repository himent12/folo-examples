#!/usr/bin/env python3
"""Real-Time 60+ Hz FOLO-Omni Path of Exile 2 Co-Pilot HUD, Controller & Build Advisor.

Supports:
- 60–220+ Hz `--mode reflex` & `--mode hybrid --reflex-stride 15` (decoupled capture -> RPC -> control
  thread so HUD rendering never stalls high-FPS inference or control).
- Virtual mouse-aim crosshair + live keybind strip (`W A S D · LMB · RMB · Q · SPACE · 1`).
- Opt-in standard Windows user-space `SendInput` controller (`--enable-control`, OFF/dry-run by
  default; `F8` arm/disarm, `F9`/`Esc` kill-switch, focus lock, mouse-takeover pause, release-all-keys).
- Curated PoE2 SSF meta builds, passive skill tree checkpoints, and `Ctrl+C` clipboard weapon/gear
  upgrade scoring (`--build <id>`, `--list-builds`, `--score-item <file>`, or `[C]` hotkey).

ZERO game process memory reading, ZERO DLL injection, ZERO anti-cheat bypass.
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from live_poe2_trail import MapTrail  # noqa: E402
from live_poe2_window import WindowFrameStream  # noqa: E402
from live_poe2_loop import FastControlLoop, _infer_flags_for_mode  # noqa: E402
from live_poe2_build import (  # noqa: E402
    get_build,
    get_passive_recommendation,
    list_build_summaries,
    read_clipboard_text,
    score_item_for_build,
)
from live_poe2_campaign import (  # noqa: E402
    CampaignMacroBrain,
    DEFAULT_STATE_PATH,
    build_macro_from_args,
    find_step_by_act,
    find_step_by_id,
    load_campaign_steps,
)
from live_poe2_capture import (  # noqa: E402
    HUD_H,
    HUD_W,
    WINDOW_TITLE,
    LiveSignalExtractor,
    Mp4Recorder,
    ScreenCaptureSource,
    VideoFrameSource,
    av,
    clamp_unit,
    cv2,
    enable_dpi_awareness,
    enum_monitor_rects,
    estimate_camera_flow,
    find_window_client_rect,
    finite_float,
    mss,
    parse_poe2_hud_orbs,
    parse_region_arg,
    phase_correlate_numpy,
    validate_subdir_name,
)
from live_poe2_control import ControllerConfig, DEFAULT_KEYBINDS, DesktopController  # noqa: E402
from live_poe2_render import (  # noqa: E402
    HudRenderer,
    compute_bar_display_scores,
    is_hard_scene_cut,
)
from live_poe2_rpc import (  # noqa: E402
    ACTION_NAMES,
    CMD_INFER,
    CMD_RESET,
    CMD_SHUTDOWN,
    FLAG_FAST_ACTOR_ONLY,
    FLAG_REFLEX_ONLY,
    FLAG_WANT_IMAGINED_RGB,
    MAX_JSON_BYTES,
    MAX_PAYLOAD_BYTES,
    REQ_HDR,
    REQ_MAGIC,
    RESP_HDR,
    RESP_MAGIC,
    AsyncInferenceWorker,
    LiveEngineClient,
    encode_request,
    read_exact,
    read_response,
    resolve_engine_cmd,
    write_all,
)


def paths_refer_to_same_file(a: Path, b: Path) -> bool:
    """Return True if two paths resolve to the same existing or target file."""
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    try:
        return a.resolve(strict=False) == b.resolve(strict=False)
    except OSError:
        return str(a) == str(b)


def build_controller_from_args(args: argparse.Namespace, build: dict[str, Any] | None) -> DesktopController:
    """Construct a fail-safe `DesktopController` tuned to CLI args and active PoE2 build profile."""
    kb = dict(DEFAULT_KEYBINDS)
    move_style = getattr(args, "move_style", None) or "wasd"
    if isinstance(build, dict):
        cp = build.get("combat_profile") or {}
        if isinstance(cp.get("keybinds"), dict):
            kb.update({str(k): str(v) for k, v in cp["keybinds"].items()})
        if getattr(args, "move_style", None) is None and cp.get("move_style") in ("wasd", "click"):
            move_style = str(cp["move_style"])
    # Never allow OS input dispatch while replaying a video file.
    enable = bool(getattr(args, "enable_control", False)) and (getattr(args, "video", None) is None)
    cfg = ControllerConfig(
        enable_control=enable,
        window_title=getattr(args, "window", None) or "Path of Exile 2",
        move_style=move_style,
        keybinds=kb,
        tap_duration_s=(
            0.085 if getattr(args, "build", None) == "ice_strike_monk"
            and getattr(args, "campaign_step", None) == "a1_riverbank"
            and move_style == "wasd" else ControllerConfig.tap_duration_s
        ),
    )
    return DesktopController(cfg)


def format_build_note(build: dict[str, Any] | None, level: int = 45) -> str:
    """Build a concise one-line passive-tree & build summary for the HUD console."""
    if not isinstance(build, dict):
        return ""
    tree = get_passive_recommendation(build, level)
    early = build.get("starter") or {}
    if level <= early.get("max_level", 0):
        return f"{early['name']} L{level} · {tree}"
    name = str(build.get("name") or build.get("id") or "Build")
    return f"Build: {name} (Lv{level}) \u00b7 Tree: {tree}" if tree else f"Build: {name}"


def _make_source(args: argparse.Namespace) -> ScreenCaptureSource | VideoFrameSource | WindowFrameStream:
    if args.video:
        return VideoFrameSource(args.video, loop=not args.no_loop)
    if args.region:
        return ScreenCaptureSource(region=parse_region_arg(args.region))
    if args.monitor is not None:
        return ScreenCaptureSource(monitor=args.monitor)
    source = WindowFrameStream if getattr(args, "native_window", False) else ScreenCaptureSource
    return source(
        window=args.window or "Path of Exile 2",
        compact=bool(args.enable_control and not args.campaign_ocr),
    )


class PolicyAudit:
    """Measure raw policy diversity on distinct inference calls before any campaign override."""

    def __init__(self) -> None:
        self.actions: Counter[str] = Counter()
        self.invalid = 0
        self.longest_run = self._run = 0
        self._last = None

    def update(self, tel: dict[str, Any]) -> None:
        """Count one model result. Invalid outputs and resets break a streak."""
        action = tel.get("chosen_action_name")
        if not tel.get("recommendation_valid", True) or not isinstance(action, str) or not action:
            self.invalid += 1
            self._last = None
            return
        self.actions[action] += 1
        self._run = self._run + 1 if self._last == action and tel.get("tick_idx") != 0 else 1
        self._last = action
        self.longest_run = max(self.longest_run, self._run)

    def report(self) -> dict[str, Any]:
        """Return the action histogram and entropy in bits, excluding rejected outputs."""
        n = sum(self.actions.values())
        return {
            "valid": n,
            "invalid": self.invalid,
            "actions": dict(self.actions),
            "longest_run": self.longest_run,
            "dominant_fraction": max(self.actions.values(), default=0) / n if n else None,
            "entropy_bits": sum((k / n) * math.log2(n / k) for k in self.actions.values()) if n else None,
        }


def run_headless(
    args: argparse.Namespace,
    client: Any,
    *,
    source: VideoFrameSource | None = None,
    recorder: Mp4Recorder | None = None,
) -> None:
    """Run non-interactive MP4-to-HUD-MP4 rendering through `omni-poe2 live`."""
    if source is None and not args.video:
        raise SystemExit("--headless-out requires --video <path.mp4>")
    if args.video is not None and args.headless_out is not None and paths_refer_to_same_file(args.video, args.headless_out):
        raise SystemExit(f"--headless-out cannot overwrite input --video file: {args.headless_out}")
    src = source if source is not None else VideoFrameSource(args.video, loop=False)
    rec: Mp4Recorder | None = recorder
    audit = PolicyAudit() if getattr(args, "policy_audit", False) else None
    mode = getattr(args, "mode", None) or ("fast" if getattr(args, "fast_actor_only", False) else "mpc")
    build = get_build(getattr(args, "build", None)) if getattr(args, "build", None) else None
    build_note = format_build_note(build, int(getattr(args, "level", 45) or 45))
    macro = build_macro_from_args(args, clock=lambda: fi / src_fps)
    show_cursor = not bool(getattr(args, "no_cursor", False))
    try:
        ext, hud = LiveSignalExtractor(), HudRenderer(client.ready)
        src_fps = max(1, int(round(src.fps)))
        out_fps = int(getattr(args, "out_fps", 0) or 0) or src_fps
        model_hz = finite_float(getattr(args, "model_hz", 4.0), 4.0)
        stride = max(1, int(round(src.fps / model_hz))) if model_hz > 0.0 else 1
        if rec is None:
            rec = Mp4Recorder(args.headless_out, fps=out_fps)
        tel, imag, infer_frame, live_hz = None, None, None, 0.0
        fa, rx = _infer_flags_for_mode(mode, mode == "fast")
        max_f = args.max_frames if args.max_frames and args.max_frames > 0 else 10**9
        for fi in range(max_f):
            frame = src.read_frame()
            if frame is None:
                break
            if hasattr(src, "consume_rewound") and src.consume_rewound():
                ext.reset()
                if macro is not None:
                    macro.reset_runtime()
                hud.reset_history()
                client.reset()
                tel, imag, infer_frame, live_hz = None, None, None, 0.0
            if fi % stride == 0 or tel is None:
                fr_rgb = np.asarray(frame, dtype=np.uint8)
                hp, mana, act, flow, _ = ext.update(fr_rgb)
                t0 = time.perf_counter()
                infer_kw: dict[str, Any] = {
                    "hp_pct": hp,
                    "mana_pct": mana,
                    "obs_action": act,
                    "obs_flow": flow,
                    "want_imagined_rgb": mode == "mpc",
                    "fast_actor_only": fa,
                    "horizon": args.horizon,
                    "sample_steps": args.sample_steps,
                }
                if rx:
                    infer_kw["reflex_only"] = True
                tel, imag = client.infer(frame, **infer_kw)
                if audit is not None:
                    audit.update(tel)
                if macro is not None:
                    tel = macro.apply(fr_rgb, tel, obs_flow_speed=flow)
                infer_frame = frame
                live_hz = 1.0 / max(1e-4, time.perf_counter() - t0)
            rec.write(
                hud.render(
                    frame,
                    tel,
                    imag,
                    infer_frame_pil=infer_frame,
                    live_hz=live_hz,
                    fast_actor_ui=fa,
                    mode_ui=mode,
                    control_status="DRY-RUN" if show_cursor else "READ-ONLY",
                    preview_time=fi / src_fps,
                    show_cursor=show_cursor,
                    build_note=build_note,
                    macro_note=macro.format_objective_note() if (macro is not None and macro.enabled) else "",
                    horizon_ui=args.horizon,
                    status_note=src.status_note,
                )
            )
    finally:
        try:
            if rec is not None:
                rec.close()
        finally:
            src.close()
    if audit is not None:
        print(json.dumps({"policy_audit": audit.report()}, sort_keys=True), flush=True)
    if recorder is None and rec is not None:
        print(f"Saved headless live Co-Pilot HUD ({rec.frames} frames @ {out_fps} FPS) -> {args.headless_out}", flush=True)


def _terminal_key() -> str:
    """Read a campaign command only from the operator's interactive console."""
    if not sys.stdin or not sys.stdin.isatty():
        return ""
    if sys.platform == "win32":
        import msvcrt

        if not msvcrt.kbhit():
            return ""
        key = msvcrt.getwch()
        if key in ("\0", "\xe0"):
            msvcrt.getwch()  # Discard the scan code of a function key.
            return ""
        return key.lower()
    import select

    return sys.stdin.readline().strip().lower() if select.select([sys.stdin], [], [], 0)[0] else ""


def _terminal_campaign(runner: FastControlLoop) -> None:
    key = _terminal_key()
    if key == "n":
        runner.advance_macro_step()
    elif key == "g":
        runner.prev_macro_step()


def run_no_gui(args: argparse.Namespace, client: LiveEngineClient) -> None:
    """Ultra-low-latency 60+ Hz headless terminal control loop (zero Pillow/Tkinter overhead)."""
    enable_dpi_awareness()
    build = get_build(args.build) if args.build else None
    controller = build_controller_from_args(args, build)
    macro = build_macro_from_args(args)
    mode = args.mode or ("fast" if args.fast_actor_only else "hybrid")
    runner = FastControlLoop(
        lambda: _make_source(args),
        client,
        controller,
        model_hz=args.model_hz,
        mode=mode,
        horizon=args.horizon,
        sample_steps=args.sample_steps,
        want_imagined_rgb=False,
        macro=macro,
    )
    macro_hdr = f" macro={macro.format_objective_note()}" if (macro is not None and macro.enabled) else ""
    print(
        f"[FOLO-OMNI 60Hz] mode={mode} status={controller.status_label}{macro_hdr} "
        f"(F8=Arm/Disarm, F9/Esc=Kill, Ctrl+C=Quit)",
        flush=True,
    )
    if macro is not None and sys.stdin and sys.stdin.isatty():
        print("In this terminal, N advances a step and G goes back." + ("" if sys.platform == "win32" else " Press Enter to confirm."), flush=True)
    last_print = 0.0
    try:
        while True:
            # Poll global F8/F9/Esc at ~40 Hz on the main thread even if RPC is temporarily blocked.
            controller.poll_global_hotkeys()
            if macro is not None:
                _terminal_campaign(runner)
            _, tel, _, _, err, hz, note, eof = runner.snapshot()
            now = time.monotonic()
            if eof:
                if err:
                    print(f"[error] {err}", file=sys.stderr, flush=True)
                break
            if (now - last_print) >= 0.5:
                last_print = now
                if err:
                    print(f"[warn] {err}", flush=True)
                elif tel:
                    ctrl = tel.get("control") if isinstance(tel.get("control"), dict) else {}
                    md = tel.get("macro") if isinstance(tel.get("macro"), dict) else None
                    m_tag = f" | MACRO={md.get('state', '-')}" if md else ""
                    sensor = "SCREEN ONLY" if tel.get("screen_only") else f"DET {tel.get('detect_ms', 0.0):4.1f}ms"
                    print(
                        f"[tick {tel.get('tick_idx', 0):5d}] {hz:5.1f} Hz | {sensor} | "
                        f"{tel.get('chosen_action_name', '-'):15s} | aim=({ctrl.get('aim_x', 0.5):.2f},{ctrl.get('aim_y', 0.46):.2f})"
                        f"{m_tag} | {controller.status_label}",
                        flush=True,
                    )
                elif note:
                    print(f"[wait] {note}", flush=True)
            time.sleep(0.025)
    except KeyboardInterrupt:
        pass
    finally:
        runner.stop()


def run_gui(args: argparse.Namespace, client: LiveEngineClient) -> None:
    """Launch the interactive 1280x720 Tkinter Live Co-Pilot HUD with decoupled 60+ Hz worker."""
    enable_dpi_awareness()
    import tkinter as tk
    from PIL import ImageTk

    build = get_build(args.build) if args.build else None
    build_note = format_build_note(build, args.level)
    controller = build_controller_from_args(args, build)
    macro = build_macro_from_args(args)
    init_mode = args.mode or ("fast" if args.fast_actor_only else "mpc")
    # Only cycle modes that the running Rust `LiveSession::resolve_tick_mode` can honor per tick.
    if init_mode == "hybrid":
        mode_cycle: tuple[str, ...] = ("hybrid", "reflex", "fast")
    elif init_mode == "mpc":
        mode_cycle = ("mpc", "reflex", "fast")
    elif init_mode == "reflex":
        mode_cycle = ("reflex", "fast")
    else:
        mode_cycle = ("fast", "reflex")
    runner: FastControlLoop | None = None
    root: tk.Tk | None = None
    st: dict[str, Any] = {
        "run": True,
        "paused": False,
        "boxes": True,
        "cursor": not args.no_cursor,
        "imag": True,
        "sync": False,
        "mode": init_mode,
        "horizon": int(args.horizon),
        "rewound_gen": 0,
        "tk": None,
        "rec": None,
        "rec_note": "",
        "item_note": "",
    }

    def shutdown(_ev=None) -> None:
        st["run"] = False
        if st["rec"] is not None:
            with contextlib.suppress(Exception):
                st["rec"].close()
            st["rec"] = None
        if runner is not None:
            with contextlib.suppress(Exception):
                runner.stop()
        else:
            with contextlib.suppress(Exception):
                controller.close()
        if root is not None:
            with contextlib.suppress(Exception):
                root.quit()

    try:
        hud = HudRenderer(client.ready)
        if args.record:
            st["rec"] = Mp4Recorder(args.record, fps=args.target_fps)
        root = tk.Tk()
        root.title("FOLO-OMNI 60Hz CO-PILOT (OPT-IN CTRL · F8 ARM)" if controller.enabled else WINDOW_TITLE)
        root.configure(bg="#08090b")
        root.geometry(f"{HUD_W}x{HUD_H}")
        lbl = tk.Label(root, bg="#08090b", bd=0, highlightthickness=0)
        lbl.pack(fill=tk.BOTH, expand=True)

        runner = FastControlLoop(
            lambda: _make_source(args),
            client,
            controller,
            model_hz=args.model_hz,
            mode=init_mode,
            horizon=args.horizon,
            sample_steps=args.sample_steps,
            want_imagined_rgb=True,
            macro=macro,
        )

        def on_key(ev) -> None:
            k = (ev.keysym or "").lower()
            if k in ("q", "escape"):
                controller.set_armed(False)
                shutdown()
            elif k == "f8":
                if not controller.uses_global_hotkeys:
                    controller.toggle_armed()
            elif k == "f9":
                controller.set_armed(False)
            elif k == "space":
                hud.reset_history()
                if runner is not None:
                    runner.request_reset()
            elif k == "f":
                nxt = mode_cycle[(mode_cycle.index(st["mode"]) + 1) % len(mode_cycle)] if st["mode"] in mode_cycle else mode_cycle[0]
                st["mode"] = nxt
                if runner is not None:
                    runner.set_options(mode=nxt)
            elif k == "h":
                st["horizon"] = 4 if st["horizon"] == 2 else 2
                if runner is not None:
                    runner.set_options(horizon=st["horizon"])
            elif k == "c":
                raw = read_clipboard_text(tk_root=root)
                active_b = build if build is not None else get_build(None)
                if raw and "rarity:" in raw.lower():
                    ev_item = score_item_for_build(raw, active_b, level=args.level)
                    st["item_note"] = ev_item.summary
                else:
                    st["item_note"] = "Hover a PoE2 item and press Ctrl+C first, then press [C] to score"
            elif k == "m" and macro is not None:
                if runner is not None:
                    runner.toggle_macro()
                else:
                    macro.toggle_enabled()
                    controller.release_all()
            elif k == "n" and macro is not None:
                if runner is not None:
                    runner.advance_macro_step()
                else:
                    macro.advance_step()
            elif k == "g" and macro is not None:
                if runner is not None:
                    runner.prev_macro_step()
                else:
                    macro.prev_step()
            elif k in ("i", "b", "p", "s"):
                key_map = {"i": "imag", "b": "boxes", "p": "paused", "s": "sync"}
                st[key_map[k]] = not st[key_map[k]]
                if runner is not None:
                    runner.set_options(paused=st["paused"], want_imag=st["imag"])
            elif k == "r":
                try:
                    if st["rec"] is not None:
                        rec_path = st["rec"].path
                        st["rec"].close()
                        st["rec"] = None
                        print(f"Saved live recording -> {rec_path}", flush=True)
                    elif av is not None:
                        p = Path(f"poe2_live_{int(time.time())}.mp4")
                        if args.video is not None and paths_refer_to_same_file(args.video, p):
                            raise RuntimeError(f"recording output collides with input --video: {p}")
                        st["rec"] = Mp4Recorder(p, fps=args.target_fps)
                        st["rec_note"] = ""
                        print(f"Started recording -> {p}", flush=True)
                    else:
                        st["rec_note"] = "Recording unavailable: install PyAV (`pip install av`)"
                except Exception as exc:
                    st["rec_note"] = f"Record error: {exc}"
                    st["rec"] = None

        root.bind("<KeyPress>", on_key)
        root.protocol("WM_DELETE_WINDOW", shutdown)
        frame_ms = max(16, int(round(1000.0 / max(1, args.target_fps))))

        def tick() -> None:
            if not st["run"]:
                return
            assert runner is not None and root is not None
            try:
                controller.poll_global_hotkeys()
                rw_gen = runner.consume_rewound_gen(st["rewound_gen"])
                if rw_gen != st["rewound_gen"]:
                    st["rewound_gen"] = rw_gen
                    hud.reset_history()
                fr, tel, imag, src_frame, err, hz, note, eof = runner.snapshot()
                if eof:
                    if err:
                        print(f"[error] {err}", file=sys.stderr, flush=True)
                    shutdown()
                    return
                display_note = st["rec_note"] or note
                canvas = hud.render(
                    fr,
                    tel,
                    imag,
                    infer_frame_pil=src_frame,
                    sync_viewport=st["sync"],
                    live_hz=hz,
                    show_boxes=st["boxes"],
                    show_cursor=st["cursor"],
                    show_imag=st["imag"],
                    paused=st["paused"],
                    recording=st["rec"] is not None,
                    fast_actor_ui=st["mode"] == "fast",
                    mode_ui=st["mode"],
                    control_status=controller.status_label,
                    build_note=build_note,
                    item_note=st["item_note"],
                    macro_note=macro.format_objective_note() if (macro is not None and macro.enabled) else "",
                    horizon_ui=st["horizon"],
                    status_note=display_note,
                    error_msg=err,
                )
                if st["rec"] is not None and not st["paused"]:
                    try:
                        st["rec"].write(canvas)
                    except Exception as exc:
                        st["rec_note"] = f"Record error: {exc}"
                        with contextlib.suppress(Exception):
                            st["rec"].close()
                        st["rec"] = None
                st["tk"] = ImageTk.PhotoImage(canvas)
                lbl.configure(image=st["tk"])
            except Exception as exc:
                st["rec_note"] = f"HUD error: {exc}"
            finally:
                if st["run"]:
                    with contextlib.suppress(Exception):
                        root.after(frame_ms, tick)

        root.after(10, tick)
        root.mainloop()
    finally:
        shutdown()
        if root is not None:
            with contextlib.suppress(Exception):
                root.destroy()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Real-Time 60+ Hz FOLO-Omni PoE2 Co-Pilot HUD, Controller & Build Advisor."
    )
    for flag, kw in (
        ("--native-window", dict(action="store_true", help="Use Windows Graphics Capture on a borderless game window")),
        ("--window", dict(default=None, help="Window title substring (default: 'Path of Exile 2')")),
        ("--monitor", dict(type=int, default=None, help="Monitor index (1-based)")),
        ("--region", dict(default=None, help="Screen region x,y,w,h")),
        ("--video", dict(type=Path, default=None, help="MP4 video file input (via PyAV)")),
        ("--no-loop", dict(action="store_true")),
        ("--exe", dict(type=Path, default=None)),
        ("--work-dir", dict(type=Path, default=Path("work-omni-poe2"))),
        ("--out-subdir", dict(default="out")),
        ("--device", dict(choices=["gpu", "cpu"], default="gpu")),
        ("--actor-critic", dict(type=Path, default=None)),
        ("--value-head", dict(type=Path, default=None)),
        ("--f16", dict(action="store_true")),
        ("--tensor-cores", dict(action="store_true")),
        ("--full-encode-prior", dict(action="store_true")),
        ("--mode", dict(choices=["reflex", "hybrid", "fast", "mpc"], default=None, help="Engine mode (reflex/hybrid=60+ Hz)")),
        ("--encounter-q", dict(type=int, choices=(0, 1, 2, 3), default=0,
                              help="Blend 1 to 3 enemy-layout Q critics from the model folder (0 disables)")),
        ("--enemy-proposals", dict(action="store_true", help="Allow motion-confirmed weak enemy boxes on the Riverbank (requires a matching engine)")),
        ("--reflex-stride", dict(type=int, default=15, help="System-2 world-model refresh period in hybrid mode")),
        ("--horizon", dict(type=int, default=2, choices=[1, 2, 3, 4])),
        ("--sample-steps", dict(type=int, default=2, choices=[1, 2, 3, 4, 5, 6, 7, 8])),
        ("--fast-actor-only", dict(action="store_true")),
        ("--model-hz", dict(type=float, default=None, help="Target inference Hz (default: 60 for reflex/hybrid, 4 for mpc; 0=uncapped)")),
        ("--target-fps", dict(type=int, default=30)),
        ("--out-fps", dict(type=int, default=0, help="Override headless MP4 output FPS (0 = match input video)")),
        ("--record", dict(type=Path, default=None)),
        ("--headless-out", dict(type=Path, default=None)),
        ("--policy-audit", dict(action="store_true", help="Report action diversity before campaign overrides on headless video replay")),
        ("--max-frames", dict(type=int, default=0)),
        ("--enable-control", dict(action="store_true", help="Enable opt-in Windows SendInput control (disarmed until F8)")),
        ("--move-style", dict(choices=["wasd", "click"], default=None, help="Movement style for live control")),
        ("--no-gui", dict(action="store_true", help="Run ultra-low-latency 60+ Hz headless terminal loop")),
        ("--no-cursor", dict(action="store_true", help="Hide virtual aim cursor & live keybind strip")),
        ("--build", dict(default=None, help="Active PoE2 SSF build profile id (see --list-builds)")),
        ("--level", dict(type=int, default=45, help="Character level (1..100) for passive-tree guidance")),
        ("--list-builds", dict(action="store_true", help="List curated current-meta PoE2 SSF builds and exit")),
        ("--score-item", dict(type=Path, default=None, help="Score a PoE2 Ctrl+C item text file against --build and exit")),
        ("--equipped", dict(type=Path, help="Compare --score-item with this equipped quarterstaff text (Monk Lv1–19)")),
        ("--campaign", dict(action="store_true", help="Enable two-layer Campaign Macro-Brain (navigation, loot, unstuck, respawn, Acts 1-6)")),
        ("--act", dict(type=int, default=None, help="Start/jump Campaign Macro-Brain to Act 1..6 (implies --campaign)")),
        ("--follow-trail", dict(type=Path, help="Follow a Riverbank corner-map route (.npz)")),
        ("--reverse-trail", dict(action="store_true", help="Return along --follow-trail in reverse order")),
        ("--campaign-step", dict(default=None, help="Start/jump Campaign Macro-Brain to a specific step id (implies --campaign)")),
        ("--campaign-state", dict(type=Path, default=None, help="Path to persist campaign progress JSON (implies --campaign)")),
        ("--campaign-ocr", dict(action="store_true", help="Enable optional non-blocking pytesseract zone-header OCR auto-advance (implies --campaign)")),
        ("--list-campaign", dict(action="store_true", help="List the curated PoE2 Acts 1-6 campaign route and permanent rewards, then exit")),
    ):
        ap.add_argument(flag, **kw)
    return ap


def validate_cli_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Validate CLI arguments BEFORE spawning the Rust `omni-poe2 live` subprocess."""
    if not (1 <= int(args.level) <= 100):
        ap.error(f"--level must be in 1..100 (got {args.level})")
    if args.build is not None:
        try:
            get_build(args.build)
        except ValueError as exc:
            ap.error(str(exc))
    if getattr(args, "act", None) is not None and getattr(args, "campaign_step", None) is not None:
        ap.error("pass either --act or --campaign-step, not both")
    if getattr(args, "act", None) is not None:
        try:
            find_step_by_act(load_campaign_steps(), args.act)
        except ValueError as exc:
            ap.error(str(exc))
    if getattr(args, "campaign_step", None) is not None:
        try:
            find_step_by_id(load_campaign_steps(), args.campaign_step)
        except ValueError as exc:
            ap.error(str(exc))
    if args.reverse_trail and not args.follow_trail:
        ap.error("--reverse-trail requires --follow-trail")
    if args.follow_trail:
        if args.campaign_step != "a1_riverbank" or args.build != "ice_strike_monk" or args.move_style != "wasd":
            ap.error("--follow-trail requires --campaign-step a1_riverbank --build ice_strike_monk --move-style wasd")
        for other in (args.campaign_state, args.headless_out, args.record):
            if other is not None and paths_refer_to_same_file(args.follow_trail, other):
                ap.error("--follow-trail cannot share a path with campaign state or an output")
        try:
            args.map_guide = MapTrail.load(args.follow_trail, reverse=args.reverse_trail)
        except ValueError as exc:
            ap.error(str(exc))
    c_state = getattr(args, "campaign_state", None)
    if c_state is not None and c_state.is_dir():
        ap.error(f"--campaign-state must be a file path, not a directory: {c_state}")
    if getattr(args, "equipped", None) is not None:
        if args.score_item is None:
            ap.error("--equipped requires --score-item")
        if not args.equipped.is_file():
            ap.error(f"--equipped file not found: {args.equipped}")
        profile = get_build(args.build).get("starter") or {}
        if args.level > profile.get("max_level", 0):
            ap.error("--equipped requires --build ice_strike_monk --level 1..19")
    if getattr(args, "score_item", None) is not None and not args.score_item.is_file():
        ap.error(f"--score-item file not found: {args.score_item}")
    if getattr(args, "list_builds", False) or getattr(args, "list_campaign", False) or getattr(args, "score_item", None) is not None:
        return args
    has_campaign = (
        getattr(args, "campaign", False)
        or getattr(args, "act", None) is not None
        or getattr(args, "campaign_step", None) is not None
        or c_state is not None
        or getattr(args, "campaign_ocr", False)
    )
    if args.mode is None:
        if args.fast_actor_only:
            args.mode = "fast"
        elif getattr(args, "no_gui", False) or getattr(args, "enable_control", False) or has_campaign:
            args.mode = "hybrid"
        else:
            args.mode = "mpc"
    if args.encounter_q and (args.mode == "mpc" or args.value_head):
        ap.error("--encounter-q needs an actor-critic and reflex, hybrid or fast mode")
    if args.model_hz is None:
        args.model_hz = 60.0 if args.mode in ("reflex", "hybrid") else 4.0
    if args.mode == "hybrid" and args.reflex_stride < 2:
        ap.error(f"--reflex-stride must be >= 2 for --mode hybrid (got {args.reflex_stride})")
    try:
        args.out_subdir = validate_subdir_name("--out-subdir", args.out_subdir)
    except ValueError as exc:
        ap.error(str(exc))
    if args.headless_out is not None and args.video is None:
        ap.error("--headless-out requires --video <path.mp4>")
    if args.video is not None and not args.video.is_file():
        ap.error(f"--video file not found: {args.video}")
    if args.video is not None and args.headless_out is not None and paths_refer_to_same_file(args.video, args.headless_out):
        ap.error(f"--headless-out cannot refer to the same file as --video: {args.headless_out}")
    if args.video is not None and args.record is not None and paths_refer_to_same_file(args.video, args.record):
        ap.error(f"--record cannot refer to the same file as --video: {args.record}")
    eff_state = c_state if c_state is not None else (DEFAULT_STATE_PATH if (has_campaign and args.video is None) else None)
    if eff_state is not None:
        for flag_name, other in (("--video", args.video), ("--headless-out", args.headless_out), ("--record", args.record)):
            if other is not None and paths_refer_to_same_file(eff_state, other):
                ap.error(f"campaign state path cannot refer to the same file as {flag_name}: {eff_state}")
    if args.region is not None:
        try:
            parse_region_arg(args.region)
        except ValueError as exc:
            ap.error(str(exc))
    if args.policy_audit and args.headless_out is None:
        ap.error("--policy-audit requires --headless-out")
    if args.native_window and (args.monitor is not None or args.region is not None or args.video):
        ap.error("--native-window requires a window source")
    if args.enable_control and (args.monitor is not None or args.region is not None):
        ap.error("--enable-control requires --window <title> capture so inputs are bound strictly to the captured window")
    if args.monitor is not None and args.monitor < 1:
        ap.error(f"--monitor must be >= 1 (got {args.monitor})")
    if not math.isfinite(args.model_hz) or args.model_hz < 0.0:
        ap.error(f"--model-hz must be finite and >= 0 (got {args.model_hz})")
    if args.target_fps < 1:
        ap.error(f"--target-fps must be >= 1 (got {args.target_fps})")
    if args.out_fps < 0:
        ap.error(f"--out-fps must be >= 0 (got {args.out_fps})")
    return args


def main() -> None:
    ap = build_arg_parser()
    args = validate_cli_args(ap, ap.parse_args())
    if args.list_builds:
        for bid, name, tier in list_build_summaries():
            b = get_build(bid)
            print(f"  {bid:24s} | {tier:15s} | {name} ({b.get('ascendancy', '')})")
            print(f"    Tree (Lv{args.level}): {get_passive_recommendation(b, args.level)}")
            early = b.get("starter") or {}
            if args.level <= early.get("max_level", 0):
                print("    Starter bindings · " + " · ".join(
                    f"{x['bind']} {x['gem']}" for x in early["skill_links"]
                ))
        return
    if args.list_campaign:
        for st in load_campaign_steps():
            tag = "TOWN" if st.is_town else f"Lv{st.target_level:02d}"
            print(f"  Act {st.act} | {st.id:26s} | {tag:4s} | {st.zone_name}")
            print(f"         Goal: {st.objective}")
            if st.permanent_reward:
                print(f"         Bonus: {st.permanent_reward}")
        return
    if args.score_item is not None:
        b = get_build(args.build)
        try:
            ev = score_item_for_build(
                args.score_item.read_text(encoding="utf-8-sig"), b, level=args.level,
                equipped=args.equipped.read_text(encoding="utf-8-sig") if args.equipped else None,
            )
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        print(ev.summary)
        if ev.highlights and args.level > (b.get("starter") or {}).get("max_level", 0):
            print("  Strengths:", ", ".join(ev.highlights))
        if ev.missing:
            print("  Missing key mods:", ", ".join(ev.missing))
        return

    client = LiveEngineClient(resolve_engine_cmd(args))
    try:
        if args.headless_out is not None:
            run_headless(args, client)
        elif args.no_gui:
            run_no_gui(args, client)
        else:
            run_gui(args, client)
    finally:
        client.close()


if __name__ == "__main__":
    main()
