"""Live screen, model and input scheduling for the PoE2 HUD."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from live_poe2_campaign import CampaignMacroBrain
from live_poe2_capture import LiveSignalExtractor, ScreenCaptureSource, VideoFrameSource
from live_poe2_control import MAX_INPUT_AGE_S, DesktopController, TapStatus
from live_poe2_navigation import PreparedScan
from live_poe2_rpc import AsyncInferenceWorker
from live_poe2_window import WindowFrameStream


def _infer_flags_for_mode(mode: str, fast_actor_only: bool) -> tuple[bool, bool]:
    m = (mode or "").lower()
    if m == "reflex":
        return False, True
    if m == "fast" or fast_actor_only:
        return True, False
    return False, False


def _fresh_model(
    worker: AsyncInferenceWorker, frame: Any, kwargs: dict[str, Any], captured_at: float, screen_active: bool
) -> tuple[dict[str, Any] | None, Any]:
    """Queue the newest observation without waiting for an older GPU call or acting on stale boxes."""
    worker.submit(dict(kwargs, frame_pil=frame, captured_at=captured_at))
    tel, imag, _, error, model_hz = worker.snapshot()
    if error:
        raise RuntimeError(error)
    age = time.perf_counter() - tel["captured_at"] if tel is not None else float("inf")
    if tel is not None and 0.0 <= age < MAX_INPUT_AGE_S:
        return dict(
            tel,
            hp_pct=kwargs["hp_pct"],
            mana_pct=kwargs["mana_pct"],
            model_age_ms=1000 * age,
            model_hz=model_hz,
        ), imag
    if not screen_active:
        return None, None
    return _screen_only(kwargs, model_hz), None


def _screen_only(kwargs: dict[str, Any], model_hz: float) -> dict[str, Any]:
    """Use current orb readings without carrying any model command or boxes forward."""
    return {
        "hp_pct": kwargs["hp_pct"],
        "mana_pct": kwargs["mana_pct"],
        "cur_boxes": [],
        "cur_threat_risk": 0.0,
        "recommendation_valid": False,
        "screen_only": True,
        "model_hz": model_hz,
    }


class FastControlLoop:
    """Dedicated 60+ Hz capture -> RPC -> control thread decoupled from GUI Pillow rendering."""

    def __init__(
        self,
        source_factory: Callable[[], ScreenCaptureSource | VideoFrameSource | WindowFrameStream],
        client: Any,
        controller: DesktopController,
        *,
        model_hz: float,
        mode: str,
        horizon: int,
        sample_steps: int,
        want_imagined_rgb: bool,
        macro: CampaignMacroBrain | None = None,
    ) -> None:
        self._source_factory = source_factory
        self._client = client
        if hasattr(client, "mark_worker_owned"):
            client.mark_worker_owned()
        self._controller = controller
        self._macro = macro
        self._async: AsyncInferenceWorker | None = None
        self._min_dt = (1.0 / model_hz) if model_hz > 0.0 else 0.0
        self._lock = threading.Lock()
        self._stop = False
        self._stop_done = False
        self._paused = False
        self._reset_req = False
        self._reset_gen = 0
        self._rewound_gen = 0
        self._mode = mode
        self._horizon = horizon
        self._sample_steps = sample_steps
        self._want_imag = want_imagined_rgb
        self._frame: Any = None
        self._tel: dict[str, Any] | None = None
        self._imag: Any = None
        self._src_frame: Any = None
        self._err: str | None = None
        self._hz: float = 0.0
        self._status_note: str = ""
        self._eof = False
        self._thread = threading.Thread(target=self._run, name="folo-60hz-loop", daemon=True)
        self._thread.start()

    def set_options(
        self,
        *,
        mode: str | None = None,
        horizon: int | None = None,
        paused: bool | None = None,
        want_imag: bool | None = None,
    ) -> None:
        with self._lock:
            if mode is not None:
                self._mode = mode
            if horizon is not None:
                self._horizon = horizon
            if paused is not None:
                if paused and not self._paused:
                    # Invalidate any in-flight pre-pause RPC and reset transient macro timers/OCR debounce.
                    self._reset_gen += 1
                    if self._macro is not None:
                        self._macro.reset_runtime()
                    self._controller.release_all()
                self._paused = paused
            if want_imag is not None:
                self._want_imag = want_imag

    def request_reset(self) -> None:
        with self._lock:
            self._reset_gen += 1
            self._reset_req = True
            self._tel = None
            self._imag = None
            self._src_frame = None
            self._err = None
            self._hz = 0.0
            self._controller.release_all()

    def toggle_macro(self) -> bool:
        """Atomically toggle `CampaignMacroBrain`, invalidate any in-flight tick, and release keys."""
        with self._lock:
            if self._macro is None:
                return False
            on = self._macro.toggle_enabled()
            self._reset_gen += 1
            self._controller.release_all()
            return on

    def advance_macro_step(self) -> None:
        snap: tuple[int, str, list[str]] | None = None
        with self._lock:
            if self._macro is not None:
                self._macro.advance_step(persist=False)
                snap = self._macro.snapshot_progress()
                self._reset_gen += 1
                self._controller.release_all()
        if snap is not None and self._macro is not None:
            self._macro.persist_progress(*snap)

    def prev_macro_step(self) -> None:
        snap: tuple[int, str, list[str]] | None = None
        with self._lock:
            if self._macro is not None:
                self._macro.prev_step(persist=False)
                snap = self._macro.snapshot_progress()
                self._reset_gen += 1
                self._controller.release_all()
        if snap is not None and self._macro is not None:
            self._macro.persist_progress(*snap)

    def consume_rewound_gen(self, last_seen: int) -> int:
        with self._lock:
            return self._rewound_gen if self._rewound_gen != last_seen else last_seen

    def snapshot(self) -> tuple[Any, dict[str, Any] | None, Any, Any, str | None, float, str, bool]:
        with self._lock:
            return (
                self._frame,
                self._controller.display_telemetry(self._tel),
                self._imag,
                self._src_frame,
                self._err,
                self._hz,
                self._status_note,
                self._eof,
            )

    @contextlib.contextmanager
    def _observation(
        self,
        frame: np.ndarray,
        tel: dict[str, Any] | None,
        captured_at: float,
        screen_active: bool,
        generation: int,
    ) -> Iterator[tuple[dict[str, Any] | None, PreparedScan | None, float, TapStatus | None] | None]:
        """Scan outside the lock, then validate age and generation under the commit lock."""
        macro = self._macro
        enabled = self._controller.enabled
        live = enabled or self._async is not None
        oldest = min(captured_at, (tel or {}).get("captured_at", captured_at))
        while True:
            pending = None
            if (
                macro is not None
                and isinstance(tel, dict)
                and (not live or 0 <= time.perf_counter() - oldest < MAX_INPUT_AGE_S)
            ):
                macro.set_navigation_active(
                    self._controller.navigation_active, disarmed=enabled and not self._controller.armed
                )
                boxes = tel.get("cur_boxes")
                pending = macro.prepare_scan(
                    frame,
                    det_boxes=boxes if isinstance(boxes, list) else None,
                    async_ocr=True,
                    frame_time=captured_at if enabled else None,
                    enemy_proposals=tel.get("enemy_proposals"),
                )
            with self._lock:
                if generation != self._reset_gen or self._reset_req or self._stop or self._paused:
                    yield None
                    return
                # Reading acknowledged taps can block behind the cursor worker. Check
                # the budget after that wait and after acquiring the campaign lock.
                taps = self._controller.tap_status if macro is not None else None
                with macro.decision_guard() if macro is not None else contextlib.nullcontext():
                    now = time.perf_counter()
                    if not live or 0 <= now - oldest < MAX_INPUT_AGE_S:
                        if enabled and tel is not None:
                            tel = dict(tel, captured_at=oldest)
                        yield tel, pending, oldest, taps
                        return
                    if not (
                        screen_active
                        and tel
                        and oldest < captured_at
                        and 0 <= now - captured_at < MAX_INPUT_AGE_S
                    ):
                        self._suspend_input()
                        self._capture_wait_locked("Frame expired during processing · inputs released")
                        yield None
                        return
            # Retry once without model boxes, proposals or commands. This also covers
            # an inference expiring while a fresh scan waits for the commit lock.
            tel = _screen_only(tel, tel["model_hz"])
            oldest = captured_at

    def _suspend_input(self) -> None:
        """Release held controls and invalidate navigation evidence on any interruption."""
        self._controller.release_all()
        if self._macro is not None:
            self._macro.set_navigation_active(False, interrupted=True)

    def _capture_wait_locked(self, note: str) -> None:
        """Show a capture interruption instead of a frozen recommendation and frame rate."""
        self._frame = self._src_frame = self._imag = self._tel = None
        self._hz = 0.0
        self._status_note = note

    def stop(self) -> None:
        with self._lock:
            if self._stop_done:
                return
            self._stop_done = True
            self._stop = True
        self._controller.close()
        self._thread.join(timeout=2.5)
        if self._thread.is_alive() and hasattr(self._client, "terminate_process"):
            self._client.terminate_process(wait_timeout=1.0)
            self._thread.join(timeout=2.0)
        if self._async is None and hasattr(self._client, "wait_or_terminate"):
            self._client.wait_or_terminate(graceful_timeout=2.0)

    def _run(self) -> None:
        src = None
        ext = LiveSignalExtractor()
        prev_loop = ema_dt = 0.0
        next_tick = 0.0
        was_paused = False
        last_video_frame: Any = None
        try:
            try:
                src = self._source_factory()
                if (
                    self._macro is not None
                    and self._macro.starter_monk
                    and not isinstance(src, VideoFrameSource)
                ):
                    # The capture loop already paces submissions. Always take its newest pending frame.
                    self._async = AsyncInferenceWorker(self._client, model_hz=0.0)
                model_context = None
            except Exception as exc:  # noqa: BLE001 - Report setup failures from capture plugins to the HUD.
                msg = f"Capture init failed: {exc}"
                with self._lock:
                    self._err = msg
                    self._status_note = msg
                    self._eof = True
                return
            while True:
                t_loop = time.perf_counter()
                with self._lock:
                    if self._stop:
                        break
                    paused = self._paused
                    do_reset = self._reset_req
                    self._reset_req = False
                    job_gen = self._reset_gen
                    mode = self._mode
                    horizon = self._horizon
                    steps = self._sample_steps
                    want_imag = self._want_imag

                self._controller.poll_global_hotkeys()
                if do_reset:
                    ext.reset()
                    if self._macro is not None:
                        self._macro.reset_runtime()
                    prev_loop = ema_dt = 0.0
                    last_video_frame = None
                    self._controller.release_all()
                    if self._async is None:
                        with contextlib.suppress(Exception):
                            self._client.reset()
                if paused:
                    was_paused = True
                    self._controller.release_all()
                    time.sleep(0.015)
                    continue
                if was_paused:
                    was_paused = False
                    if isinstance(src, VideoFrameSource):
                        src.reset_clock()

                try:
                    captured_at = time.perf_counter()
                    fr = src.read_frame_realtime() if isinstance(src, VideoFrameSource) else src.read_frame()
                    if isinstance(src, WindowFrameStream) and src.last_captured_at is not None:
                        captured_at = src.last_captured_at
                    note = src.status_note
                except Exception as exc:  # noqa: BLE001 - Any capture failure must suspend desktop input.
                    fr, note = None, f"Capture error: {exc}"
                self._controller.set_target_hwnd(getattr(src, "target_hwnd", None))
                if isinstance(src, VideoFrameSource) and src.consume_rewound():
                    ext.reset()
                    if self._macro is not None:
                        self._macro.reset_runtime()
                    prev_loop = ema_dt = 0.0
                    last_video_frame = None
                    with self._lock:
                        self._rewound_gen += 1
                        self._tel = None
                        self._imag = None
                        self._src_frame = None
                        self._controller.release_all()
                    with contextlib.suppress(Exception):
                        self._client.reset()
                if fr is None:
                    if self._async is not None and model_context is not None:
                        self._async.request_reset()
                        model_context = None
                    self._suspend_input()
                    if isinstance(src, VideoFrameSource) and not src.loop:
                        with self._lock:
                            self._eof = True
                        break
                    prev_loop = ema_dt = 0.0
                    with self._lock:
                        self._capture_wait_locked(note)
                    time.sleep(0.01)
                    continue
                # Do not advance model state or re-infer on duplicate cached frames from real-time video replay.
                if isinstance(src, VideoFrameSource) and fr is last_video_frame:
                    time.sleep(0.004)
                    continue
                if isinstance(src, VideoFrameSource):
                    last_video_frame = fr
                # Publish captured frame immediately so the HUD viewport renders smoothly even during slow MPC.
                with self._lock:
                    if not self._stop:
                        self._frame = fr
                        self._status_note = note

                try:
                    fr_rgb = getattr(src, "last_rgb", None) if isinstance(src, WindowFrameStream) else None
                    if fr_rgb is None:
                        fr_rgb = np.asarray(fr, dtype=np.uint8)
                    if self._async is not None:
                        # The worker derives action and flow from consecutive dispatched frames.
                        hp, mana = ext.read_orbs(fr_rgb)
                        act, flow = 0, None
                    else:
                        hp, mana, act, flow, _ = ext.update(fr_rgb)
                    fa, rx = _infer_flags_for_mode(mode, mode == "fast")
                    infer_kw: dict[str, Any] = {
                        "hp_pct": hp,
                        "mana_pct": mana,
                        "obs_action": act,
                        "obs_flow": flow,
                        "want_imagined_rgb": want_imag and mode == "mpc",
                        "fast_actor_only": fa,
                        "horizon": horizon,
                        "sample_steps": steps,
                    }
                    if rx:
                        infer_kw["reflex_only"] = True
                    active = False
                    if self._async is not None and self._macro is not None:
                        context = (
                            job_gen,
                            mode,
                            horizon,
                            self._controller.inference_active,
                            getattr(src, "target_hwnd", None),
                        )
                        if context != model_context:
                            if model_context is not None or do_reset:
                                self._async.request_reset()
                            model_context = context
                        active = self._macro.enabled and self._macro.current_step.id in (
                            "a1_riverbank",
                            "a1_town",
                        )
                        infer_kw["frame_rgb"] = fr_rgb
                        tel, imag = _fresh_model(self._async, fr, infer_kw, captured_at, active)
                    else:
                        tel, imag = self._client.infer(fr, **infer_kw)
                    dt = max(1e-4, t_loop - prev_loop) if prev_loop else 0.0
                    prev_loop = t_loop
                    ema_dt = dt if ema_dt <= 0.0 else (0.80 * ema_dt + 0.20 * dt)
                    progress_to_save: tuple[int, str, list[str]] | None = None
                    with self._observation(fr_rgb, tel, captured_at, active, job_gen) as observation:
                        if observation is not None:
                            tel, pending_scan, oldest, taps = observation
                            if tel and tel.get("screen_only"):
                                imag = None
                            if self._macro is not None:
                                tel, progress_to_save = self._macro.commit_scan_and_decide(
                                    pending_scan,
                                    tel,
                                    obs_flow_speed=flow,
                                    tap_status=taps,
                                )
                            self._frame = fr
                            self._tel = tel
                            self._imag = imag
                            self._src_frame = fr
                            self._err = None
                            self._hz = 1.0 / ema_dt if ema_dt else 0.0
                            self._status_note = note
                            self._controller.apply(dict(tel, captured_at=oldest) if tel is not None else None)
                    if progress_to_save is not None and self._macro is not None:
                        self._macro.persist_progress(*progress_to_save)
                except Exception as exc:  # noqa: BLE001 - Release keys even if a model or controller plugin fails.
                    self._suspend_input()
                    with self._lock:
                        stale = (job_gen != self._reset_gen) or self._reset_req or self._stop
                        if not stale:
                            self._frame = fr
                            self._tel = self._imag = self._src_frame = None
                            self._hz = 0.0
                            self._err = str(exc)
                            self._status_note = note
                    time.sleep(0.02)

                if self._min_dt > 0.0:
                    # Keep a fixed cadence through short scans. Drop missed periods after a long stall.
                    if next_tick <= 0.0 or t_loop - next_tick >= self._min_dt:
                        next_tick = t_loop
                    next_tick += self._min_dt
                    rem = next_tick - time.perf_counter()
                    if rem > 0.0005:
                        time.sleep(rem)
        finally:
            self._controller.release_all()
            if src is not None:
                with contextlib.suppress(Exception):
                    src.close()
            if self._async is not None:
                self._async.stop(join_timeout=1.0)
            elif hasattr(self._client, "shutdown_rpc"):
                self._client.shutdown_rpc()
