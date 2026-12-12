#!/usr/bin/env python3
"""Two-layer PoE2 Campaign Macro-Brain sitting above the 60+ Hz `FoloOmniModel` Reflex Engine.

Architecture:
- System-1 Micro (60–220+ Hz): `FoloOmniModel` (`OmniReflexRunner` + `CursorController`) owns
  combat and evasion. The Riverbank starter Monk also uses visual target tracking, melee range
  and wall-aware movement so it can approach enemies even when the model misses them.
- System-2 Campaign Macro (~4 Hz pixel scan): reads PoE2's top-right corner minimap frontier,
  orange doorway / blue waypoint / yellow quest `!` markers, death screen, open menus/dialogs,
  and high-value loot plates (ZERO game memory reading, ZERO DLL injection, ZERO hooking) to
  navigate Acts 1–6 zones, pick up loot, escape walls/corners, pause cleanly in menus/dialogs,
  and track permanent campaign rewards (`poe2_campaign.json`).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from live_poe2_navigation import PreparedScan, RouteNavigator, ScanTiming, make_nav_control, measure_travel
from live_poe2_labels import PlateApproach
from live_poe2_path import MapRoute, plan_route
from live_poe2_trail import MapTrail
from live_poe2_quest import QuestObserver, QuestScan, QuestState, StarterStop, scan_quest_frame, scan_stop_cue
from live_poe2_control import TapStatus
from live_poe2_survival import FlaskPlan, Survival, has_active_threat, pack_roll_requested
from live_poe2_steps import (
    DEFAULT_STATE_PATH,
    CampaignStep,
    _finite,
    _norm_vec,
    find_step_by_act,
    find_step_by_id,
    load_campaign_progress,
    load_campaign_steps,
    match_step_by_zone_text,
    save_campaign_progress,
    starter_destination,
)
from live_poe2_encounter import Encounter, observe, melee_command, urgent_evasion, arena_reposition
from live_poe2_thunder import Thunder
from live_poe2_vision_ui import (
    UiFrameScan,
    UiWorldTarget,
    _ensure_rgb,
    read_zone_header_ocr,
    scan_poe2_safety_fast,
    scan_poe2_ui_frame,
)

class CampaignMacroBrain:
    """Hierarchical System-2 campaign navigator layered cleanly over 60+ Hz `FoloOmniModel` combat."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        act: int | None = None,
        step_id: str | None = None,
        campaign_path: Path | None = None,
        state_path: Path | None = None,
        enable_ocr: bool = False,
        scan_hz: float = 4.0,
        starter_monk: bool = False,
        guide: MapTrail | None = None,
        clock: Any = time.perf_counter,
    ) -> None:
        self._steps = load_campaign_steps(campaign_path)
        self._by_id = {s.id: i for i, s in enumerate(self._steps)}
        self._state_path = state_path
        self._enable_ocr = bool(enable_ocr)
        self._scan_dt = (1.0 / max(0.5, float(scan_hz))) if scan_hz > 0.0 else 0.0
        self._clock = clock
        self._lock = threading.RLock()
        self._enabled = bool(enabled)

        saved = load_campaign_progress(state_path)
        raw_completed = saved.get("completed")
        self._completed: list[str] = (
            [x for x in raw_completed if isinstance(x, str) and x in self._by_id]
            if isinstance(raw_completed, list)
            else []
        )
        saved_step = saved.get("step_id")
        if step_id is not None:
            init_step = find_step_by_id(self._steps, step_id)
        elif act is not None:
            init_step = find_step_by_act(self._steps, act)
        elif isinstance(saved_step, str) and saved_step in self._by_id:
            init_step = self._steps[self._by_id[saved_step]]
        else:
            init_step = self._steps[0]
        self._idx = self._by_id[init_step.id]
        self._furthest_idx = self._idx

        # Serialized disk persistence state (never acquired inside `FastControlLoop._lock`).
        self._save_lock = threading.Lock()
        self._save_seq: int = 0
        self._last_persisted_seq: int = 0

        # Runtime state (protected by `self._lock`).
        self._scan_gen: int = 0
        self._last_scan_t: float = -1e9
        self._timing = ScanTiming()
        self._last_scan: UiFrameScan = UiFrameScan()
        self._last_combat_t: float = -1e9
        self._last_click_by_kind: dict[str, float] = {}
        self._click_until: float = -1e9
        self._click_kind: str = ""
        self._navigation_active = True
        self._travel_sample: PreparedScan | None = None
        self._map_memory: MapRoute | None = None
        self._quest_observer = QuestObserver()
        self._plates = PlateApproach()
        self._quest: QuestState | None = None
        self._starter_monk = starter_monk
        self._arrival = StarterStop()
        self._guide = guide
        self._encounter: Encounter | None = None
        self._thunder = Thunder()
        self._survival = Survival()
        self._flask = FlaskPlan()
        self._nav = RouteNavigator(init_step.explore_bias, init_step.id == "a1_riverbank")
        self._was_moving: bool = False
        self._was_approaching_click: bool = False
        self._respawn_primed: bool = False
        self._active_loot_key: tuple[int, int] | None = None
        self._active_loot_t0: float = 0.0
        self._loot_blacklist: dict[tuple[int, int], float] = {}
        self._ocr_cand_id: str | None = None
        self._ocr_cand_hits: int = 0
        self._ocr_inflight: bool = False
        self._ocr_pending: tuple[int, str | None] | None = None
        self._macro_state: str = "TOWN" if init_step.is_town else "EXPLORE"
        self._status_detail: str = init_step.objective

    @property
    def starter_monk(self) -> bool:
        """Use the independent screen tracker for the starter Monk profile."""
        return self._starter_monk

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def current_step(self) -> CampaignStep:
        with self._lock:
            return self._steps[self._idx]

    @property
    def macro_state(self) -> str:
        with self._lock:
            return self._macro_state if self._enabled else "OFF"

    def _invalidate_scans_locked(self) -> None:
        """A zone change requires consecutive readings from one uninterrupted capture."""
        self._scan_gen += 1
        self._ocr_cand_id = None
        self._ocr_cand_hits = 0
        self._ocr_pending = None

    def _clear_transient_state_locked(self, *, clear_scan: bool = True) -> None:
        self._invalidate_scans_locked()
        if clear_scan:
            self._last_scan_t = -1e9
            self._last_scan = UiFrameScan()
            self._timing = ScanTiming()
        self._last_click_by_kind.clear()
        self._thunder.cancel()
        self._survival = Survival()
        self._map_memory = None
        self._quest_observer.reset()
        self._plates = PlateApproach()
        self._quest = None
        self._encounter = None
        self._flask.reset(float(self._clock()))
        self._click_until = -1e9
        self._click_kind = ""
        self._reset_navigation()
        self._was_approaching_click = False
        self._respawn_primed = False
        self._active_loot_key = None
        self._loot_blacklist.clear()

    def decision_guard(self) -> threading.RLock:
        """Keep the live age check and the following decision in one campaign transaction."""
        return self._lock

    def _town_stop(self) -> tuple[str, str] | None:
        return self._arrival.pause(self._steps[self._idx].id) if self._starter_monk else None

    def _reset_navigation(self) -> None:
        step = self._steps[self._idx]
        self._nav = RouteNavigator(step.explore_bias, step.id == "a1_riverbank")
        self._travel_sample = None
        self._was_moving = False

    def set_navigation_active(self, active: bool, *, disarmed: bool = False, interrupted: bool = False) -> None:
        """Discard partial readings on every capture interruption, even during passive observation."""
        with self._lock:
            if interrupted or self._navigation_active != active or (disarmed and self._nav.blocked):
                self._quest_observer.interrupt()
                self._navigation_active = active
                self._timing = ScanTiming()
                self._thunder.cancel()
                self._encounter = None
                self._survival = Survival()
                self._flask.reset(float(self._clock()))
                self._plates.reset()
                self._invalidate_scans_locked()
                self._last_scan_t = -1e9
                if not self._nav.blocked or disarmed:
                    self._reset_navigation()

    def _next_save_snapshot_locked(self, step_id: str) -> tuple[int, str, list[str]]:
        self._save_seq += 1
        return self._save_seq, step_id, list(self._completed)

    def persist_progress(self, seq: int, step_id: str, completed: list[str]) -> None:
        """Persist a progress snapshot outside engine locks with strict monotonic sequence ordering."""
        with self._save_lock:
            if seq < self._last_persisted_seq:
                return
            save_campaign_progress(self._state_path, step_id, completed)
            self._last_persisted_seq = seq

    def snapshot_progress(self) -> tuple[int, str, list[str]]:
        with self._lock:
            return self._save_seq, self._steps[self._idx].id, list(self._completed)

    def set_enabled(self, on: bool) -> bool:
        with self._lock:
            want = bool(on)
            if not want or want != self._enabled:
                self._clear_transient_state_locked()
            self._enabled = want
            return self._enabled

    def toggle_enabled(self) -> bool:
        with self._lock:
            return self.set_enabled(not self._enabled)

    def advance_step(self, *, persist: bool = True) -> CampaignStep:
        """Mark the current campaign milestone complete and move to the next objective."""
        with self._lock:
            cur = self._steps[self._idx]
            if cur.id not in self._completed:
                self._completed.append(cur.id)
            if cur.next_step_id and cur.next_step_id in self._by_id:
                self._idx = self._by_id[cur.next_step_id]
            elif self._idx + 1 < len(self._steps):
                self._idx += 1
            self._furthest_idx = self._idx
            nxt = self._steps[self._idx]
            self._arrival = StarterStop()
            self._clear_transient_state_locked()
            snap = self._next_save_snapshot_locked(nxt.id)
        if persist:
            self.persist_progress(*snap)
        return nxt

    def prev_step(self, *, persist: bool = True) -> CampaignStep:
        """Step back, including a confirmed town visit without OCR progress."""
        with self._lock:
            replay = bool(self._town_stop())
            self._idx = max(0, self._idx - 1)
            self._furthest_idx = self._idx
            cur = self._steps[self._idx]
            self._arrival = StarterStop(returning=replay and cur.id == "a1_riverbank")
            self._clear_transient_state_locked()
            snap = self._next_save_snapshot_locked(cur.id)
        if persist:
            self.persist_progress(*snap)
        return cur

    def reset_runtime(self) -> None:
        """Clear transient navigation timers (e.g. on `[Space]` reset, `[P]` pause, or video rewind)."""
        with self._lock:
            self._last_combat_t = -1e9
            self._clear_transient_state_locked()

    def format_objective_note(self) -> str:
        """Concise one-line HUD summary of the active campaign milestone & permanent reward."""
        with self._lock:
            if self._nav.blocked or (self._starter_monk and self._steps[self._idx].id == "a1_riverbank"):
                return self._status_detail
            st = self._steps[self._idx]
            rew = f" · Reward: {st.permanent_reward}" if st.permanent_reward else ""
            return f"Act {st.act} · {st.zone_name}: {st.objective}{rew}"

    def _pulse_click(self, now: float, kind: str, cooldown_s: float, hold_s: float = 0.055) -> bool:
        """Hold LMB cleanly for `hold_s` (~55 ms) per click so 60+ Hz ticks never drop a UI/loot click."""
        if self._click_kind == kind and now < self._click_until:
            return True
        last_t = self._last_click_by_kind.get(kind, -1e9)
        if (now - last_t) >= cooldown_s:
            self._last_click_by_kind[kind] = now
            self._click_until = now + hold_s
            self._click_kind = kind
            return True
        return False

    def _maybe_start_async_ocr(self, frame_pil_or_rgb: Image.Image | np.ndarray, scan_gen: int) -> None:
        """Dispatch non-blocking background zone-header OCR (at most 1 in-flight thread) so 60 Hz safety never stalls."""
        with self._lock:
            if self._ocr_inflight or not self._enabled or scan_gen != self._scan_gen:
                return
            self._ocr_inflight = True
        try:
            rgb_copy = np.asarray(
                frame_pil_or_rgb.convert("RGB") if isinstance(frame_pil_or_rgb, Image.Image) else frame_pil_or_rgb,
                dtype=np.uint8,
            ).copy()
        except Exception:
            with self._lock:
                self._ocr_inflight = False
            return

        def _worker() -> None:
            txt: str | None = None
            try:
                txt = read_zone_header_ocr(rgb_copy)
            finally:
                with self._lock:
                    if self._enabled and self._scan_gen == scan_gen:
                        self._ocr_pending = (scan_gen, txt)
                    self._ocr_inflight = False

        threading.Thread(target=_worker, name="folo-campaign-ocr", daemon=True).start()

    def prepare_scan(
        self,
        frame_pil_or_rgb: Image.Image | np.ndarray | None,
        det_boxes: list[dict[str, Any]] | None = None,
        *,
        async_ocr: bool = False,
        frame_time: float | None = None,
        enemy_proposals: list[dict[str, Any]] | None = None,
    ) -> PreparedScan | None:
        """Run per-tick safety checks and a slower full pixel scan outside the lock.

        When `async_ocr=True` (used by the live 60+ Hz loop), OCR executes in a single non-blocking
        background slot so menu/dialog/death release is never delayed by Tesseract latency.
        """
        if frame_pil_or_rgb is None:
            return None
        with self._lock:
            if not self._enabled:
                return None
            now = float(self._clock())
            step = self._steps[self._idx]
            river = step.id == "a1_riverbank"
            melee = self._starter_monk and river
            after_boss = bool(self._quest and self._quest.stage == "boss_bar_lost")
            interval = 0.064 if self._encounter and self._encounter.boss_active else 0.11
            due = now - self._last_scan_t >= (min(self._scan_dt, interval) if melee else self._scan_dt)
            if frame_time is not None and self._timing.scan is not None and now - self._last_scan_t >= 0.04:
                due |= frame_time - self._timing.scan >= 0.11
            avoid_dir = self._nav.avoid(now)
            heading = self._nav.heading
            if melee and self._quest and self._quest.entrance_dir and now - self._last_scan_t < 0.35:
                # A label suggests which corridor to prefer. The wall solver
                # still decides which directions are actually walkable.
                heading = self._quest.entrance_dir
            previous = self._travel_sample if self._was_moving or (melee and self._macro_state == "COMBAT") else None
            memory = self._map_memory
            encounter = self._encounter
            explore_bias = step.explore_bias
            enable_ocr = self._enable_ocr
            scan_gen = self._scan_gen

        # Convert once so the UI, map and encounter detectors share a single RGB buffer.
        raw_rgb = _ensure_rgb(frame_pil_or_rgb)
        frame_arg: Image.Image | np.ndarray = raw_rgb if raw_rgb is not None else frame_pil_or_rgb

        if not due:
            # Fast per-tick safety check: catches menus/dialogs/deaths on tick 0 and skips OCR immediately.
            dead, res_pos, menu_open, dialog_open = scan_poe2_safety_fast(frame_arg)
            cue = scan_stop_cue(frame_arg) if melee else None
            if dead and cue in ("pause_menu", "checkpoint_map", "loading"):
                dead = False
            if cue:
                dialog_open = cue == "npc_dialog"
                menu_open = not dialog_open
            if dead or menu_open or dialog_open:
                targets = [UiWorldTarget("resurrect", res_pos[0], res_pos[1], 1.0, "Resurrect at Checkpoint")] if dead else []
                fast_scan = UiFrameScan(
                    death_screen=dead,
                    resurrect_pos=res_pos,
                    menu_open=menu_open,
                    dialog_open=dialog_open,
                    targets=targets,
                )
                stop = QuestScan(valid=True, stop_cue=cue) if cue else None
                return PreparedScan(scan_gen, fast_scan, now, quest=stop)
            return None

        # On due ticks, `scan_poe2_ui_frame` already checks death/menu/dialog first at higher resolution (320x180).
        scan_kw: dict[str, Any] = {"skip_minimap": True} if melee else {}
        full_scan = scan_poe2_ui_frame(
            frame_arg,
            det_boxes=det_boxes if isinstance(det_boxes, list) else None,
            explore_bias=explore_bias,
            avoid_dir=avoid_dir,
            enable_ocr=(enable_ocr and not async_ocr),
            **scan_kw,
        )
        quest = scan_quest_frame(frame_arg, after_boss=after_boss) if melee else None
        if full_scan.death_screen and quest and quest.stop_cue in ("pause_menu", "checkpoint_map", "loading"):
            full_scan = replace(full_scan, death_screen=False)
        if quest and quest.stop_cue:
            dialog = quest.stop_cue == "npc_dialog"
            full_scan = replace(full_scan, menu_open=not dialog, dialog_open=dialog)
        if full_scan.death_screen or full_scan.menu_open or full_scan.dialog_open:
            return PreparedScan(scan_gen, full_scan, now, quest=quest)
        route = None
        if river:
            prior = previous.route if previous and 0 < now - previous.time < 0.55 else None
            route = plan_route(np.asarray(frame_arg), prior, heading, avoid_dir, remembered=memory, guide=self._guide)
        # Weak boxes can inform the optional encounter critic. They still need
        # separate motion evidence before the Monk can use one as a target.
        if melee and isinstance(enemy_proposals, list):
            weak = [b for b in enemy_proposals if isinstance(b, dict) and b.get("class_id") == 1
                    and isinstance(b.get("score"), (int, float)) and 0.14 <= b["score"] <= 0.25]
            if weak:
                det_boxes = (det_boxes or []) + weak
        seen = (observe(frame_arg, det_boxes, now, encounter, boss_active=bool(quest and quest.boss_present))
                if melee else None)
        if seen is not None:
            # The pin is fixed. Track the map moving beneath it, even when rain dominates the scene.
            gray, shift = seen.gray, route.shift if route else None
        else:
            gray, shift = measure_travel(frame_arg, previous, now)
            if route and route.shift is not None:
                shift = route.shift
        ocr_frame = frame_arg if enable_ocr and async_ocr else None
        return PreparedScan(scan_gen, full_scan, now, gray, shift, route, seen, quest, ocr_frame)

    def scan_if_due(
        self,
        frame_pil_or_rgb: Image.Image | np.ndarray | None,
        det_boxes: list[dict[str, Any]] | None = None,
    ) -> None:
        """Convenience wrapper combining `prepare_scan` and lock-safe commit (persists outside lock)."""
        pending = self.prepare_scan(frame_pil_or_rgb, det_boxes=det_boxes)
        if pending is None:
            return
        with self._lock:
            to_save = self._commit_scan_locked(pending)
        if to_save is not None:
            self.persist_progress(*to_save)

    def _apply_ocr_text_locked(self, ocr_text: str | None) -> tuple[int, str, list[str]] | None:
        cur_step = self._steps[self._idx]
        matched = match_step_by_zone_text(self._steps, ocr_text)
        if self._starter_monk:
            matched = starter_destination(cur_step, matched, bool(self._quest and self._quest.stop_cue == "town"))
        if matched is not None and matched.id != cur_step.id:
            if matched.id == self._ocr_cand_id:
                self._ocr_cand_hits += 1
            else:
                self._ocr_cand_id = matched.id
                self._ocr_cand_hits = 1
            if self._ocr_cand_hits >= 2:
                m_idx = self._by_id[matched.id]
                if m_idx > self._idx or matched.is_town:
                    advancing_high_water = m_idx > self._furthest_idx
                    if m_idx > self._idx and cur_step.id not in self._completed:
                        self._completed.append(cur_step.id)
                    self._idx = m_idx
                    if advancing_high_water:
                        self._furthest_idx = m_idx
                    self._clear_transient_state_locked(clear_scan=False)
                    if advancing_high_water:
                        return self._next_save_snapshot_locked(matched.id)
        else:
            self._ocr_cand_id = None
            self._ocr_cand_hits = 0
        return None

    def _commit_scan_locked(self, pending: PreparedScan | None) -> tuple[int, str, list[str]] | None:
        if not self._enabled:
            return None
        to_save: tuple[int, str, list[str]] | None = None
        if pending is not None:
            scan = pending.scan
            if pending.generation != self._scan_gen:
                return None
            if pending.ocr_frame is not None:
                # Prepared scans can still be rejected for age, pause or reset.
                # Only accepted pixels may count towards zone progress.
                self._maybe_start_async_ocr(pending.ocr_frame, pending.generation)
                pending = replace(pending, ocr_frame=None)
            self._last_scan = scan
            self._encounter = pending.encounter
            town_reading = False
            if scan.death_screen:
                self._map_memory = None
                self._quest_observer.reset()
                self._quest = None
            elif (scan.menu_open or scan.dialog_open) and not (pending.quest and pending.quest.stop_cue):
                # A panel can leave the skill bar visible even when the area is obscured.
                self._quest_observer.interrupt()
                self._quest = None
            elif pending.quest is not None:
                self._quest = self._arrival.observe(self._quest_observer, pending.quest, pending.time)
                if self._quest.stop_cue in ("loading", "confirm_area", "town"):
                    # Invalidate last area geometry and any click before processing the new HUD.
                    # The town stop is virtual. Keep reading an unobstructed, confirmed
                    # header while the dispatch guard below keeps all inputs paused.
                    town_reading = (self._quest.stop_cue == "town" and pending.quest.zone == "town"
                                    and pending.gray is not None and not scan.menu_open and not scan.dialog_open)
                    if not town_reading:
                        self._last_scan = replace(scan, menu_open=True)
                    self._map_memory = self._encounter = None
                    self._reset_navigation()
                    pending = replace(pending, gray=None)
            if pending.gray is None:
                self._thunder.cancel()
                self._travel_sample = None
                self._survival = Survival()
                if not town_reading:
                    # Invalidate background work from before the menu, transition or death.
                    self._invalidate_scans_locked()
                    self._last_scan_t = -1e9
                    return None
            else:
                self._map_memory = pending.route
                self._travel_sample = pending
            self._last_scan_t = pending.time
            if scan.zone_ocr:
                to_save = self._apply_ocr_text_locked(scan.zone_ocr)
            elif not self._ocr_inflight and self._ocr_pending is None:
                self._ocr_cand_id = None
                self._ocr_cand_hits = 0

        # Consume any non-blocking background OCR result whose generation is still current.
        if self._ocr_pending is not None:
            o_gen, o_txt = self._ocr_pending
            self._ocr_pending = None
            if o_gen == self._scan_gen and not (
                self._last_scan.death_screen or self._last_scan.menu_open or self._last_scan.dialog_open
            ):
                res = self._apply_ocr_text_locked(o_txt)
                if res is not None:
                    to_save = res
        return to_save

    def commit_scan_and_decide(
        self,
        pending: PreparedScan | None,
        tel: dict[str, Any] | None,
        *,
        obs_flow_speed: float | None = None,
        tap_status: TapStatus | None = None,
    ) -> tuple[dict[str, Any] | None, tuple[int, str, list[str]] | None]:
        """Atomically commit a prepared scan and run the state machine; returns `(tel_out, progress_to_save)`."""
        if not isinstance(tel, dict):
            return tel, None
        with self._lock:
            if not self._enabled and not self._town_stop():
                return tel, None
            if pending is not None and pending.generation == self._scan_gen:
                self._timing.commit(pending, tel.get("captured_at"))
            to_save = self._commit_scan_locked(pending)
            out = self._decide_locked(tel, obs_flow_speed=obs_flow_speed, tap_status=tap_status)
            return out, to_save

    def decide(
        self,
        tel: dict[str, Any] | None,
        *,
        obs_flow_speed: float | None = None,
    ) -> dict[str, Any] | None:
        """Fast (< 0.05 ms) state-machine decision using the latest cached `UiFrameScan`."""
        if not isinstance(tel, dict):
            return tel
        with self._lock:
            if not self._enabled and not self._town_stop():
                return tel
            return self._decide_locked(tel, obs_flow_speed=obs_flow_speed)

    def _decide_locked(
        self,
        tel: dict[str, Any],
        *,
        obs_flow_speed: float | None = None,
        tap_status: TapStatus | None = None,
    ) -> dict[str, Any]:
        now = float(self._clock())
        self._encounter = self._timing.fresh_target(self._encounter, now)
        step = self._steps[self._idx]
        flow_spd = _finite(
            obs_flow_speed if obs_flow_speed is not None else tel.get("observed_flow_speed"),
            0.0,
        )

        if self._loot_blacklist:
            self._loot_blacklist = {k: exp for k, exp in self._loot_blacklist.items() if exp > now}

        scan = self._last_scan
        base_ctrl = tel.get("control") if isinstance(tel.get("control"), dict) else {}
        hero_xy = (_finite(base_ctrl.get("hero_x"), 0.50), _finite(base_ctrl.get("hero_y"), 0.46))

        def _attach(ctrl_out: dict[str, Any] | None, state_name: str, detail: str, *, force_valid: bool = False, moving: bool = False) -> dict[str, Any]:
            if not moving and self._was_moving and state_name != "BLOCKED":
                sample, heading = self._travel_sample, self._nav.heading
                self._reset_navigation()
                if state_name in ("COMBAT", "INTERACT"):
                    self._travel_sample = sample
                    self._nav.heading = heading
            if state_name not in ("INTERACT", "EXPLORE"):
                self._plates.reset()
            if state_name != "COMBAT" or not ctrl_out:
                self._thunder.cancel()
            self._macro_state = state_name
            self._status_detail = detail
            self._was_moving = moving
            out = dict(tel)
            if ctrl_out is not None:
                self._timing.bind(ctrl_out)
                if ctrl_out.get("pause_inputs"):
                    # A screen-confirmed pause is valid even while the model warms up.
                    # Toggling into WAIT here would restart it and break area confirmation.
                    force_valid = True
                    self._flask.reset(now)
                out["control"] = ctrl_out
            if force_valid:
                out["recommendation_valid"] = True
            if self._starter_monk and step.id == "a1_riverbank" and ctrl_out and not ctrl_out.get("pause_inputs"):
                hp = _finite(tel.get("hp_pct"), 1.0)
                if self._navigation_active and self._flask.request(hp, self._encounter, now, tap_status):
                    ctrl_out["buttons"]["life_flask"] = True
                out["callout_banner"] = detail
                if self._encounter is not None and now - self._encounter.time < 0.25:
                    out["cur_boxes"] = self._encounter.overlay(tel.get("cur_boxes"))
            out["macro"] = {
                "state": state_name,
                "act": step.act,
                "step_id": step.id,
                "zone_name": step.zone_name,
                "objective": step.objective,
                "permanent_reward": step.permanent_reward,
                "detail": detail,
            }
            if self._quest is not None:
                quest = self._quest
                out["macro"].update(quest.telemetry())
                out["macro"].update(
                    thunder_ready=bool(self._encounter and self._encounter.thunder_frames >= 2),
                    flask_fill=self._encounter.flask if self._encounter else None,
                )
                if quest.boss_hp is not None and state_name in ("COMBAT", "EXPLORE"):
                    out["callout_banner"] = f"Miller {quest.boss_hp:.0%} · {detail}"
            return out

        def _blocked() -> dict[str, Any]:
            ctrl = make_nav_control(
                dx=0.0, dy=0.0, cursor_mode="center_guard", pause_inputs=True, hero_xy=hero_xy,
            )
            return _attach(ctrl, "BLOCKED", "No progress · reposition and reset with Space in HUD", force_valid=True)

        if reason := self._town_stop():
            ctrl = make_nav_control(dx=0.0, dy=0.0, cursor_mode="center_guard", pause_inputs=True, hero_xy=hero_xy)
            return _attach(ctrl, *reason)
        if self._nav.blocked:
            return _blocked()

        # Release held combat keys before attempting to respawn.
        if scan.death_screen:
            self._was_approaching_click = False
            if not self._respawn_primed:
                self._respawn_primed = True
                self._click_until = -1e9
                self._click_kind = ""
                ctrl = make_nav_control(
                    dx=0.0, dy=0.0, cursor_mode="nav_respawn", aim_xy=scan.resurrect_pos, click_lmb=False, pause_inputs=True, hero_xy=hero_xy,
                )
                return _attach(ctrl, "RESPAWN", "Death detected · releasing combat inputs before respawn", force_valid=True, moving=False)
            pulse = self._pulse_click(now, "respawn", cooldown_s=1.50)
            ctrl = make_nav_control(
                dx=0.0, dy=0.0, cursor_mode="nav_respawn", aim_xy=scan.resurrect_pos, click_lmb=pulse, hero_xy=hero_xy,
            )
            return _attach(ctrl, "RESPAWN", "Death detected · clicking Resurrect at Checkpoint", force_valid=True, moving=False)
        self._respawn_primed = False

        # 2. Safety guard: Pause ALL inputs (and leave OS mouse free) when menu or NPC dialog is open.
        if scan.menu_open or scan.dialog_open:
            self._click_until = -1e9
            self._click_kind = ""
            self._was_approaching_click = False
            st_nm = "MENU" if scan.menu_open else "DIALOG"
            ctrl = make_nav_control(
                dx=0.0, dy=0.0, cursor_mode="center_guard", aim_xy=hero_xy, click_lmb=False, pause_inputs=True, hero_xy=hero_xy,
            )
            if self._quest:
                cue = self._quest.stop_cue
                if cue in ("loading", "confirm_area"):
                    note = "Loading area" if cue == "loading" else "Confirming area"
                    return _attach(ctrl, "TRANSITION", note + " · inputs paused", moving=False)
            return _attach(ctrl, st_nm, f"{st_nm.title()} open · automated inputs paused", moving=False)

        def _recover() -> dict[str, Any] | None:
            if not self._navigation_active or not self._was_moving:
                return None
            recovery = self._nav.recovery(now, flow_spd, self._travel_sample)
            if recovery is not None:
                self._was_approaching_click = False
                if recovery.blocked:
                    return _blocked()
                ux, uy = recovery.direction
                ctrl = make_nav_control(
                    dx=ux, dy=uy, cursor_mode="nav_unstuck", dodge=recovery.dodge, hero_xy=hero_xy,
                )
                return _attach(ctrl, "UNSTUCK", f"Obstacle recovery stage {recovery.stage}", force_valid=True, moving=True)
            return None

        melee = self._starter_monk and step.id == "a1_riverbank"
        route = self._travel_sample.route if self._travel_sample else None
        if melee and (route is None or now - self._last_scan_t > 0.45):
            ctrl = make_nav_control(dx=0, dy=0, cursor_mode="center_guard", pause_inputs=True)
            return _attach(ctrl, "MAP WAIT", "No recent map · check corner map", force_valid=True)
        if melee and self._encounter is not None and route and self._navigation_active:
            emergency = self._survival.update(
                now, _finite(tel.get("hp_pct"), 1.0), self._encounter, route, self._nav.heading,
                roll_vote=pack_roll_requested(tel), tap_status=tap_status,
            )
            if emergency is not None:
                if emergency.direction is None:
                    ctrl = make_nav_control(dx=0, dy=0, cursor_mode="center_guard", pause_inputs=True)
                    return _attach(ctrl, "LOW LIFE", "Empty flask · recover before advancing", force_valid=True)
                dx, dy = emergency.direction
                ctrl = make_nav_control(dx=dx, dy=dy, cursor_mode="nav_unstuck", dodge=emergency.roll, hero_xy=hero_xy)
                detail = "Dodge · cross the quill volley" if emergency.volley else "Low life · move into open space"
                if emergency.crowd:
                    detail = "Dodge · FOLO spotted a closing pack"
                if emergency.checkpoint:
                    detail = "Empty flask · approach checkpoint"
                if emergency.boss:
                    detail = "Dodge · tutorial" if self._encounter.dodge_prompt else "Dodge · sidestep the Miller's windup"
                return _attach(ctrl, "EVADE", detail, force_valid=True, moving=bool(dx or dy))
        if melee and not urgent_evasion(tel, self._encounter):
            striking = self._macro_state == "COMBAT" and not self._was_moving
            command = melee_command(self._encounter, now, hero_xy, route, striking)
            cast = self._thunder.advance(
                self._encounter, now, hero_xy, _finite(tel.get("mana_pct"), 0.0),
                boss=bool(self._quest and self._quest.boss_hp is not None and self._quest.boss_hp > 0),
                striking=bool(command and command[3]),
                approaching=bool(command and (command[1] or command[2])),
                safe_window=0.45 <= _finite(tel.get("hp_pct"), 0) <= 1 and self._survival.can_wind_up(now),
            )
            if cast is not None:
                aim, pressed = cast
                self._was_approaching_click = True
                self._click_kind = ""
                self._click_until = -1e9
                ctrl = make_nav_control(dx=0, dy=0, cursor_mode="melee_target", aim_xy=aim, hero_xy=hero_xy)
                ctrl["buttons"]["secondary_skill"] = pressed
                if not pressed:
                    ctrl["cursor_mode"] = "skill_windup"
                detail = "Falling Thunder" if pressed else "Falling Thunder · windup"
                return _attach(ctrl, "COMBAT", detail, force_valid=True)
            if command is not None:
                self._active_loot_key = None
                self._click_until = -1e9
                self._click_kind = ""
                self._was_approaching_click = True
                target, dx, dy, attack = command
                walking = not attack and (dx != 0 or dy != 0)  # Circling can hold position.
                if walking:
                    if recovery := _recover():
                        return recovery
                    self._nav.heading = _norm_vec(dx, dy)
                ctrl = make_nav_control(dx=dx, dy=dy, cursor_mode="melee_target", aim_xy=target.xy,
                                              click_lmb=attack, hero_xy=hero_xy)
                action = "Strike" if attack else ("Close distance" if walking else "Reacquire")
                return _attach(ctrl, "COMBAT", f"{action} · {target.source}", force_valid=True, moving=walking)
            if self._encounter and self._encounter.boss_active and route:
                self._plates.reset()
                self._click_until = -1e9
                self._click_kind = ""
                self._was_approaching_click = True
                dx, dy = arena_reposition(route)
                pending = self._encounter.target
                aim = pending.xy if pending and now - self._encounter.seen <= 0.22 else hero_xy
                ctrl = make_nav_control(dx=dx, dy=dy, cursor_mode="melee_target", aim_xy=aim, hero_xy=hero_xy)
                walking = bool(dx or dy)
                detail = "Leave arena corner" if walking else "Reacquire the Miller"
                return _attach(ctrl, "COMBAT", detail, force_valid=True, moving=walking)
        elif not step.is_town:
            threat_now = melee or has_active_threat(tel)
            if threat_now:
                self._last_combat_t = now
            if threat_now or (now - self._last_combat_t) <= 0.45:
                self._active_loot_key = None
                self._click_until = -1e9
                self._click_kind = ""
                # Ensure a clean LMB-up release gap if transitioning directly from held combat LMB to loot/NPC click.
                self._was_approaching_click = True
                return _attach(None, "COMBAT", "System-1 60Hz combat active", moving=False)

        # A supervised return trip follows the recorded path without picking
        # up duplicates or interacting with objects off that path.
        guided = step.id == "a1_riverbank" and self._guide is not None
        if guided:
            if route is None or route.fix is None or route.heading is None:
                arrived = route and route.fix and self._guide.arrived(route.fix)
                ctrl = make_nav_control(dx=0, dy=0, cursor_mode="center_guard", pause_inputs=True)
                detail = "Reached end of trail" if arrived else "Matching trail to corner map"
                return _attach(ctrl, "MAP WAIT", detail, force_valid=True)
        # Stop for a verified world label only after combat and survival have yielded.
        if melee and not guided and self._navigation_active and route and self._quest and self._encounter:
            q = self._quest
            plate = q.plate
            if plate and plate.kind == "encampment" and q.stage != "boss_bar_lost":
                plate = None
            if q.boss_hp is None and not q.scan.enemy_present and not self._encounter.visible:
                action = self._plates.step(plate, now, self._last_scan_t, hero_xy, route, self._encounter.aspect)
                if action:
                    dx, dy = action.direction
                    walking = bool(dx or dy)
                    if walking:
                        if recovery := _recover():
                            return recovery
                        self._nav.heading = _norm_vec(dx, dy)
                    ctrl = make_nav_control(dx=dx, dy=dy, cursor_mode="nav_plate", aim_xy=action.aim,
                                            click_lmb=action.click, hero_xy=hero_xy)
                    return _attach(ctrl, "INTERACT", action.detail, force_valid=True, moving=walking)
            else:
                self._plates.reset()

        # 4. Safe out-of-combat high-value loot pickup (non-town).
        if not step.is_town and not guided:
            loot_cands = [t for t in scan.targets if t.kind == "loot_high"]
            for lt in loot_cands:
                lkey = (int(lt.cx * 12.0), int(lt.cy * 12.0))
                if lkey in self._loot_blacklist:
                    continue
                if self._active_loot_key != lkey:
                    self._active_loot_key = lkey
                    self._active_loot_t0 = now
                elif (now - self._active_loot_t0) > 2.2:
                    self._loot_blacklist[lkey] = now + 15.0
                    self._active_loot_key = None
                    self._was_approaching_click = False
                    continue
                dist = math.hypot(lt.cx - hero_xy[0], lt.cy - hero_xy[1])
                in_range = dist <= 0.22
                if in_range:
                    # Emit one clean LMB-up gap after approaching so click-to-move fires a distinct click edge.
                    if self._was_moving or self._was_approaching_click:
                        self._was_approaching_click = False
                        click = False
                    else:
                        click = self._pulse_click(now, "loot", cooldown_s=0.28)
                    mdx, mdy = 0.0, 0.0
                else:
                    self._was_approaching_click = True
                    click = False
                    mdx, mdy = lt.cx - hero_xy[0], lt.cy - hero_xy[1]
                ctrl = make_nav_control(
                    dx=mdx,
                    dy=mdy,
                    cursor_mode="nav_loot",
                    aim_xy=(lt.cx, lt.cy),
                    click_lmb=click,
                    hero_xy=hero_xy,
                )
                return _attach(ctrl, "LOOT", f"Collecting {lt.label}", force_valid=True, moving=False)
            self._active_loot_key = None

        if recovery := _recover():
            return recovery

        # 6. Town & Transition / Quest NPC navigation.
        npc_cands = [t for t in scan.targets if t.kind == "npc"]
        if melee and self._quest and self._quest.npc_beacon_interact_xy and self._quest.stage == "gameplay_intro":
            x, y = self._quest.npc_beacon_interact_xy
            npc_cands.insert(0, UiWorldTarget("npc", x, y, 0.95, "Wounded Man"))
        mm = scan.minimap
        if npc_cands and not guided:
            npc = npc_cands[0]
            dist = math.hypot(npc.cx - hero_xy[0], npc.cy - hero_xy[1])
            in_range = dist <= 0.24
            if in_range:
                if self._was_moving or self._was_approaching_click:
                    self._was_approaching_click = False
                    click = False
                else:
                    click = self._pulse_click(now, "npc", cooldown_s=0.85)
                mdx, mdy = 0.0, 0.0
            else:
                self._was_approaching_click = True
                click = False
                self._nav.heading = _norm_vec(npc.cx - hero_xy[0], npc.cy - hero_xy[1])
                mdx, mdy = npc.cx - hero_xy[0], npc.cy - hero_xy[1]
            ctrl = make_nav_control(
                dx=mdx,
                dy=mdy,
                cursor_mode="nav_exit",
                aim_xy=(npc.cx, npc.cy),
                click_lmb=click,
                hero_xy=hero_xy,
            )
            return _attach(ctrl, "TOWN" if step.is_town else "TRANSITION", f"Approaching {npc.label}", force_valid=True, moving=not in_range)

        self._was_approaching_click = False

        if step.id == "a1_riverbank" and route:
            if route.heading is None:
                ctrl = make_nav_control(dx=0, dy=0, cursor_mode="center_guard", pause_inputs=True)
                return _attach(ctrl, "MAP WAIT", "No clear route · check corner map", force_valid=True)
            dx, dy = self._nav.explore(mm, self._last_scan_t, now, route)
            target = self._encounter.target if self._encounter else None
            if (target and target.source in ("approaching motion", "FOLO proposal")
                    and ((target.xy[0] - hero_xy[0]) * dx + (target.xy[1] - hero_xy[1]) * dy) > 0):
                # Aim to reveal the monster's outline. Motion alone never authorizes a click.
                ctrl = make_nav_control(dx=dx, dy=dy, cursor_mode="melee_target", aim_xy=target.xy, hero_xy=hero_xy)
                return _attach(ctrl, "EXPLORE", "Inspecting movement", force_valid=True, moving=True)
            aim = hero_xy[0] + 0.115 * dx, hero_xy[1] + 0.17 * dy
            ctrl = make_nav_control(dx=dx, dy=dy, cursor_mode="nav_explore", hero_xy=hero_xy, aim_xy=aim)
            return _attach(ctrl, "EXPLORE", f"Following open path · ({dx:+.1f}, {dy:+.1f})", force_valid=True, moving=True)

        if mm.has_exit_marker and not step.is_town:
            self._nav.heading = _norm_vec(mm.exit_dx, mm.exit_dy)
            ctrl = make_nav_control(dx=self._nav.heading[0], dy=self._nav.heading[1], cursor_mode="nav_exit", hero_xy=hero_xy)
            return _attach(ctrl, "TRANSITION", f"Following zone exit marker ({step.zone_name})", force_valid=True, moving=True)

        if mm.has_quest_marker:
            self._nav.heading = _norm_vec(mm.quest_dx, mm.quest_dy)
            ctrl = make_nav_control(dx=self._nav.heading[0], dy=self._nav.heading[1], cursor_mode="nav_exit", hero_xy=hero_xy)
            return _attach(ctrl, "TOWN" if step.is_town else "TRANSITION", "Following quest objective marker", force_valid=True, moving=True)

        if mm.has_waypoint_marker and step.is_town:
            self._nav.heading = _norm_vec(mm.waypoint_dx, mm.waypoint_dy)
            ctrl = make_nav_control(dx=self._nav.heading[0], dy=self._nav.heading[1], cursor_mode="nav_exit", hero_xy=hero_xy)
            return _attach(ctrl, "TOWN", f"Heading to {step.zone_name} Waypoint", force_valid=True, moving=True)

        # 7. Default out-of-combat fog-of-war frontier exploration (or idle town hub safety).
        if step.is_town:
            ctrl = make_nav_control(
                dx=0.0, dy=0.0, cursor_mode="center_guard", aim_xy=hero_xy, click_lmb=False, pause_inputs=True, hero_xy=hero_xy,
            )
            return _attach(ctrl, "TOWN", f"In {step.zone_name} · {step.objective}", force_valid=True, moving=False)

        dx, dy = self._nav.explore(mm, self._last_scan_t, now)
        ctrl = make_nav_control(dx=dx, dy=dy, cursor_mode="nav_explore", hero_xy=hero_xy)
        return _attach(ctrl, "EXPLORE", f"Exploring {step.zone_name} · heading ({dx:+.2f}, {dy:+.2f})", force_valid=True, moving=True)

    def apply(
        self,
        frame_pil_or_rgb: Image.Image | np.ndarray | None,
        tel: dict[str, Any] | None,
        *,
        obs_flow_speed: float | None = None,
    ) -> dict[str, Any] | None:
        """Scan frame if due (~4 Hz; safety check every tick) and overlay System-2 decisions onto `tel`."""
        if not isinstance(tel, dict):
            return tel
        det_boxes = tel.get("cur_boxes") if isinstance(tel.get("cur_boxes"), list) else None
        pending = self.prepare_scan(frame_pil_or_rgb, det_boxes=det_boxes, enemy_proposals=tel.get("enemy_proposals"))
        out, to_save = self.commit_scan_and_decide(pending, tel, obs_flow_speed=obs_flow_speed)
        if to_save is not None:
            self.persist_progress(*to_save)
        return out


def build_macro_from_args(args: Any, *, clock: Any = time.perf_counter, guide: MapTrail | None = None) -> CampaignMacroBrain | None:
    """Construct the two-layer `CampaignMacroBrain` when any campaign CLI option is provided."""
    if not (
        getattr(args, "campaign", False)
        or getattr(args, "act", None) is not None
        or getattr(args, "campaign_step", None) is not None
        or getattr(args, "campaign_state", None) is not None
        or getattr(args, "campaign_ocr", False)
    ):
        return None
    st_path = getattr(args, "campaign_state", None)
    if st_path is None and getattr(args, "video", None) is None:
        st_path = DEFAULT_STATE_PATH
    return CampaignMacroBrain(
        enabled=True,
        act=getattr(args, "act", None),
        step_id=getattr(args, "campaign_step", None),
        state_path=st_path,
        guide=guide if guide is not None else getattr(args, "map_guide", None),
        clock=clock,
        enable_ocr=bool(getattr(args, "campaign_ocr", False)),
        starter_monk=getattr(args, "build", None) == "ice_strike_monk" and getattr(args, "move_style", None) != "click",
    )
