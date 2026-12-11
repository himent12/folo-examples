#!/usr/bin/env python3
"""Two-layer PoE2 Campaign Macro-Brain sitting above the 60+ Hz `FoloOmniModel` Reflex Engine.

Architecture:
- System-1 Micro (60–220+ Hz): `FoloOmniModel` (`OmniReflexRunner` + `CursorController`) owns
  all real-time combat, kiting, AoE evasion, Dodge Roll, and Life Flask decisions with zero added
  macro latency whenever enemies/hazards/projectiles are present.
- System-2 Campaign Macro (~4 Hz pixel scan): reads PoE2's top-right corner minimap frontier,
  orange doorway / blue waypoint / yellow quest `!` markers, death screen, open menus/dialogs,
  and high-value loot plates (ZERO game memory reading, ZERO DLL injection, ZERO hooking) to
  navigate Acts 1–6 zones, pick up loot, escape walls/corners, pause cleanly in menus/dialogs,
  and track permanent campaign rewards (`poe2_campaign.json`).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from live_poe2_vision_ui import UiFrameScan, scan_poe2_ui_frame

_CAMPAIGN_JSON = Path(__file__).resolve().with_name("poe2_campaign.json")
DEFAULT_STATE_PATH = Path.home() / ".folo" / "poe2_campaign_state.json"

_EMPTY_BUTTONS: dict[str, bool] = {
    "move_w": False,
    "move_a": False,
    "move_s": False,
    "move_d": False,
    "primary_attack": False,
    "secondary_skill": False,
    "skill_burst": False,
    "dodge_roll": False,
    "life_flask": False,
}


def _norm_vec(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    if not math.isfinite(n) or n < 1e-6:
        return 0.0, 0.0
    return dx / n, dy / n


def _finite(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _vec_to_wasd(dx: float, dy: float, deadzone: float = 0.25) -> dict[str, bool]:
    out = dict(_EMPTY_BUTTONS)
    if dy <= -deadzone:
        out["move_w"] = True
    elif dy >= deadzone:
        out["move_s"] = True
    if dx <= -deadzone:
        out["move_a"] = True
    elif dx >= deadzone:
        out["move_d"] = True
    return out


@dataclass(frozen=True)
class CampaignStep:
    """One zone/quest milestone in the curated PoE2 Acts 1–6 campaign progression graph."""

    id: str
    act: int
    zone_name: str
    zone_aliases: tuple[str, ...]
    is_town: bool
    target_level: int
    objective: str
    permanent_reward: str
    explore_bias: tuple[float, float]
    town_id: str
    next_step_id: str | None


def load_campaign_steps(path: Path | None = None) -> list[CampaignStep]:
    """Load and validate `poe2_campaign.json` into an ordered list of `CampaignStep`s."""
    p = path if path is not None else _CAMPAIGN_JSON
    data = json.loads(p.read_text(encoding="utf-8"))
    raw_steps = data.get("steps") or []
    steps: list[CampaignStep] = []
    seen: set[str] = set()
    for item in raw_steps:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        sid = str(item["id"])
        if sid in seen:
            raise ValueError(f"duplicate campaign step id `{sid}` in {p}")
        seen.add(sid)
        act_raw = item.get("act", 1)
        if isinstance(act_raw, bool) or not isinstance(act_raw, int) or act_raw < 1:
            raise ValueError(f"invalid act `{act_raw!r}` for campaign step `{sid}` in {p}")
        lvl_raw = item.get("target_level", 1)
        if isinstance(lvl_raw, bool) or not isinstance(lvl_raw, int) or lvl_raw < 1:
            raise ValueError(f"invalid target_level `{lvl_raw!r}` for campaign step `{sid}` in {p}")
        bias_raw = item.get("explore_bias") or [0.7, -0.7]
        bx = _finite(bias_raw[0] if len(bias_raw) > 0 else 0.7, 0.7)
        by = _finite(bias_raw[1] if len(bias_raw) > 1 else -0.7, -0.7)
        steps.append(
            CampaignStep(
                id=sid,
                act=act_raw,
                zone_name=str(item.get("zone_name", sid)),
                zone_aliases=tuple(str(a).lower() for a in (item.get("zone_aliases") or [])),
                is_town=bool(item.get("is_town", False)),
                target_level=lvl_raw,
                objective=str(item.get("objective", "")),
                permanent_reward=str(item.get("permanent_reward", "")),
                explore_bias=_norm_vec(bx, by),
                town_id=str(item.get("town_id", "a1_town")),
                next_step_id=str(item["next_step_id"]) if item.get("next_step_id") else None,
            )
        )
    if not steps:
        raise ValueError(f"{p} contains no campaign steps")
    for st in steps:
        if st.next_step_id is not None and st.next_step_id not in seen:
            raise ValueError(f"campaign step `{st.id}` references unknown next_step_id `{st.next_step_id}` in {p}")
        if st.town_id not in seen:
            raise ValueError(f"campaign step `{st.id}` references unknown town_id `{st.town_id}` in {p}")
    return steps


def find_step_by_id(steps: list[CampaignStep], step_id: str) -> CampaignStep:
    key = (step_id or "").strip().lower()
    for st in steps:
        if st.id.lower() == key:
            return st
    avail = ", ".join(s.id for s in steps[:8]) + ("..." if len(steps) > 8 else "")
    raise ValueError(f"unknown campaign step `{step_id}` (e.g. {avail})")


def find_step_by_act(steps: list[CampaignStep], act: int) -> CampaignStep:
    if isinstance(act, bool):
        raise ValueError(f"unknown campaign act `{act}` (expected 1..6)")
    for st in steps:
        if st.act == int(act):
            return st
    raise ValueError(f"unknown campaign act `{act}` (expected 1..6)")


def match_step_by_zone_text(steps: list[CampaignStep], ocr_text: str | None) -> CampaignStep | None:
    """Fuzzy-match an OCR zone header against campaign step zone names & aliases (longest match wins)."""
    low = (ocr_text or "").strip().lower()
    if len(low) < 4:
        return None
    best: tuple[int, CampaignStep] | None = None
    for st in steps:
        cands = (st.zone_name.lower(), *st.zone_aliases)
        for token in cands:
            if len(token) >= 4 and token in low:
                if best is None or len(token) > best[0]:
                    best = (len(token), st)
    return best[1] if best is not None else None


def load_campaign_progress(state_path: Path | None) -> dict[str, Any]:
    """Load persisted campaign progress JSON safely (returns `{}` if missing or unreadable)."""
    if state_path is None or not state_path.is_file():
        return {}
    try:
        obj = json.loads(state_path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def save_campaign_progress(state_path: Path | None, step_id: str, completed_ids: list[str]) -> None:
    """Atomically persist current campaign step and completed milestone IDs."""
    if state_path is None:
        return
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"step_id": step_id, "completed": completed_ids}, indent=2) + "\n"
        fd, tmp = tempfile.mkstemp(prefix=".poe2_camp_", suffix=".tmp", dir=str(state_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(payload)
            os.replace(tmp, state_path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    except Exception:
        pass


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
        clock: Any = time.monotonic,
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
        self._completed: list[str] = [str(x) for x in (saved.get("completed") or []) if str(x) in self._by_id]
        if step_id is not None:
            init_step = find_step_by_id(self._steps, step_id)
        elif act is not None:
            init_step = find_step_by_act(self._steps, act)
        elif saved.get("step_id") in self._by_id:
            init_step = self._steps[self._by_id[str(saved["step_id"])]]
        else:
            init_step = self._steps[0]
        self._idx = self._by_id[init_step.id]

        # Runtime state (protected by `self._lock`).
        self._scan_gen: int = 0
        self._last_scan_t: float = -1e9
        self._last_scan: UiFrameScan = UiFrameScan()
        self._last_combat_t: float = -1e9
        self._last_click_t: float = -1e9
        self._click_until: float = -1e9
        self._click_kind: str = ""
        self._heading: tuple[float, float] = init_step.explore_bias
        self._stuck_since: float | None = None
        self._was_moving: bool = False
        self._unstuck_until: float = -1e9
        self._unstuck_dir: tuple[float, float] = (0.0, 0.0)
        self._unstuck_stage: int = 0
        self._unstuck_active_stage: int = 0
        self._avoid_dir: tuple[float, float] | None = None
        self._avoid_until: float = -1e9
        self._active_loot_key: tuple[int, int] | None = None
        self._active_loot_t0: float = 0.0
        self._loot_blacklist: dict[tuple[int, int], float] = {}
        self._macro_state: str = "TOWN" if init_step.is_town else "EXPLORE"
        self._status_detail: str = init_step.objective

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

    def set_enabled(self, on: bool) -> bool:
        with self._lock:
            self._enabled = bool(on)
            if not self._enabled:
                self._stuck_since = None
                self._was_moving = False
                self._unstuck_until = -1e9
                self._click_until = -1e9
                self._click_kind = ""
            return self._enabled

    def toggle_enabled(self) -> bool:
        with self._lock:
            return self.set_enabled(not self._enabled)

    def advance_step(self) -> CampaignStep:
        """Mark the current campaign milestone complete and move to the next objective."""
        with self._lock:
            cur = self._steps[self._idx]
            if cur.id not in self._completed:
                self._completed.append(cur.id)
            if cur.next_step_id and cur.next_step_id in self._by_id:
                self._idx = self._by_id[cur.next_step_id]
            elif self._idx + 1 < len(self._steps):
                self._idx += 1
            nxt = self._steps[self._idx]
            self._scan_gen += 1
            self._last_scan_t = -1e9
            self._heading = nxt.explore_bias
            self._stuck_since = None
            self._was_moving = False
            self._unstuck_until = -1e9
            self._unstuck_stage = 0
            self._click_until = -1e9
            self._click_kind = ""
            self._active_loot_key = None
            self._loot_blacklist.clear()
            save_campaign_progress(self._state_path, nxt.id, self._completed)
            return nxt

    def prev_step(self) -> CampaignStep:
        """Step back to the previous campaign milestone."""
        with self._lock:
            if self._idx > 0:
                self._idx -= 1
            cur = self._steps[self._idx]
            self._scan_gen += 1
            self._last_scan_t = -1e9
            self._heading = cur.explore_bias
            self._stuck_since = None
            self._was_moving = False
            self._unstuck_until = -1e9
            self._unstuck_stage = 0
            self._click_until = -1e9
            self._click_kind = ""
            self._active_loot_key = None
            save_campaign_progress(self._state_path, cur.id, self._completed)
            return cur

    def reset_runtime(self) -> None:
        """Clear transient navigation timers (e.g. on `[Space]` reset or video rewind)."""
        with self._lock:
            self._scan_gen += 1
            self._last_scan_t = -1e9
            self._last_scan = UiFrameScan()
            self._last_combat_t = -1e9
            self._last_click_t = -1e9
            self._click_until = -1e9
            self._click_kind = ""
            self._stuck_since = None
            self._was_moving = False
            self._unstuck_until = -1e9
            self._unstuck_stage = 0
            self._avoid_dir = None
            self._avoid_until = -1e9
            self._active_loot_key = None
            self._loot_blacklist.clear()

    def format_objective_note(self) -> str:
        """Concise one-line HUD summary of the active campaign milestone & permanent reward."""
        with self._lock:
            st = self._steps[self._idx]
            rew = f" · Reward: {st.permanent_reward}" if st.permanent_reward else ""
            return f"Act {st.act} · {st.zone_name}: {st.objective}{rew}"

    def _has_active_threat(self, tel: dict[str, Any]) -> bool:
        hp = _finite(tel.get("hp_pct"), 1.0)
        risk = _finite(tel.get("cur_threat_risk"), 0.0)
        if hp < 0.72 or risk >= 0.35:
            return True
        raw_boxes = tel.get("cur_boxes")
        if isinstance(raw_boxes, (list, tuple)):
            for b in raw_boxes:
                if not isinstance(b, dict):
                    continue
                cid = b.get("class_id")
                if isinstance(cid, bool) or cid not in (1, 2, 3):
                    continue
                if _finite(b.get("score"), 0.0) >= 0.34:
                    return True
        return False

    def _make_nav_control(
        self,
        *,
        dx: float,
        dy: float,
        cursor_mode: str,
        aim_xy: tuple[float, float] | None = None,
        click_lmb: bool = False,
        dodge: bool = False,
        pause_inputs: bool = False,
        hero_xy: tuple[float, float] = (0.50, 0.46),
    ) -> dict[str, Any]:
        hx, hy = hero_xy
        ndx, ndy = _norm_vec(dx, dy)
        buttons = _vec_to_wasd(ndx, ndy)
        buttons["primary_attack"] = bool(click_lmb)
        buttons["dodge_roll"] = bool(dodge)
        if aim_xy is not None:
            ax, ay = max(0.06, min(0.94, aim_xy[0])), max(0.08, min(0.84, aim_xy[1]))
        else:
            ax = max(0.10, min(0.90, hx + ndx * 0.24))
            ay = max(0.12, min(0.78, hy + ndy * 0.22))
        ctrl: dict[str, Any] = {
            "aim_x": round(ax, 4),
            "aim_y": round(ay, 4),
            "hero_x": round(hx, 4),
            "hero_y": round(hy, 4),
            "move_dx": round(ndx, 4),
            "move_dy": round(ndy, 4),
            "cursor_mode": cursor_mode,
            "buttons": buttons,
        }
        if pause_inputs:
            ctrl["pause_inputs"] = True
        return ctrl

    def _pulse_click(self, now: float, kind: str, cooldown_s: float, hold_s: float = 0.055) -> bool:
        """Hold LMB cleanly for `hold_s` (~55 ms) per click so 60+ Hz ticks never drop a UI/loot click."""
        if self._click_kind == kind and now < self._click_until:
            return True
        if (now - self._last_click_t) >= cooldown_s:
            self._last_click_t = now
            self._click_until = now + hold_s
            self._click_kind = kind
            return True
        return False

    def scan_if_due(
        self,
        frame_pil_or_rgb: Image.Image | np.ndarray | None,
        det_boxes: list[dict[str, Any]] | None = None,
    ) -> None:
        """Run the ~4 Hz pixel UI/minimap scan outside locks, guarded by `_scan_gen`."""
        if frame_pil_or_rgb is None:
            return
        with self._lock:
            if not self._enabled:
                return
            now = float(self._clock())
            if (now - self._last_scan_t) < self._scan_dt:
                return
            if now >= self._avoid_until:
                self._avoid_dir = None
            step = self._steps[self._idx]
            explore_bias = step.explore_bias
            avoid_dir = self._avoid_dir
            enable_ocr = self._enable_ocr
            scan_gen = self._scan_gen

        scan = scan_poe2_ui_frame(
            frame_pil_or_rgb,
            det_boxes=det_boxes if isinstance(det_boxes, list) else None,
            explore_bias=explore_bias,
            avoid_dir=avoid_dir,
            enable_ocr=enable_ocr,
        )

        with self._lock:
            if not self._enabled or self._scan_gen != scan_gen:
                return
            self._last_scan_t = float(self._clock())
            self._last_scan = scan
            if scan.zone_ocr:
                cur_step = self._steps[self._idx]
                matched = match_step_by_zone_text(self._steps, scan.zone_ocr)
                if matched is not None and matched.id != cur_step.id:
                    m_idx = self._by_id[matched.id]
                    if m_idx > self._idx or matched.is_town:
                        if cur_step.id not in self._completed and m_idx > self._idx:
                            self._completed.append(cur_step.id)
                        self._idx = m_idx
                        nxt = self._steps[self._idx]
                        self._heading = nxt.explore_bias
                        self._stuck_since = None
                        self._was_moving = False
                        self._unstuck_until = -1e9
                        self._unstuck_stage = 0
                        self._click_until = -1e9
                        self._click_kind = ""
                        save_campaign_progress(self._state_path, nxt.id, self._completed)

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
            if not self._enabled:
                return tel

            now = float(self._clock())
            step = self._steps[self._idx]
            flow_spd = _finite(
                obs_flow_speed if obs_flow_speed is not None else tel.get("observed_flow_speed"),
                0.0,
            )

            # Expire stale avoid direction & loot blacklist entries.
            if now >= self._avoid_until:
                self._avoid_dir = None
            if self._loot_blacklist:
                self._loot_blacklist = {k: exp for k, exp in self._loot_blacklist.items() if exp > now}

            scan = self._last_scan
            base_ctrl = tel.get("control") if isinstance(tel.get("control"), dict) else {}
            hero_xy = (_finite(base_ctrl.get("hero_x"), 0.50), _finite(base_ctrl.get("hero_y"), 0.46))

            def _attach(ctrl_out: dict[str, Any] | None, state_name: str, detail: str, *, force_valid: bool = False, moving: bool = False) -> dict[str, Any]:
                self._macro_state = state_name
                self._status_detail = detail
                self._was_moving = moving
                out = dict(tel)
                if ctrl_out is not None:
                    out["control"] = ctrl_out
                if force_valid:
                    out["recommendation_valid"] = True
                out["macro"] = {
                    "state": state_name,
                    "act": step.act,
                    "step_id": step.id,
                    "zone_name": step.zone_name,
                    "objective": step.objective,
                    "permanent_reward": step.permanent_reward,
                    "detail": detail,
                }
                return out

            # 1. Highest priority: Death screen -> click Resurrect at Checkpoint safely.
            if scan.death_screen:
                self._stuck_since = None
                self._unstuck_until = -1e9
                pulse = self._pulse_click(now, "respawn", cooldown_s=1.50)
                ctrl = self._make_nav_control(
                    dx=0.0, dy=0.0, cursor_mode="nav_respawn", aim_xy=scan.resurrect_pos, click_lmb=pulse, hero_xy=hero_xy,
                )
                return _attach(ctrl, "RESPAWN", "Death detected · clicking Resurrect at Checkpoint", force_valid=True, moving=False)

            # 2. Safety guard: Pause ALL inputs (and leave OS mouse free) when menu or NPC dialog is open.
            if scan.menu_open or scan.dialog_open:
                self._stuck_since = None
                self._click_until = -1e9
                self._click_kind = ""
                st_nm = "MENU" if scan.menu_open else "DIALOG"
                ctrl = self._make_nav_control(
                    dx=0.0, dy=0.0, cursor_mode="center_guard", aim_xy=hero_xy, click_lmb=False, pause_inputs=True, hero_xy=hero_xy,
                )
                return _attach(ctrl, st_nm, f"{st_nm.title()} open · automated inputs paused", moving=False)

            # 3. System-1 60+ Hz Combat Handoff (non-town zones): zero added latency, raw `FoloOmniModel` control!
            if not step.is_town:
                threat_now = self._has_active_threat(tel)
                if threat_now:
                    self._last_combat_t = now
                if threat_now or (now - self._last_combat_t) <= 0.45:
                    self._stuck_since = None
                    self._active_loot_key = None
                    self._click_until = -1e9
                    self._click_kind = ""
                    return _attach(None, "COMBAT", "System-1 60Hz combat active", moving=False)

            # 4. Safe out-of-combat high-value loot pickup (non-town).
            if not step.is_town:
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
                        continue
                    dist = math.hypot(lt.cx - hero_xy[0], lt.cy - hero_xy[1])
                    click = dist <= 0.22 and self._pulse_click(now, "loot", cooldown_s=0.28)
                    mdx, mdy = (0.0, 0.0) if click else (lt.cx - hero_xy[0], lt.cy - hero_xy[1])
                    ctrl = self._make_nav_control(
                        dx=mdx,
                        dy=mdy,
                        cursor_mode="nav_loot",
                        aim_xy=(lt.cx, lt.cy),
                        click_lmb=click,
                        hero_xy=hero_xy,
                    )
                    return _attach(ctrl, "LOOT", f"Collecting {lt.label}", force_valid=True, moving=False)
                self._active_loot_key = None

            # 5. Multi-stage wall/corner unstuck recovery when optical flow stalls during commanded navigation.
            if now < self._unstuck_until:
                dodge_now = (self._unstuck_active_stage == 0) and (now >= self._unstuck_until - 0.80) and (now <= self._unstuck_until - 0.68)
                ctrl = self._make_nav_control(
                    dx=self._unstuck_dir[0],
                    dy=self._unstuck_dir[1],
                    cursor_mode="nav_unstuck",
                    dodge=dodge_now,
                    hero_xy=hero_xy,
                )
                return _attach(ctrl, "UNSTUCK", f"Obstacle recovery stage {self._unstuck_active_stage + 1}", force_valid=True, moving=True)

            if self._was_moving and flow_spd < 0.035:
                if self._stuck_since is None:
                    self._stuck_since = now
                elif (now - self._stuck_since) >= 1.40:
                    hx_dir, hy_dir = _norm_vec(*self._heading)
                    if math.hypot(hx_dir, hy_dir) < 0.1:
                        hx_dir, hy_dir = _norm_vec(0.7, -0.7)
                    self._avoid_dir = (hx_dir, hy_dir)
                    self._avoid_until = now + 3.0
                    stage = self._unstuck_stage % 3
                    if stage == 0:
                        ux, uy = -hy_dir, hx_dir  # +90 deg
                    elif stage == 1:
                        ux, uy = hy_dir, -hx_dir  # -90 deg
                    else:
                        ux, uy = -hx_dir, -hy_dir  # 180 deg backtrack
                    self._unstuck_dir = _norm_vec(ux, uy)
                    self._heading = self._unstuck_dir
                    self._unstuck_until = now + 0.85
                    self._stuck_since = None
                    self._unstuck_active_stage = stage
                    self._unstuck_stage += 1
                    ctrl = self._make_nav_control(
                        dx=self._unstuck_dir[0],
                        dy=self._unstuck_dir[1],
                        cursor_mode="nav_unstuck",
                        dodge=(stage == 0),
                        hero_xy=hero_xy,
                    )
                    return _attach(ctrl, "UNSTUCK", f"Obstacle recovery stage {stage + 1}", force_valid=True, moving=True)
            else:
                self._stuck_since = None
                if self._was_moving and flow_spd >= 0.06:
                    self._unstuck_stage = 0

            # 6. Town & Transition / Quest NPC navigation.
            npc_cands = [t for t in scan.targets if t.kind == "npc"]
            mm = scan.minimap
            if npc_cands:
                npc = npc_cands[0]
                dist = math.hypot(npc.cx - hero_xy[0], npc.cy - hero_xy[1])
                click = dist <= 0.24 and self._pulse_click(now, "npc", cooldown_s=0.85)
                self._heading = _norm_vec(npc.cx - hero_xy[0], npc.cy - hero_xy[1])
                mdx, mdy = (0.0, 0.0) if click else (npc.cx - hero_xy[0], npc.cy - hero_xy[1])
                ctrl = self._make_nav_control(
                    dx=mdx,
                    dy=mdy,
                    cursor_mode="nav_exit",
                    aim_xy=(npc.cx, npc.cy),
                    click_lmb=click,
                    hero_xy=hero_xy,
                )
                return _attach(ctrl, "TOWN" if step.is_town else "TRANSITION", f"Approaching {npc.label}", force_valid=True, moving=not click)

            if mm.has_exit_marker and not step.is_town:
                self._heading = _norm_vec(0.45 * self._heading[0] + 0.55 * mm.exit_dx, 0.45 * self._heading[1] + 0.55 * mm.exit_dy)
                ctrl = self._make_nav_control(dx=self._heading[0], dy=self._heading[1], cursor_mode="nav_exit", hero_xy=hero_xy)
                return _attach(ctrl, "TRANSITION", f"Following zone exit marker ({step.zone_name})", force_valid=True, moving=True)

            if mm.has_quest_marker:
                self._heading = _norm_vec(0.45 * self._heading[0] + 0.55 * mm.quest_dx, 0.45 * self._heading[1] + 0.55 * mm.quest_dy)
                ctrl = self._make_nav_control(dx=self._heading[0], dy=self._heading[1], cursor_mode="nav_exit", hero_xy=hero_xy)
                return _attach(ctrl, "TOWN" if step.is_town else "TRANSITION", "Following quest objective marker", force_valid=True, moving=True)

            if mm.has_waypoint_marker and step.is_town:
                self._heading = _norm_vec(0.45 * self._heading[0] + 0.55 * mm.waypoint_dx, 0.45 * self._heading[1] + 0.55 * mm.waypoint_dy)
                ctrl = self._make_nav_control(dx=self._heading[0], dy=self._heading[1], cursor_mode="nav_exit", hero_xy=hero_xy)
                return _attach(ctrl, "TOWN", f"Heading to {step.zone_name} Waypoint", force_valid=True, moving=True)

            # 7. Default out-of-combat fog-of-war frontier exploration (or idle town hub safety).
            if step.is_town:
                ctrl = self._make_nav_control(
                    dx=0.0, dy=0.0, cursor_mode="center_guard", aim_xy=hero_xy, click_lmb=False, pause_inputs=True, hero_xy=hero_xy,
                )
                return _attach(ctrl, "TOWN", f"In {step.zone_name} · {step.objective}", force_valid=True, moving=False)

            target_dx, target_dy = (
                (mm.frontier_dx, mm.frontier_dy)
                if mm.visible and mm.frontier_conf >= 0.12
                else step.explore_bias
            )
            self._heading = _norm_vec(0.65 * self._heading[0] + 0.35 * target_dx, 0.65 * self._heading[1] + 0.35 * target_dy)
            if math.hypot(*self._heading) < 0.1:
                self._heading = step.explore_bias
            ctrl = self._make_nav_control(dx=self._heading[0], dy=self._heading[1], cursor_mode="nav_explore", hero_xy=hero_xy)
            src_lbl = "minimap frontier" if (mm.visible and mm.frontier_conf >= 0.12) else "campaign route bias"
            return _attach(ctrl, "EXPLORE", f"Exploring {step.zone_name} via {src_lbl}", force_valid=True, moving=True)

    def apply(
        self,
        frame_pil_or_rgb: Image.Image | np.ndarray | None,
        tel: dict[str, Any] | None,
        *,
        obs_flow_speed: float | None = None,
    ) -> dict[str, Any] | None:
        """Scan frame if due (~4 Hz) and overlay System-2 campaign decisions onto `tel`."""
        if not isinstance(tel, dict):
            return tel
        det_boxes = tel.get("cur_boxes") if isinstance(tel.get("cur_boxes"), list) else None
        self.scan_if_due(frame_pil_or_rgb, det_boxes=det_boxes)
        return self.decide(tel, obs_flow_speed=obs_flow_speed)
