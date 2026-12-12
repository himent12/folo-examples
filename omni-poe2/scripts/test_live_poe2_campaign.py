#!/usr/bin/env python3
"""CPU-only unit tests for the Two-Layer PoE2 Campaign Macro-Brain, pixel UI/minimap scanner, and HUD wiring."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from PIL import Image

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import live_poe2_campaign as camp
import live_poe2_hud as hud_mod
import live_poe2_vision_ui as vui
from live_poe2_control import ControllerConfig, DesktopController, InputBackend
from live_poe2_render import HudRenderer


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


class _RecordingBackend(InputBackend):
    def __init__(self) -> None:
        self.moves: list[tuple[int, int]] = []
        self.keys: list[tuple[str, bool]] = []
        self.mouse: list[tuple[str, bool]] = []
        self.rect: tuple[int, int, int, int] | None = (0, 0, 1280, 720)
        self.cursor_pos: tuple[int, int] = (640, 360)

    def move_mouse_abs(self, x: int, y: int) -> bool:
        self.moves.append((x, y))
        self.cursor_pos = (x, y)
        return True

    def mouse_button(self, button: str, down: bool) -> bool:
        self.mouse.append((button, down))
        return True

    def key_event(self, key: str, down: bool) -> bool:
        self.keys.append((key, down))
        return True

    def get_cursor_pos(self) -> tuple[int, int] | None:
        return self.cursor_pos

    def get_focused_window_rect(self, title_substr: str, target_hwnd: int | None = None) -> tuple[int, int, int, int] | None:
        return self.rect

    def poll_hotkey_edges(self) -> tuple[bool, bool]:
        return False, False


def _base_frame(w: int = 320, h: int = 180) -> np.ndarray:
    """Textured dark-neutral gameplay background that triggers zero UI false positives."""
    rng = np.random.default_rng(7)
    arr = rng.integers(38, 92, size=(h, w, 3), dtype=np.uint8)
    arr[:, :, 1] = np.clip(arr[:, :, 1].astype(np.int32) + 8, 0, 255).astype(np.uint8)
    return arr


def _make_tel(
    *,
    cur_boxes: list[dict[str, Any]] | None = None,
    hp_pct: float = 0.96,
    risk: float = 0.05,
    control: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ctrl = control if control is not None else {
        "aim_x": 0.62,
        "aim_y": 0.42,
        "hero_x": 0.50,
        "hero_y": 0.46,
        "move_dx": 0.0,
        "move_dy": 0.0,
        "cursor_mode": "target_lock",
        "buttons": {
            "move_w": False,
            "move_a": False,
            "move_s": False,
            "move_d": True,
            "primary_attack": True,
            "secondary_skill": False,
            "skill_burst": False,
            "dodge_roll": False,
            "life_flask": False,
        },
    }
    return {
        "tick_idx": 1,
        "mode": "hybrid",
        "hp_pct": hp_pct,
        "mana_pct": 0.85,
        "cur_threat_risk": risk,
        "chosen_action_id": 0,
        "chosen_action_name": "Hold/Attack",
        "chosen_value": 0.42,
        "chosen_risk": risk,
        "recommendation_valid": True,
        "detect_ms": 6.5,
        "cur_boxes": cur_boxes or [],
        "fut_boxes": [],
        "branches": [{"action_id": 0, "action_name": "Hold/Attack", "score": 0.5, "threat_risk": risk}],
        "control": ctrl,
    }


class TestCampaignGraph(unittest.TestCase):
    def test_bundled_acts_1_to_6_graph_integrity(self) -> None:
        steps = camp.load_campaign_steps()
        self.assertGreaterEqual(len(steps), 20)
        acts = {s.act for s in steps}
        self.assertEqual(acts, {1, 2, 3, 4, 5, 6})
        prev_act = 1
        for st in steps:
            self.assertGreaterEqual(st.act, prev_act)
            prev_act = st.act
            self.assertTrue(st.objective.strip())
            n = math.hypot(*st.explore_bias)
            self.assertAlmostEqual(n, 1.0, places=3)
        self.assertEqual(camp.find_step_by_act(steps, 1).act, 1)
        self.assertEqual(camp.find_step_by_act(steps, 2).id, "a2_vastiri_outskirts")
        self.assertFalse(camp.find_step_by_act(steps, 2).is_town)
        self.assertEqual(camp.find_step_by_act(steps, 3).id, "a3_sandswept_marsh")
        self.assertFalse(camp.find_step_by_act(steps, 3).is_town)
        self.assertEqual(camp.find_step_by_act(steps, 6).act, 6)
        self.assertEqual(camp.find_step_by_id(steps, "a2_town").zone_name, "The Ardura Caravan")
        self.assertTrue(camp.find_step_by_id(steps, "a2_town").is_town)
        self.assertEqual(camp.find_step_by_id(steps, "a3_town").zone_name, "Ziggurat Encampment")
        self.assertTrue(camp.find_step_by_id(steps, "a3_town").is_town)
        with self.assertRaises(ValueError):
            camp.find_step_by_act(steps, 7)
        with self.assertRaises(ValueError):
            camp.find_step_by_act(steps, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            camp.find_step_by_id(steps, "nonexistent_step")

    def test_match_step_longest_substring_disambiguates_town_vs_zone(self) -> None:
        steps = camp.load_campaign_steps()
        # Even if Clearfell is checked against "Clearfell Encampment", town must win.
        m_town = camp.match_step_by_zone_text(list(reversed(steps)), "Clearfell Encampment - Act 1")
        self.assertIsNotNone(m_town)
        assert m_town is not None
        self.assertEqual(m_town.id, "a1_town")
        m_zone = camp.match_step_by_zone_text(steps, "Clearfell (Monster Level 3)")
        self.assertIsNotNone(m_zone)
        assert m_zone is not None
        self.assertEqual(m_zone.id, "a1_clearfell")
        self.assertIsNone(camp.match_step_by_zone_text(steps, "abc"))

    def test_invalid_campaign_json_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.json"
            bad.write_text(
                json.dumps({
                    "steps": [
                        {"id": "s1", "act": 1, "zone_name": "Z1", "town_id": "s1", "next_step_id": "missing_step"},
                    ]
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                camp.load_campaign_steps(bad)

            bad_bool = Path(td) / "bad_bool.json"
            bad_bool.write_text(
                json.dumps({"steps": [{"id": "s1", "act": True, "zone_name": "Z1", "town_id": "s1"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                camp.load_campaign_steps(bad_bool)

    def test_progress_persistence_roundtrip_and_corrupt_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "state.json"
            camp.save_campaign_progress(sp, "a2_keth", ["a1_riverbank", "a1_town"])
            loaded = camp.load_campaign_progress(sp)
            self.assertEqual(loaded["step_id"], "a2_keth")
            self.assertEqual(loaded["completed"], ["a1_riverbank", "a1_town"])

            sp.write_text("{corrupt json", encoding="utf-8")
            self.assertEqual(camp.load_campaign_progress(sp), {})

            # Malformed JSON types must not crash CampaignMacroBrain construction.
            sp.write_text(json.dumps({"step_id": [], "completed": 7}), encoding="utf-8")
            brain = camp.CampaignMacroBrain(state_path=sp)
            self.assertEqual(brain.current_step.id, "a1_riverbank")
            self.assertEqual(brain._completed, [])


class TestVisionUiScanner(unittest.TestCase):
    def test_death_screen_positive_and_negative(self) -> None:
        normal = _base_frame()
        dead_n, _ = vui.detect_death_screen(normal)
        self.assertFalse(dead_n)

        # Synthetic PoE2 death screen: dim desaturated frame + crimson banner + bright framed Resurrect button.
        img = np.full((180, 320, 3), 24, dtype=np.uint8)
        img[int(180 * 0.34):int(180 * 0.44), int(320 * 0.35):int(320 * 0.65)] = (210, 28, 28)
        img[int(180 * 0.60):int(180 * 0.65), int(320 * 0.44):int(320 * 0.56)] = (140, 140, 140)
        dead_p, pos = vui.detect_death_screen(img)
        self.assertTrue(dead_p)
        self.assertAlmostEqual(pos[0], 0.50, places=2)
        self.assertAlmostEqual(pos[1], 0.62, places=2)

        # Reproduce the two competing cues separately. A filled life orb
        # invalidates a wide banner. A narrow red flash is never a banner.
        alive = img.copy()
        alive[155:170, 14:22] = (196, 25, 38)
        self.assertFalse(vui.detect_death_screen(alive)[0])
        flash = img.copy()
        flash[54:86] = 24
        flash[58:81, 143:169] = (210, 28, 28)
        self.assertFalse(vui.detect_death_screen(flash)[0])
        self.assertFalse(vui.scan_poe2_safety_fast(flash)[0])

        # Dark saturated fire/boss arena (no grey death desaturation) must NOT trigger death screen.
        boss = np.full((180, 320, 3), (120, 40, 10), dtype=np.uint8)
        boss[int(180 * 0.34):int(180 * 0.44), int(320 * 0.35):int(320 * 0.65)] = (210, 28, 28)
        dead_b, _ = vui.detect_death_screen(boss)
        self.assertFalse(dead_b)

    def test_menu_and_dialog_detection(self) -> None:
        normal = _base_frame()
        self.assertEqual(vui.detect_menu_or_dialog(normal), (False, False))

        # Solid dark slate inventory panel on right half.
        inv = _base_frame()
        inv[int(180 * 0.16):int(180 * 0.80), int(320 * 0.56):int(320 * 0.98)] = (26, 28, 32)
        menu_open, dlg_open = vui.detect_menu_or_dialog(inv)
        self.assertTrue(menu_open)
        self.assertFalse(dlg_open)

        # Lower-center dark NPC dialog strip with crisp bright text bars.
        dlg = _base_frame()
        dlg[int(180 * 0.60):int(180 * 0.84), int(320 * 0.22):int(320 * 0.78)] = (22, 24, 26)
        dlg[int(180 * 0.68):int(180 * 0.70), int(320 * 0.30):int(320 * 0.68)] = (225, 222, 210)
        menu_d, dlg_d = vui.detect_menu_or_dialog(dlg)
        self.assertFalse(menu_d)
        self.assertTrue(dlg_d)

    def test_minimap_frontier_avoid_and_markers(self) -> None:
        img = _base_frame()
        y0, y1 = int(180 * 0.04), int(180 * 0.28)
        x0, x1 = int(320 * 0.80), int(320 * 0.99)
        mm = img[y0:y1, x0:x1]
        mh, mw = mm.shape[:2]
        # Dark fog background across minimap, bright grey wall blocking East half, open fog West half.
        mm[:, :] = (12, 12, 14)
        mm[mh // 4 : (3 * mh) // 4, int(mw * 0.58) : int(mw * 0.76)] = (165, 175, 190)

        res = vui.analyze_minimap(img, explore_bias=(0.0, 0.0))
        self.assertTrue(res.visible)
        self.assertLess(res.frontier_dx, -0.3)
        self.assertGreater(res.frontier_conf, 0.12)

        # Avoid West -> should shift away from pure West.
        res_avoid = vui.analyze_minimap(img, explore_bias=(0.0, 0.0), avoid_dir=(-1.0, 0.0))
        self.assertGreater(res_avoid.frontier_dx, res.frontier_dx - 0.01)

        # Place orange doorway marker at top of minimap, blue waypoint at bottom, yellow quest at left.
        mm[3:7, mw // 2 - 2 : mw // 2 + 2] = (235, 130, 20)     # orange exit (North: dy < 0)
        mm[mh - 7 : mh - 3, mw // 2 - 2 : mw // 2 + 2] = (30, 155, 235)  # blue waypoint (South: dy > 0)
        mm[mh // 2 - 2 : mh // 2 + 2, 3:7] = (240, 225, 35)     # gold quest `!` (West: dx < 0)
        res_m = vui.analyze_minimap(img)
        self.assertTrue(res_m.has_exit_marker)
        self.assertLess(res_m.exit_dy, -0.6)
        self.assertTrue(res_m.has_waypoint_marker)
        self.assertGreater(res_m.waypoint_dy, 0.6)
        self.assertTrue(res_m.has_quest_marker)
        self.assertLess(res_m.quest_dx, -0.6)

    def test_world_interactables_loot_priority_and_npc_cluster(self) -> None:
        img = _base_frame()
        # Paint Unique orange plate at (0.35, 0.45), Currency cream/gold-tan at (0.50, 0.62),
        # Rare yellow plate at (0.65, 0.45), and blank/grey ordinary loot at (0.25, 0.62).
        img[75:87, 102:122] = (225, 115, 22)
        img[106:118, 150:170] = (212, 178, 124)
        img[75:87, 198:218] = (235, 215, 45)
        img[106:118, 70:90] = (90, 90, 90)
        # Compact golden `!` above NPC at (0.50, 0.30).
        img[52:59, 158:162] = (250, 220, 25)
        boxes = [
            {"class_id": 4, "cx": 0.65, "cy": 0.45, "w": 0.07, "h": 0.05, "score": 0.62},
            {"class_id": 4, "cx": 0.50, "cy": 0.62, "w": 0.07, "h": 0.05, "score": 0.62},
            {"class_id": 4, "cx": 0.35, "cy": 0.45, "w": 0.07, "h": 0.05, "score": 0.62},
            {"class_id": 4, "cx": 0.25, "cy": 0.62, "w": 0.07, "h": 0.05, "score": 0.85},  # blank grey ignored
            {"class_id": 4, "cx": 0.50, "cy": 0.50, "w": 1e308, "h": 1e308, "score": 0.90},  # huge finite safe
            {"class_id": 4, "cx": 0.50, "cy": 0.50, "w": 0.0, "h": 0.05, "score": 0.90},  # zero-width ignored
            {"class_id": True, "cx": 0.50, "cy": 0.50, "w": 0.05, "h": 0.05, "score": 0.90},  # bool class_id ignored
            {"class_id": 4, "cx": True, "cy": 0.50, "w": 0.05, "h": 0.05, "score": 0.90},  # bool cx ignored
        ]
        targets = vui.detect_world_interactables(img, boxes)
        loot = [t for t in targets if t.kind == "loot_high"]
        npcs = [t for t in targets if t.kind == "npc"]
        self.assertEqual([t.label for t in loot[:3]], ["Unique Loot", "Currency", "Rare Loot"])
        # Blank grey loot box must not be promoted to loot_high.
        self.assertFalse(any(abs(t.cx - 0.25) < 0.02 for t in loot))
        self.assertEqual(len(npcs), 1)
        self.assertAlmostEqual(npcs[0].cx, 0.50, delta=0.03)

        # Wide horizontal yellow nameplate alone (no det_boxes) must NOT false-positive as an NPC `!`.
        wide_bar = _base_frame()
        wide_bar[80:84, 130:180] = (245, 220, 30)
        self.assertEqual([t for t in vui.detect_world_interactables(wide_bar, None) if t.kind == "npc"], [])

        # Direct calls on invalid 2D or 4-channel RGBA arrays must not crash or corrupt results.
        gray_2d = np.zeros((180, 320), dtype=np.uint8)
        self.assertFalse(vui.detect_death_screen(gray_2d)[0])
        self.assertEqual(vui.detect_menu_or_dialog(gray_2d), (False, False))
        self.assertFalse(vui.analyze_minimap(gray_2d).visible)
        self.assertEqual(vui.detect_world_interactables(gray_2d, boxes), [])
        rgba = np.dstack([_base_frame(), np.full((180, 320), 255, dtype=np.uint8)])
        self.assertEqual(vui.detect_menu_or_dialog(rgba), (False, False))

    def test_scan_handles_hd_pil_image(self) -> None:
        pil = Image.fromarray(_base_frame(1280, 720))
        scan = vui.scan_poe2_ui_frame(pil)
        self.assertFalse(scan.death_screen)
        self.assertFalse(scan.menu_open)
        self.assertFalse(scan.dialog_open)


class TestCampaignMacroBrain(unittest.TestCase):
    def test_respawn_releases_held_combat_inputs_then_pulses_clean_click(self) -> None:
        for move_style in ("wasd", "click"):
            clk = _FakeClock()
            backend = _RecordingBackend()
            ctrl = DesktopController(ControllerConfig(enable_control=True, move_style=move_style), backend=backend, clock=clk)
            ctrl.set_armed(True)
            brain = camp.CampaignMacroBrain(step_id="a1_clearfell", scan_hz=10.0, clock=clk)

            # Active combat holding LMB + dodge_roll.
            combat_tel = _make_tel(
                cur_boxes=[{"class_id": 1, "cx": 0.6, "cy": 0.4, "w": 0.08, "h": 0.10, "score": 0.90}],
            )
            combat_tel["control"]["buttons"]["dodge_roll"] = True
            with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan()):
                ctrl.apply(brain.apply(_base_frame(), combat_tel))
            self.assertIn("LMB", ctrl._held_mouse)
            self.assertTrue(len(ctrl._held_keys) > 0)
            backend.mouse.clear()
            backend.keys.clear()

            # Death screen arrives: tick 1 releases ALL held combat keys & LMB cleanly (`pause_inputs=True`),
            # tick 2 moves cursor to Resurrect and sends a brand-new LMB down edge, tick 3 stays held (<55ms),
            # tick 4 releases LMB during cooldown!
            dead_scan = vui.UiFrameScan(death_screen=True, resurrect_pos=(0.50, 0.62))
            with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=dead_scan):
                clk.advance(0.15)
                out1 = brain.apply(_base_frame(), combat_tel)
                assert out1 is not None
                self.assertEqual(out1["macro"]["state"], "RESPAWN")
                self.assertTrue(out1["control"].get("pause_inputs"))
                ctrl.apply(out1)
                self.assertEqual(len(ctrl._held_mouse), 0)
                self.assertEqual(len(ctrl._held_keys), 0)

                clk.advance(0.02)
                out2 = brain.apply(_base_frame(), combat_tel)
                assert out2 is not None
                self.assertTrue(out2["control"]["buttons"]["primary_attack"])
                ctrl.apply(out2)

                clk.advance(0.03)
                out3 = brain.apply(_base_frame(), combat_tel)
                assert out3 is not None
                self.assertTrue(out3["control"]["buttons"]["primary_attack"])
                ctrl.apply(out3)

                clk.advance(0.04)
                out4 = brain.apply(_base_frame(), combat_tel)
                assert out4 is not None
                self.assertFalse(out4["control"]["buttons"]["primary_attack"])
                ctrl.apply(out4)

            self.assertEqual(backend.mouse, [("LMB", False), ("LMB", True), ("LMB", False)])
            ctrl.close()

    def test_menu_and_dialog_pause_controller_and_leave_os_mouse_untouched(self) -> None:
        clk = _FakeClock()
        backend = _RecordingBackend()
        ctrl = DesktopController(ControllerConfig(enable_control=True), backend=backend, clock=clk)
        ctrl.set_armed(True)

        # First hold a movement key during normal combat.
        ctrl.apply(_make_tel())
        self.assertTrue(any(k == "d" and down for k, down in backend.keys))
        moves_before = len(backend.moves)

        brain = camp.CampaignMacroBrain(step_id="a1_clearfell", scan_hz=10.0, clock=clk)
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan(menu_open=True)):
            out = brain.apply(_base_frame(), _make_tel())
        assert out is not None
        self.assertEqual(out["macro"]["state"], "MENU")
        self.assertTrue(out["control"].get("pause_inputs"))
        status = ctrl.apply(out)
        self.assertEqual(status, "MACRO PAUSED")
        # Zero additional OS mouse movements when menu is open, and held keys were released!
        self.assertEqual(len(backend.moves), moves_before)
        self.assertTrue(any(k == "d" and not down for k, down in backend.keys))
        ctrl.close()

    def test_combat_handoff_preserves_raw_control_and_hysteresis(self) -> None:
        clk = _FakeClock()
        brain = camp.CampaignMacroBrain(step_id="a1_clearfell", scan_hz=10.0, clock=clk)
        raw_ctrl = {
            "aim_x": 0.77,
            "aim_y": 0.33,
            "hero_x": 0.50,
            "hero_y": 0.46,
            "move_dx": -0.8,
            "move_dy": 0.2,
            "cursor_mode": "kite_target",
            "buttons": {"move_a": True, "primary_attack": True},
        }
        tel_enemy = _make_tel(
            cur_boxes=[{"class_id": 1, "cx": 0.77, "cy": 0.33, "w": 0.08, "h": 0.12, "score": 0.85}],
            control=raw_ctrl,
        )
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan()):
            out_c = brain.apply(_base_frame(), tel_enemy)
            assert out_c is not None
            self.assertEqual(out_c["macro"]["state"], "COMBAT")
            self.assertEqual(out_c["control"], raw_ctrl)

            # Threat clears: stays COMBAT within 0.45s hysteresis.
            clk.advance(0.25)
            out_h = brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.02))
            assert out_h is not None
            self.assertEqual(out_h["macro"]["state"], "COMBAT")

            # Past 0.45s hysteresis: cleanly transitions to EXPLORE.
            clk.advance(0.30)
            out_e = brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.02))
            assert out_e is not None
            self.assertEqual(out_e["macro"]["state"], "EXPLORE")
            self.assertEqual(out_e["control"]["cursor_mode"], "nav_explore")

    def test_loot_pickup_and_timeout_blacklist(self) -> None:
        clk = _FakeClock()
        brain = camp.CampaignMacroBrain(step_id="a1_clearfell", scan_hz=10.0, clock=clk)
        loot_scan = vui.UiFrameScan(targets=[vui.UiWorldTarget("loot_high", 0.58, 0.46, 0.92, "Unique Loot")])
        tel = _make_tel(cur_boxes=[], risk=0.01)
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=loot_scan):
            out1 = brain.apply(_base_frame(), tel)
            assert out1 is not None
            self.assertEqual(out1["macro"]["state"], "LOOT")
            self.assertTrue(out1["control"]["buttons"]["primary_attack"])
            # Movement pauses during close click so cursor lands on the nameplate.
            self.assertEqual(out1["control"]["move_dx"], 0.0)

            # After 2.3s stuck trying to collect same item -> blacklists it and resumes EXPLORE.
            clk.advance(2.3)
            out2 = brain.apply(_base_frame(), tel)
            assert out2 is not None
            self.assertEqual(out2["macro"]["state"], "EXPLORE")

    def test_unstuck_never_triggers_in_idle_town_and_cycles_stages_when_exploring(self) -> None:
        clk = _FakeClock()
        # 1. Idle town: flow=0 forever must NEVER trigger UNSTUCK.
        town_brain = camp.CampaignMacroBrain(step_id="a1_town", scan_hz=10.0, clock=clk)
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan()):
            for _ in range(6):
                out_t = town_brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.0), obs_flow_speed=0.0)
                assert out_t is not None
                self.assertEqual(out_t["macro"]["state"], "TOWN")
                self.assertTrue(out_t["control"].get("pause_inputs"))
                clk.advance(0.6)

        # 2. Exploring zone with flow=0 -> triggers Stage 1 (+90° + Dodge), then Stage 2 (-90°), then resets on movement.
        exp_brain = camp.CampaignMacroBrain(step_id="a1_clearfell", scan_hz=10.0, clock=clk)
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan()):
            o0 = exp_brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.0), obs_flow_speed=0.0)
            assert o0 is not None
            self.assertEqual(o0["macro"]["state"], "EXPLORE")

            clk.advance(0.1)
            exp_brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.0), obs_flow_speed=0.0)  # starts stuck timer
            clk.advance(1.5)
            u1 = exp_brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.0), obs_flow_speed=0.0)
            assert u1 is not None
            self.assertEqual(u1["macro"]["state"], "UNSTUCK")
            self.assertIn("stage 1", u1["macro"]["detail"])
            self.assertTrue(u1["control"]["buttons"]["dodge_roll"])

            # Let stage 1 finish, stay stalled -> triggers stage 2 (no dodge).
            clk.advance(0.95)
            exp_brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.0), obs_flow_speed=0.0)  # starts stuck timer
            clk.advance(1.5)
            u2 = exp_brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.0), obs_flow_speed=0.0)
            assert u2 is not None
            self.assertEqual(u2["macro"]["state"], "UNSTUCK")
            self.assertIn("stage 2", u2["macro"]["detail"])
            self.assertFalse(u2["control"]["buttons"]["dodge_roll"])

            # Healthy motion resumes -> exits unstuck and resets stage counter back to 0.
            clk.advance(0.95)
            ok_move = exp_brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.0), obs_flow_speed=0.12)
            assert ok_move is not None
            self.assertEqual(ok_move["macro"]["state"], "EXPLORE")
            self.assertEqual(exp_brain._nav.stage, 2)  # A single spike cannot reset recovery.
            clk.advance(1.05)
            exp_brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.0), obs_flow_speed=0.12)
            self.assertEqual(exp_brain._nav.stage, 0)

    def test_menu_releases_on_first_frame_within_cache_window_without_calling_ocr(self) -> None:
        clk = _FakeClock()
        backend = _RecordingBackend()
        ctrl = DesktopController(ControllerConfig(enable_control=True), backend=backend, clock=clk)
        ctrl.set_armed(True)

        # Enable OCR with 4 Hz scan cadence: tick 1 explores normal frame -> holds movement keys.
        brain = camp.CampaignMacroBrain(step_id="a1_clearfell", enable_ocr=True, scan_hz=4.0, clock=clk)
        with mock.patch.object(vui, "read_zone_header_ocr", return_value=None):
            out1 = brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01))
        assert out1 is not None
        self.assertEqual(out1["macro"]["state"], "EXPLORE")
        ctrl.apply(out1)
        self.assertTrue(len(ctrl._held_keys) > 0)
        moves_before = len(backend.moves)

        # 16ms later (still well inside 250ms 4 Hz cache!), inventory menu opens.
        # Must pause IMMEDIATELY without waiting 250ms AND without ever invoking synchronous OCR!
        clk.advance(0.016)
        inv = _base_frame()
        inv[int(180 * 0.16):int(180 * 0.80), int(320 * 0.56):int(320 * 0.98)] = (26, 28, 32)
        with mock.patch.object(vui, "read_zone_header_ocr", side_effect=AssertionError("OCR must not run on open menu")):
            out2 = brain.apply(inv, _make_tel(cur_boxes=[], risk=0.01))
        assert out2 is not None
        self.assertEqual(out2["macro"]["state"], "MENU")
        self.assertTrue(out2["control"].get("pause_inputs"))
        status = ctrl.apply(out2)
        self.assertEqual(status, "MACRO PAUSED")
        self.assertEqual(len(ctrl._held_keys), 0)
        self.assertEqual(len(backend.moves), moves_before)
        ctrl.close()

    def test_act2_and_act3_intro_areas_allow_combat_handoff(self) -> None:
        for act_num in (2, 3):
            clk = _FakeClock()
            brain = camp.CampaignMacroBrain(act=act_num, scan_hz=10.0, clock=clk)
            with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan()):
                out = brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.80))
            assert out is not None
            self.assertEqual(out["macro"]["state"], "COMBAT", f"Act {act_num} opening zone must not suppress combat")

    def test_opposite_180_degree_frontier_turns_smoothly(self) -> None:
        clk = _FakeClock()
        brain = camp.CampaignMacroBrain(step_id="a1_clearfell", scan_hz=10.0, clock=clk)  # explore_bias = (0, -1) North
        south_mm = vui.UiFrameScan(
            minimap=vui.MinimapAnalysis(visible=True, frontier_dx=0.0, frontier_dy=1.0, frontier_conf=1.0)
        )
        out = None
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=south_mm):
            for _ in range(15):
                out = brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01), obs_flow_speed=0.15)
                clk.advance(0.05)
        assert out is not None
        self.assertGreater(out["control"]["move_dy"], 0.85)

    def test_click_to_move_emits_distinct_lmb_release_and_click_edges_for_loot_and_npc(self) -> None:
        clk = _FakeClock()
        backend = _RecordingBackend()
        ctrl = DesktopController(ControllerConfig(enable_control=True, move_style="click"), backend=backend, clock=clk)
        ctrl.set_armed(True)
        brain = camp.CampaignMacroBrain(step_id="a1_clearfell", scan_hz=100.0, clock=clk)

        # 1. Approach far loot (dist > 0.22) -> click-to-move holds LMB down.
        far_loot = vui.UiFrameScan(targets=[vui.UiWorldTarget("loot_high", 0.82, 0.46, 0.90, "Unique Loot")])
        near_loot = vui.UiFrameScan(targets=[vui.UiWorldTarget("loot_high", 0.56, 0.46, 0.90, "Unique Loot")])
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=far_loot):
            ctrl.apply(brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01)))
        self.assertEqual(backend.mouse, [("LMB", True)])

        # 2. Enter loot range -> tick 1 releases LMB, tick 2 clicks LMB down, tick 3 (past 55ms) releases LMB,
        #    tick 4 (past 0.28s cooldown) clicks LMB down again!
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=near_loot):
            clk.advance(0.02)
            ctrl.apply(brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01)))  # release gap
            clk.advance(0.02)
            ctrl.apply(brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01)))  # fresh click #1
            clk.advance(0.08)
            ctrl.apply(brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01)))  # release after 55ms pulse
            clk.advance(0.30)
            ctrl.apply(brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01)))  # fresh click #2
        self.assertEqual(
            backend.mouse,
            [("LMB", True), ("LMB", False), ("LMB", True), ("LMB", False), ("LMB", True)],
        )

        # 3. Same distinct release-click-release edge for NPC interaction.
        ctrl.release_all()
        backend.mouse.clear()
        far_npc = vui.UiFrameScan(targets=[vui.UiWorldTarget("npc", 0.82, 0.46, 0.72, "Quest NPC (!)")])
        near_npc = vui.UiFrameScan(targets=[vui.UiWorldTarget("npc", 0.56, 0.46, 0.72, "Quest NPC (!)")])
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=far_npc):
            clk.advance(0.02)
            ctrl.apply(brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01)))
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=near_npc):
            clk.advance(0.02)
            ctrl.apply(brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01)))  # release gap
            clk.advance(0.02)
            ctrl.apply(brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01)))  # fresh NPC click
            clk.advance(0.08)
            ctrl.apply(brain.apply(_base_frame(), _make_tel(cur_boxes=[], risk=0.01)))  # release after 55ms pulse
        self.assertEqual(
            backend.mouse,
            [("LMB", True), ("LMB", False), ("LMB", True), ("LMB", False)],
        )
        ctrl.close()

    def test_step_navigation_ocr_debounce_and_stale_scan_discard(self) -> None:
        clk = _FakeClock()
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "prog.json"
            brain = camp.CampaignMacroBrain(step_id="a1_riverbank", state_path=sp, enable_ocr=True, scan_hz=10.0, clock=clk)
            nxt = brain.advance_step()
            self.assertEqual(nxt.id, "a1_town")
            self.assertEqual(brain.prev_step().id, "a1_riverbank")

            # Verify advance_step / prev_step clear cached RESPAWN scan immediately!
            with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan(death_screen=True)):
                brain.apply(_base_frame(), _make_tel())
            self.assertTrue(brain._last_scan.death_screen)
            brain.advance_step()
            self.assertFalse(brain._last_scan.death_screen)
            out_after_adv = brain.decide(_make_tel(cur_boxes=[], risk=0.01))
            assert out_after_adv is not None
            self.assertEqual(out_after_adv["macro"]["state"], "TOWN")
            brain.prev_step()

            # OCR debounce: 1st matching scan does NOT advance yet; 2nd consecutive match advances & persists!
            ocr_scan = vui.UiFrameScan(zone_ocr="Clearfell")
            with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=ocr_scan):
                brain.apply(_base_frame(), _make_tel())
                self.assertEqual(brain.current_step.id, "a1_riverbank")
                clk.advance(0.2)
                brain.apply(_base_frame(), _make_tel())
            self.assertEqual(brain.current_step.id, "a1_clearfell")
            self.assertEqual(camp.load_campaign_progress(sp)["step_id"], "a1_clearfell")

            # Porting back to town via OCR, then leaving town into an earlier zone (Grelwood < Ogham Manor),
            # must preserve the saved forward high-water milestone on disk!
            brain_hw = camp.CampaignMacroBrain(step_id="a1_ogham_manor", state_path=sp, enable_ocr=True, scan_hz=10.0, clock=clk)
            brain_hw.persist_progress(*brain_hw._next_save_snapshot_locked("a1_ogham_manor"))
            town_ocr = vui.UiFrameScan(zone_ocr="Clearfell Encampment")
            with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=town_ocr):
                clk.advance(0.2)
                brain_hw.apply(_base_frame(), _make_tel())
                clk.advance(0.2)
                brain_hw.apply(_base_frame(), _make_tel())
            self.assertEqual(brain_hw.current_step.id, "a1_town")
            self.assertEqual(camp.load_campaign_progress(sp)["step_id"], "a1_ogham_manor")

            grel_ocr = vui.UiFrameScan(zone_ocr="The Grelwood")
            with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=grel_ocr):
                clk.advance(0.2)
                brain_hw.apply(_base_frame(), _make_tel())
                clk.advance(0.2)
                brain_hw.apply(_base_frame(), _make_tel())
            self.assertEqual(brain_hw.current_step.id, "a1_grelwood")
            self.assertEqual(camp.load_campaign_progress(sp)["step_id"], "a1_ogham_manor")

            # Delayed older OCR save snapshot cannot overwrite a newer manual step on disk!
            old_snap = brain_hw._next_save_snapshot_locked("a1_clearfell")
            brain_hw.advance_step()  # moves to a1_red_vale with higher seq and persists it
            self.assertEqual(camp.load_campaign_progress(sp)["step_id"], "a1_red_vale")
            brain_hw.persist_progress(*old_snap)
            self.assertEqual(camp.load_campaign_progress(sp)["step_id"], "a1_red_vale")

            # Opening a menu clears any pending 1-hit OCR debounce so 1 post-menu hit does not advance.
            brain_m = camp.CampaignMacroBrain(step_id="a1_riverbank", enable_ocr=True, scan_hz=10.0, clock=clk)
            with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan(zone_ocr="Clearfell")):
                clk.advance(0.2)
                brain_m.apply(_base_frame(), _make_tel())
            self.assertEqual(brain_m._ocr_cand_hits, 1)
            inv = _base_frame()
            inv[int(180 * 0.16):int(180 * 0.80), int(320 * 0.56):int(320 * 0.98)] = (26, 28, 32)
            clk.advance(0.02)
            brain_m.apply(inv, _make_tel())
            self.assertEqual(brain_m._ocr_cand_hits, 0)
            with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan(zone_ocr="Clearfell")):
                clk.advance(0.2)
                brain_m.apply(_base_frame(), _make_tel())
            self.assertEqual(brain_m.current_step.id, "a1_riverbank")

            # Toggle off & back on during prepare_scan discards stale scan via _scan_gen!
            def _toggle_during_scan(*_a, **_kw):
                brain.set_enabled(False)
                brain.set_enabled(True)
                return vui.UiFrameScan(death_screen=True)

            clk.advance(1.0)
            with mock.patch.object(camp, "scan_poe2_ui_frame", side_effect=_toggle_during_scan):
                brain.scan_if_due(_base_frame())
            self.assertFalse(brain._last_scan.death_screen)


class TestCampaignHudIntegration(unittest.TestCase):
    def test_cli_validation_campaign_defaults_and_rejects_bad_args(self) -> None:
        ap = hud_mod.build_arg_parser()
        args = hud_mod.validate_cli_args(ap, ap.parse_args(["--campaign", "--act", "2"]))
        self.assertEqual(args.mode, "hybrid")
        self.assertEqual(args.model_hz, 60.0)
        macro = hud_mod.build_macro_from_args(args)
        self.assertIsNotNone(macro)
        assert macro is not None
        self.assertEqual(macro.current_step.act, 2)
        self.assertEqual(macro.current_step.id, "a2_vastiri_outskirts")

        # --campaign-ocr alone implies --campaign and defaults mode to hybrid.
        ocr_args = hud_mod.validate_cli_args(ap, ap.parse_args(["--campaign-ocr"]))
        self.assertEqual(ocr_args.mode, "hybrid")
        self.assertIsNotNone(hud_mod.build_macro_from_args(ocr_args))

        with self.assertRaises(SystemExit):
            hud_mod.validate_cli_args(ap, ap.parse_args(["--act", "9"]))
        with self.assertRaises(SystemExit):
            hud_mod.validate_cli_args(ap, ap.parse_args(["--campaign-step", "bogus_zone"]))
        with self.assertRaises(SystemExit):
            hud_mod.validate_cli_args(ap, ap.parse_args(["--act", "2", "--campaign-step", "a2_town"]))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SystemExit):
                hud_mod.validate_cli_args(ap, ap.parse_args(["--campaign", "--campaign-state", td]))
            clip = Path(td) / "clip.mp4"
            clip.write_bytes(b"mp4")
            with self.assertRaises(SystemExit):
                hud_mod.validate_cli_args(
                    ap, ap.parse_args(["--video", str(clip), "--campaign", "--campaign-state", str(clip)]),
                )
            # Implicit live default state path must also be protected from --record collision.
            with self.assertRaises(SystemExit):
                hud_mod.validate_cli_args(
                    ap, ap.parse_args(["--campaign", "--record", str(camp.DEFAULT_STATE_PATH)]),
                )

    def test_renderer_handles_macro_pill_nav_cursor_and_malformed_macro_payload(self) -> None:
        hud = HudRenderer({"model_arch": "folo-omni", "model_params": 6_400_000, "precision": "FP16", "resolution": [320, 192]})
        frame = Image.fromarray(_base_frame(640, 360))
        brain = camp.CampaignMacroBrain(step_id="a1_clearfell")
        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan()):
            tel = brain.apply(frame, _make_tel(cur_boxes=[], risk=0.02))
        canvas = hud.render(
            frame,
            tel,
            None,
            live_hz=62.5,
            mode_ui="hybrid",
            control_status="MACRO PAUSED",
            macro_note=brain.format_objective_note(),
        )
        self.assertEqual(canvas.size, (1280, 720))

        # Malformed macro dict must never crash rendering.
        bad_tel = _make_tel()
        bad_tel["macro"] = {"state": 12345}
        canvas2 = hud.render(frame, bad_tel, None, live_hz=60.0)
        self.assertEqual(canvas2.size, (1280, 720))

    def test_fast_control_loop_async_ocr_never_blocks_menu_release(self) -> None:
        ocr_entered = threading.Event()
        ocr_release = threading.Event()
        inv_arr = _base_frame()
        inv_arr[int(180 * 0.16):int(180 * 0.80), int(320 * 0.56):int(320 * 0.98)] = (26, 28, 32)
        state = {"menu": False}

        class _SwitchSource:
            status_note = "ok"
            target_hwnd = 1234

            def read_frame(self):
                return Image.fromarray(inv_arr if state["menu"] else _base_frame())

            def close(self) -> None:
                pass

        class _FastClient:
            ready = {"model_arch": "folo-omni", "model_params": 6_400_000}

            def infer(self, _fr, **_kw):
                return _make_tel(cur_boxes=[], risk=0.01), None

            def reset(self) -> None:
                pass

            def shutdown_rpc(self) -> None:
                pass

        def _blocked_ocr(_rgb):
            ocr_entered.set()
            ocr_release.wait(timeout=2.0)
            return "Clearfell"

        backend = _RecordingBackend()
        ctrl = DesktopController(ControllerConfig(enable_control=True), backend=backend)
        ctrl.set_armed(True)
        macro = camp.CampaignMacroBrain(step_id="a1_riverbank", enable_ocr=True, scan_hz=20.0)
        with mock.patch.object(camp, "read_zone_header_ocr", side_effect=_blocked_ocr):
            loop = hud_mod.FastControlLoop(
                _SwitchSource,
                _FastClient(),
                ctrl,
                model_hz=60.0,
                mode="hybrid",
                horizon=2,
                sample_steps=2,
                want_imagined_rgb=False,
                macro=macro,
            )
            try:
                # Wait until async OCR thread is actively blocked inside Tesseract.
                self.assertTrue(ocr_entered.wait(timeout=2.0))
                # Open inventory menu while OCR is still blocked -> MUST release inputs immediately!
                state["menu"] = True
                t0 = time.monotonic()
                released = False
                while time.monotonic() - t0 < 0.5:
                    _, tel, *_ = loop.snapshot()
                    if isinstance(tel, dict) and (tel.get("macro") or {}).get("state") == "MENU" and len(ctrl._held_keys) == 0:
                        released = True
                        break
                    time.sleep(0.01)
                self.assertTrue(released, "Menu release must not block on in-flight OCR")
            finally:
                ocr_release.set()
                loop.stop()

    def test_fast_control_loop_pause_discards_pre_pause_ocr_progress(self) -> None:
        started = threading.Event()
        release = threading.Event()

        class _DummySource:
            status_note = "ok"
            target_hwnd = 1234

            def __init__(self) -> None:
                self._img = Image.fromarray(_base_frame(320, 180))

            def read_frame(self):
                return self._img

            def close(self) -> None:
                pass

        class _BlockingClient:
            ready = {"model_arch": "folo-omni", "model_params": 6_400_000}

            def infer(self, _fr, **_kw):
                started.set()
                release.wait(timeout=2.0)
                return _make_tel(cur_boxes=[], risk=0.01), None

            def reset(self) -> None:
                pass

            def shutdown_rpc(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "state.json"
            macro = camp.CampaignMacroBrain(step_id="a1_riverbank", state_path=sp, enable_ocr=True, scan_hz=100.0)
            # Pre-seed 1 OCR hit so a committed 2nd hit WOULD advance & write disk.
            macro._ocr_cand_id = "a1_clearfell"
            macro._ocr_cand_hits = 1
            ctrl = DesktopController(ControllerConfig(enable_control=True), backend=_RecordingBackend())
            ctrl.set_armed(True)
            with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan(zone_ocr="Clearfell")):
                loop = hud_mod.FastControlLoop(
                    _DummySource,
                    _BlockingClient(),
                    ctrl,
                    model_hz=60.0,
                    mode="hybrid",
                    horizon=2,
                    sample_steps=2,
                    want_imagined_rgb=False,
                    macro=macro,
                )
                try:
                    self.assertTrue(started.wait(timeout=2.0))
                    loop.set_options(paused=True)
                    release.set()
                    time.sleep(0.08)
                    # Discarded pre-pause tick MUST NOT advance step or persist state JSON!
                    self.assertEqual(macro.current_step.id, "a1_riverbank")
                    self.assertFalse(sp.exists())
                finally:
                    release.set()
                    loop.stop()

    def test_fast_control_loop_with_macro_and_atomic_toggle(self) -> None:
        class _DummySource:
            status_note = "ok"
            target_hwnd = 1234

            def __init__(self) -> None:
                self._img = Image.fromarray(_base_frame(320, 180))

            def read_frame(self):
                return self._img

            def close(self) -> None:
                pass

        class _DummyClient:
            ready = {"model_arch": "folo-omni", "model_params": 6_400_000}

            def __init__(self) -> None:
                self.ticks = 0

            def infer(self, _fr, **_kw):
                self.ticks += 1
                return _make_tel(cur_boxes=[], risk=0.01), None

            def reset(self) -> None:
                pass

            def shutdown_rpc(self) -> None:
                pass

        backend = _RecordingBackend()
        ctrl = DesktopController(ControllerConfig(enable_control=True), backend=backend)
        ctrl.set_armed(True)
        macro = camp.CampaignMacroBrain(step_id="a1_clearfell", scan_hz=20.0)
        client = _DummyClient()

        with mock.patch.object(camp, "scan_poe2_ui_frame", return_value=vui.UiFrameScan()):
            loop = hud_mod.FastControlLoop(
                _DummySource,
                client,
                ctrl,
                model_hz=60.0,
                mode="hybrid",
                horizon=2,
                sample_steps=2,
                want_imagined_rgb=False,
                macro=macro,
            )
            try:
                deadline = time.monotonic() + 2.0
                tel = None
                while time.monotonic() < deadline:
                    _, tel, *_ = loop.snapshot()
                    if isinstance(tel, dict) and isinstance(tel.get("macro"), dict):
                        break
                    time.sleep(0.01)
                self.assertIsNotNone(tel)
                assert tel is not None
                self.assertEqual(tel["macro"]["state"], "EXPLORE")

                # Atomic toggle off disables macro and releases held keys immediately.
                self.assertFalse(loop.toggle_macro())
                self.assertFalse(macro.enabled)
                self.assertEqual(len(ctrl._held_keys), 0)
            finally:
                loop.stop()


if __name__ == "__main__":
    unittest.main()
