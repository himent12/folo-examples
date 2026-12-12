"""Deterministic pixel and temporal tests for the quest tracker."""

from __future__ import annotations

import unittest

import live_poe2_quest as qm
import live_poe2_vision_ui as ui
import numpy as np
from PIL import Image


def _make_gameplay_frame(
    w: int = 640, h: int = 360, *, low_hp: bool = False, streamer_box: bool = False
) -> np.ndarray:
    """Synthesize a clean dark-blue PoE2 gameplay frame with life/mana orbs."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Cool blue-grey playfield (lum ~ 35)
    img[:, :, 0] = 28
    img[:, :, 1] = 34
    img[:, :, 2] = 48
    # Red life orb bottom-left
    if low_hp:
        img[int(h * 0.90) : int(h * 0.96), int(w * 0.04) : int(w * 0.11)] = (170, 20, 20)
    else:
        img[int(h * 0.83) : int(h * 0.96), int(w * 0.04) : int(w * 0.11)] = (180, 25, 25)
    # Blue mana orb bottom-right (or flat streamer box)
    if streamer_box:
        img[int(h * 0.68) : h, int(w * 0.83) : w] = (16, 16, 16)
    else:
        img[int(h * 0.83) : int(h * 0.96), int(w * 0.89) : int(w * 0.96)] = (25, 50, 185)
    return img


def _draw_quest_tracker(img: np.ndarray, *, variant: int = 0) -> None:
    """Draw a gold quest header + divider and white objective text lines."""
    h, w = img.shape[:2]
    # Gold header + horizontal rule
    img[int(h * 0.275) : int(h * 0.295), int(w * 0.87) : int(w * 0.96)] = (190, 165, 95)
    img[int(h * 0.298) : int(h * 0.301), int(w * 0.84) : int(w * 0.965)] = (170, 145, 85)
    # White objective line 1 (two distinct horizontal ink patterns)
    y1a, y1b = int(h * 0.306), int(h * 0.322)
    if variant == 0:
        img[y1a:y1b, int(w * 0.77) : int(w * 0.85)] = (220, 220, 220)
        img[y1a:y1b, int(w * 0.88) : int(w * 0.96)] = (220, 220, 220)
        img[int(h * 0.330) : int(h * 0.345), int(w * 0.84) : int(w * 0.96)] = (220, 220, 220)
    else:
        img[y1a:y1b, int(w * 0.82) : int(w * 0.91)] = (220, 220, 220)
        img[y1a:y1b, int(w * 0.93) : int(w * 0.965)] = (220, 220, 220)
        img[int(h * 0.330) : int(h * 0.345), int(w * 0.93) : int(w * 0.965)] = (220, 220, 220)


def _draw_boss_bar(img: np.ndarray, hp: float = 0.80, *, mk_layout: bool = True) -> None:
    h, w = img.shape[:2]
    if mk_layout:
        by0, by1, bx0, bx1, cy0, cy1 = 0.033, 0.046, 0.290, 0.710, 0.004, 0.028
    else:
        by0, by1, bx0, bx1, cy0, cy1 = 0.056, 0.070, 0.312, 0.688, 0.018, 0.045
    img[int(h * cy0) : int(h * cy1), int(w * 0.44) : int(w * 0.56)] = (175, 135, 65)
    x0, x1 = int(w * bx0), int(w * bx1)
    fill_x = x0 + int((x1 - x0) * max(0.0, min(1.0, hp)))
    img[int(h * by0) : int(h * by1), x0:x1] = (15, 10, 10)
    img[int(h * by0) : int(h * by1), x0:fill_x] = (165, 28, 28)
    # Metallic top and bottom rails distinguish the ornate frame even at zero HP.
    for y in (0.025, 0.058) if mk_layout else (0.045, 0.08):
        img[int(h * y) : int(h * y) + 2, x0:x1] = (120, 118, 112)


def _draw_minimap_entrance(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    # Dense neutral-white horizontal label pill in upper-left of corner minimap
    img[int(h * 0.080) : int(h * 0.092), int(w * 0.835) : int(w * 0.905)] = (210, 210, 210)


def _draw_beacon(img: np.ndarray, *, strong_npc: bool = True) -> None:
    h, w = img.shape[:2]
    cx = int(w * 0.50)
    # Upward golden light column
    img[int(h * 0.08) : int(h * 0.24), cx - 6 : cx + 7] = (130, 105, 50)
    if strong_npc:
        # Tall bright `!` core (~5% height), clean ground below
        img[int(h * 0.22) : int(h * 0.27), cx - 2 : cx + 3] = (250, 230, 150)
    else:
        # Compact chest `!` (~2.8% height, aspect >= 2.0) + dark ground label plate immediately below
        img[int(h * 0.24) : int(h * 0.268), cx - 1 : cx + 3] = (250, 230, 150)
        img[int(h * 0.28) : int(h * 0.34), cx - 25 : cx + 26] = (8, 8, 8)


class TestCheckpointMap(unittest.TestCase):
    def test_boss_health_spanning_button_is_not_a_travel_map(self) -> None:
        for w in (512, 640, 960, 1280, 1920, 2560):
            for hp in (0.80, 0.85, 1.0):
                frame = _make_gameplay_frame(w, w * 9 // 16)
                _draw_boss_bar(frame, hp)
                for view in (frame, qm._compact(frame), ui._downsample_rgb(frame, 200, 112)):
                    self.assertFalse(ui.checkpoint_map_open(view), (w, hp, view.shape))

    def test_checkpoint_map_interrupts_even_when_both_orbs_stay_live(self) -> None:
        for w in (512, 960, 1280, 1920, 2560):
            h = w * 9 // 16
            frame = _make_gameplay_frame(w, h)
            # Uniform gray on the right would independently flag a side panel.
            terrain = frame[int(h * 0.18) : int(h * 0.78), int(w * 0.58) : int(w * 0.96)]
            terrain[:] = np.random.default_rng(w).integers(0, 85, size=terrain.shape, dtype=np.uint8)
            terrain[:, :, 2] += 45
            title = frame[int(h * 0.014) : int(h * 0.041), int(w * 0.44) : int(w * 0.56)]
            title[:] = (226, 177, 112)
            self.assertIsNone(qm.scan_stop_cue(frame))
            self.assertFalse(ui.scan_poe2_safety_fast(frame)[2])
            frame[int(h * 0.018) : int(h * 0.038), int(w * 0.627) : int(w * 0.640)] = (140, 38, 21)
            self.assertTrue(ui.scan_poe2_safety_fast(frame)[2])
            self.assertTrue(ui.scan_poe2_ui_frame(frame).menu_open)
            self.assertEqual(qm.scan_stop_cue(frame), "checkpoint_map")
            self.assertEqual(qm.scan_quest_frame(frame).stop_cue, "checkpoint_map")
            title[:] = (28, 35, 51)
            self.assertIsNone(qm.scan_stop_cue(frame))


class TestLivePoe2QuestSynthetic(unittest.TestCase):
    """Fast CPU-only unit tests requiring zero external files."""

    def test_invalid_and_format_variants(self) -> None:
        self.assertFalse(qm.scan_quest_frame(np.zeros((50, 50, 3), dtype=np.uint8)).valid)
        self.assertFalse(qm.scan_quest_frame(np.zeros((200, 300), dtype=np.uint8)).valid)
        # Float32 [0,1], RGBA, and PIL.Image all produce identical stop-cue classification
        base = _make_gameplay_frame()
        rgba = np.concatenate([base, np.full((*base.shape[:2], 1), 255, dtype=np.uint8)], axis=2)
        flt = base.astype(np.float32) / 255.0
        pil = Image.fromarray(base)
        for inp in (base, rgba, flt, pil):
            sc = qm.scan_quest_frame(inp)
            self.assertTrue(sc.valid)
            self.assertIsNone(sc.stop_cue)
            self.assertIsNone(qm.scan_stop_cue(inp))

    def test_signature_cosine_distance(self) -> None:
        a = (1.0, 0.0, 2.0, 0.0)
        b = (0.0, 1.0, 0.0, 2.0)
        self.assertAlmostEqual(qm.signature_cosine_distance(a, a), 0.0, places=5)
        self.assertAlmostEqual(qm.signature_cosine_distance(a, b), 1.0, places=5)
        self.assertEqual(qm.signature_cosine_distance((), a), 1.0)
        self.assertEqual(qm.signature_cosine_distance((1.0,), a), 1.0)

    def test_stop_cues_synthetic(self) -> None:
        h, w = 360, 640
        # 1. Fade black
        self.assertEqual(qm.scan_stop_cue(np.zeros((h, w, 3), dtype=np.uint8)), "fade_black")
        # 2. Non-game bright screen
        bright = np.full((h, w, 3), 120, dtype=np.uint8)
        self.assertEqual(qm.scan_stop_cue(bright), "non_game")
        # 3. Skill tree (dark starfield + dark warm-accented top bar, no orbs)
        tree = np.full((h, w, 3), 18, dtype=np.uint8)
        tree[4:12, int(w * 0.42) : int(w * 0.56)] = (110, 88, 45)
        self.assertEqual(qm.scan_stop_cue(tree), "skill_tree")
        # 4. Controller side panel (life orb + textured right panel occluding mana orb)
        sp_pad = _make_gameplay_frame()
        rng = np.random.default_rng(7)
        sp_pad[int(h * 0.02) : h, int(w * 0.65) : w] = rng.integers(
            5, 45, size=(h - int(h * 0.02), w - int(w * 0.65), 3), dtype=np.uint8
        )
        self.assertEqual(qm.scan_stop_cue(sp_pad), "side_panel")
        # 5. Streamer black box over mana orb during gameplay -> NOT a side panel!
        self.assertIsNone(qm.scan_stop_cue(_make_gameplay_frame(streamer_box=True)))
        # 6. Low-HP life orb + streamer black box -> STILL gameplay!
        self.assertIsNone(qm.scan_stop_cue(_make_gameplay_frame(low_hp=True, streamer_box=True)))
        # 7. M+K side panel with streamer box -> detected via warm dark right panel body!
        sp_mk = _make_gameplay_frame(streamer_box=True)
        sp_mk[int(h * 0.20) : int(h * 0.66), int(w * 0.66) : int(w * 0.99)] = (18, 15, 10)
        sp_mk[int(h * 0.22) : int(h * 0.64) : 4, int(w * 0.68) : int(w * 0.97)] = (80, 65, 40)
        self.assertEqual(qm.scan_stop_cue(sp_mk), "side_panel")
        # 8. Pause menu (`GAME PAUSED` centered gold-ruled stack)
        pause = _make_gameplay_frame()
        pause[int(h * 0.22) : int(h * 0.61), int(w * 0.42) : int(w * 0.58)] = (25, 20, 12)
        for ry in range(int(h * 0.25), int(h * 0.58), 16):
            pause[ry : ry + 2, int(w * 0.425) : int(w * 0.575)] = (130, 105, 55)
        self.assertEqual(qm.scan_stop_cue(pause), "pause_menu")
        # A bright level-up burst has broad horizontal gold bands too, but
        # even the gaps are lit, with no dark button backgrounds.
        burst = pause.copy()
        center = burst[int(h * 0.22) : int(h * 0.61), int(w * 0.42) : int(w * 0.58)]
        center[center[:, :, 0] == 25] = (81, 76, 70)
        self.assertIsNone(qm.scan_stop_cue(burst))
        # 9. NPC dialog box
        dlg = _make_gameplay_frame()
        dlg[int(h * 0.635) : int(h * 0.775), int(w * 0.35) : int(w * 0.65)] = (15, 15, 16)
        dlg[int(h * 0.68) : int(h * 0.70), int(w * 0.42) : int(w * 0.58)] = (210, 210, 210)
        dlg[int(h * 0.630) : int(h * 0.634), int(w * 0.35) : int(w * 0.65)] = (120, 95, 50)
        dlg[int(h * 0.780) : int(h * 0.785), int(w * 0.35) : int(w * 0.65)] = (120, 95, 50)
        self.assertEqual(qm.scan_stop_cue(dlg), "npc_dialog")

    def test_reliable_vs_tentative_no_transient_progression(self) -> None:
        obs = qm.QuestObserver(confirm_frames=2)
        base = _make_gameplay_frame()
        _draw_quest_tracker(base, variant=0)

        # Frame 0: quest appears (also verifies precomputed QuestScan passthrough)
        st0 = obs.update(qm.scan_quest_frame(base))
        self.assertEqual(st0.stage, "quest_active")
        self.assertIn("quest_tracker", st0.reliable)

        # Frame 1: single-frame transient boss + quest change + entrance + beacon -> ALL tentative, NO progression!
        glitch = _make_gameplay_frame()
        _draw_quest_tracker(glitch, variant=1)
        _draw_boss_bar(glitch, 0.85, mk_layout=True)
        _draw_minimap_entrance(glitch)
        _draw_beacon(glitch, strong_npc=True)
        st1 = obs.update(glitch)
        self.assertEqual(st1.stage, "quest_active")
        self.assertIsNone(st1.boss_hp)
        self.assertIsNone(st1.entrance_dir)
        self.assertIsNone(st1.npc_beacon_interact_xy)
        self.assertEqual(st1.events, ())
        for k in ("quest_text_change", "boss_bar", "minimap_entrance", "npc_beacon"):
            self.assertIn(k, st1.tentative)

        # Frame 2: back to base -> transient cues never advanced progression!
        st2 = obs.update(base)
        self.assertEqual(st2.stage, "quest_active")
        self.assertEqual(st2.events, ())

        # Frames 3-4: persistent cues (2 consecutive frames) -> promoted to `reliable`!
        st3 = obs.update(glitch)
        self.assertEqual(st3.events, ())
        st4 = obs.update(glitch)
        self.assertEqual(st4.stage, "boss_encounter")
        self.assertIsNotNone(st4.boss_hp)
        self.assertGreater(st4.boss_hp, 0.75)
        self.assertIsNotNone(st4.entrance_dir)
        self.assertIsNotNone(st4.npc_beacon_interact_xy)
        ev_kinds = {e.kind for e in st4.events}
        self.assertTrue(
            {"quest_text_changed", "boss_started", "minimap_entrance_spotted", "npc_beacon_spotted"} <= ev_kinds
        )

        # Opening a skill tree during boss fight emits stop_entered and preserves boss_encounter stage!
        tree = np.full((360, 640, 3), 18, dtype=np.uint8)
        tree[4:12, 268:358] = (110, 88, 45)
        st5 = obs.update(tree)
        self.assertEqual(st5.stop_cue, "skill_tree")
        self.assertEqual(st5.stage, "boss_encounter")
        self.assertIn("stop:skill_tree", st5.reliable)
        self.assertEqual([e.kind for e in st5.events], ["stop_entered"])

    def test_chest_beacon_stays_tentative(self) -> None:
        obs = qm.QuestObserver(confirm_frames=2)
        chest = _make_gameplay_frame()
        _draw_beacon(chest, strong_npc=False)
        for _ in range(4):
            st = obs.update(chest)
            self.assertIsNone(st.npc_beacon_interact_xy)
            self.assertNotIn("npc_beacon", st.reliable)
            self.assertIn("interactable_beacon", st.tentative)
