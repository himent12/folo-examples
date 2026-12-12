"""Small deterministic CPU-only synthetic unit tests for live_poe2_zone.py."""

from __future__ import annotations

import dataclasses
import unittest

import numpy as np
from live_poe2_zone import ZoneCue, scan_zone


def _make_mk_frame(
    w: int = 1280,
    h: int = 720,
    *,
    zone: str = "combat",
    overlay: bool = True,
    skills: str | None = None,
    right_panel: bool = False,
    orb_fill: float = 1.0,
    green_cursor: bool = False,
) -> np.ndarray:
    img = np.full((h, w, 3), (22, 26, 32), dtype=np.uint8)
    if orb_fill > 0.0:
        y0 = int((0.975 - 0.14 * orb_fill) * h)
        img[y0 : int(0.975 * h), int(0.035 * w) : int(0.110 * w)] = (172, 24, 28)
    # Bottom-left M+K stone menu bezel (survives 0-HP / CI builds).
    by0, by1, bx0, bx1 = int(0.898 * h), int(0.942 * h), int(0.200 * w), int(0.270 * w)
    img[by0:by1, bx0:bx1] = (44, 42, 38)
    for row in range(by0 + 2, by1 - 2, max(2, h // 180)):
        img[row : row + 2, bx0 + 4 : bx1 - 4 : 4] = (142, 138, 128)
    if right_panel:
        img[int(0.02 * h) : int(0.95 * h), int(0.625 * w) : w] = (28, 26, 24)
        img[int(0.15 * h) : int(0.82 * h), int(0.622 * w) : int(0.627 * w)] = (8, 8, 8)
        img[int(0.044 * h) : int(0.062 * h), int(0.975 * w) : int(0.988 * w)] = (170, 35, 35)
    # Bottom-right M+K skill bar top metallic rim + slots.
    ry = int(0.886 * h)
    img[ry - 2 : ry, int(0.720 * w) : int(0.830 * w)] = (112, 108, 96)
    img[ry : int(0.995 * h), int(0.720 * w) : int(0.830 * w)] = (14, 14, 16)
    sm = skills if skills is not None else zone
    s1 = (int(0.893 * h), int(0.935 * h), int(0.781 * w), int(0.808 * w))
    s2 = (int(0.952 * h), int(0.995 * h), int(0.752 * w), int(0.778 * w))
    if sm == "combat":
        y0, y1, x0, x1 = s1
        img[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2] = (35, 60, 205)
        img[y0 + 4 : y1 - 4, (x0 + x1) // 2 - 2 : (x0 + x1) // 2 + 2] = (210, 225, 255)
        y0, y1, x0, x1 = s2
        img[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2] = (210, 95, 20)
        img[y0 + 4 : y1 - 4, x0 + 4 : x1 - 4 : 3] = (245, 195, 45)
    elif sm == "town":
        for y0, y1, x0, x1 in (s1, s2):
            img[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2] = (72, 72, 72)
            img[y0 + 4 : y1 - 4, x0 + 4 : x1 - 4 : 3] = (148, 148, 148)
    if green_cursor:
        y0, y1, x0, x1 = s1
        img[y0 + 2 : y0 + 10, x0 + 2 : x0 + 10] = (120, 240, 35)
    if overlay:
        _draw_zone_header(img, mode=zone, amber=True, right_panel=right_panel)
    return img


def _make_ctl_frame(
    w: int = 1280,
    h: int = 720,
    *,
    zone: str = "combat",
    overlay: bool = False,
    skills: str | None = None,
    right_panel: bool = False,
    hide_bar: bool = False,
) -> np.ndarray:
    img = np.full((h, w, 3), (20, 24, 30), dtype=np.uint8)
    img[int(0.835 * h) : int(0.975 * h), int(0.035 * w) : int(0.110 * w)] = (172, 24, 28)
    if right_panel:
        # Controller right-side panel covers mana orb and top-right header with gold trim.
        img[int(0.01 * h) : h, int(0.65 * w) : w] = (24, 22, 18)
        _draw_zone_header(img, mode="town", amber=True, right_panel=False)
    else:
        img[int(0.835 * h) : int(0.975 * h), int(0.890 * w) : int(0.965 * w)] = (25, 65, 195)
    if not hide_bar:
        ry = int(0.896 * h)
        img[ry - 2 : ry, int(0.320 * w) : int(0.680 * w)] = (118, 108, 86)
        img[ry : int(0.970 * h), int(0.320 * w) : int(0.680 * w)] = (16, 15, 14)
        # Flasks in center (stay colored even in town!).
        img[int(0.912 * h) : int(0.950 * h), int(0.445 * w) : int(0.468 * w)] = (185, 25, 25)
        img[int(0.912 * h) : int(0.950 * h), int(0.470 * w) : int(0.495 * w)] = (30, 85, 210)
        sm = skills if skills is not None else zone
        for x0, x1 in ((0.588, 0.613), (0.623, 0.648)):
            y0, y1, ix0, ix1 = int(0.912 * h), int(0.950 * h), int(x0 * w), int(x1 * w)
            if sm == "combat":
                img[y0 + 2 : y1 - 2, ix0 + 2 : ix1 - 2] = (185, 130, 35)
                img[y0 + 4 : y1 - 4, ix0 + 4 : ix1 - 4 : 3] = (235, 210, 110)
            elif sm == "town":
                img[y0 + 2 : y1 - 2, ix0 + 2 : ix1 - 2] = (70, 70, 70)
                img[y0 + 4 : y1 - 4, ix0 + 4 : ix1 - 4 : 3] = (145, 145, 145)
    if overlay and not right_panel:
        _draw_zone_header(img, mode=zone, amber=False, right_panel=False)
    return img


def _draw_zone_header(img: np.ndarray, *, mode: str, amber: bool, right_panel: bool) -> None:
    h, w = img.shape[:2]
    scale = h / 720.0
    x0, x1 = (int(0.485 * w), int(0.615 * w)) if right_panel else (int(0.860 * w), int(0.990 * w))
    n_lines = 5 if mode == "combat" else 3
    color = (142, 98, 42) if amber else (112, 114, 102)
    start_y = int((0.032 if amber else 0.050) * h)
    step = max(8, round(17 * scale))
    lh = max(4, round(7 * scale))
    dx_step = max(3, round(4 * scale))
    for i in range(n_lines):
        ly = start_y + i * step
        for x in range(x0, x1, dx_step):
            img[ly : ly + lh, x : x + max(1, dx_step // 2)] = color


def _draw_boss_bar(img: np.ndarray, hp: float, *, mk: bool = True) -> None:
    h, w = img.shape[:2]
    if mk:
        cy0, cy1, ty, by0, by1, dy, bx0, bx1 = 0.004, 0.022, 0.025, 0.032, 0.054, 0.058, 0.295, 0.705
    else:
        cy0, cy1, ty, by0, by1, dy, bx0, bx1 = 0.017, 0.043, 0.045, 0.052, 0.074, 0.080, 0.312, 0.688
    img[int(cy0 * h) : int(cy1 * h), int(0.42 * w) : int(0.58 * w) : 2] = (155, 120, 52)
    x0, x1 = int(bx0 * w), int(bx1 * w)
    ity, idy = int(ty * h), int(dy * h)
    img[ity - 1 : ity + 1, x0:x1] = (120, 118, 112)
    img[int(by0 * h) : int(by1 * h), x0:x1] = (8, 6, 8)
    img[idy : idy + 2, x0:x1] = (90, 88, 84)
    fill_x = x0 + round((x1 - x0) * max(0.0, min(1.0, hp)))
    if fill_x > x0:
        img[int(by0 * h) : int(by1 * h), x0:fill_x] = (145, 20, 24)


def _draw_normal_enemy_bar(img: np.ndarray, *, mk: bool = True) -> None:
    h, w = img.shape[:2]
    by0, by1, bx0, bx1 = (0.032, 0.050, 0.405, 0.595) if mk else (0.052, 0.072, 0.420, 0.580)
    img[int(by0 * h) : int(by1 * h), int(bx0 * w) : int(bx1 * w)] = (155, 22, 26)


def _make_loading_frame(w: int = 1280, h: int = 720, *, with_gears: bool = True) -> np.ndarray:
    img = np.full((h, w, 3), (18, 22, 30), dtype=np.uint8)
    img[int(0.80 * h) : int(0.86 * h), int(0.31 * w) : int(0.69 * w)] = (10, 10, 12)
    img[int(0.82 * h) : int(0.845 * h), int(0.41 * w) : int(0.59 * w) : 3] = (178, 140, 72)
    if with_gears:
        img[int(0.91 * h) : int(0.98 * h), int(0.46 * w) : int(0.54 * w) : 3] = (132, 100, 52)
    return img


class TestLivePoe2Zone(unittest.TestCase):
    def test_contract_determinism_and_invalid_inputs(self) -> None:
        self.assertTrue(dataclasses.is_dataclass(ZoneCue))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ZoneCue().loading = True  # type: ignore[misc]
        for bad in (
            np.zeros((80, 100, 3), dtype=np.uint8),
            np.zeros((720, 1280), dtype=np.uint8),
            np.zeros((720, 1280, 3), dtype=np.float32),
        ):
            self.assertEqual(scan_zone(bad), ZoneCue(None, False, "unknown"))
        f = _make_mk_frame(zone="combat")
        snap = f.copy()
        self.assertEqual(scan_zone(f), scan_zone(f))
        np.testing.assert_array_equal(f, snap)

    def test_mk_and_controller_zones_overlay_on_and_off(self) -> None:
        self.assertEqual(scan_zone(_make_mk_frame(zone="combat", overlay=True)), ZoneCue(None, False, "combat"))
        self.assertEqual(
            scan_zone(_make_mk_frame(zone="combat", overlay=False)), ZoneCue(None, False, "combat")
        )
        self.assertEqual(scan_zone(_make_mk_frame(zone="town", overlay=True)), ZoneCue(None, False, "town"))
        self.assertEqual(scan_zone(_make_mk_frame(zone="town", overlay=False)), ZoneCue(None, False, "town"))
        self.assertEqual(
            scan_zone(_make_mk_frame(zone="town", overlay=True, right_panel=True, green_cursor=True)),
            ZoneCue(None, False, "town"),
        )
        # CI / 0% red life orb stays live combat, never loading.
        self.assertEqual(scan_zone(_make_mk_frame(zone="combat", orb_fill=0.0)), ZoneCue(None, False, "combat"))
        # Empty skills + overlay OFF -> unknown (no false town!).
        self.assertEqual(
            scan_zone(_make_mk_frame(zone="town", overlay=False, skills="empty")),
            ZoneCue(None, False, "unknown"),
        )

        # Controller HUD: overlay OFF and ON (ivory 5-line combat, 3-line town), side panel, hidden bar.
        self.assertEqual(
            scan_zone(_make_ctl_frame(zone="combat", overlay=False)), ZoneCue(None, False, "combat")
        )
        self.assertEqual(
            scan_zone(_make_ctl_frame(zone="combat", overlay=True)), ZoneCue(None, False, "combat")
        )
        self.assertEqual(scan_zone(_make_ctl_frame(zone="town", overlay=True)), ZoneCue(None, False, "town"))
        self.assertEqual(scan_zone(_make_ctl_frame(zone="town", overlay=False)), ZoneCue(None, False, "town"))
        self.assertEqual(
            scan_zone(_make_ctl_frame(zone="combat", right_panel=True)), ZoneCue(None, False, "combat")
        )
        # Hidden bar (Skill Bind Screen) -> unknown, never false town!
        self.assertEqual(
            scan_zone(_make_ctl_frame(zone="combat", hide_bar=True)), ZoneCue(None, False, "unknown")
        )
        self.assertEqual(
            scan_zone(_make_ctl_frame(zone="town", overlay=False, skills="empty")),
            ZoneCue(None, False, "unknown"),
        )

    def test_loading_vs_non_game_fade_and_skill_tree(self) -> None:
        self.assertEqual(scan_zone(_make_loading_frame()), ZoneCue(None, True, "unknown"))
        self.assertEqual(scan_zone(np.zeros((720, 1280, 3), dtype=np.uint8)), ZoneCue(None, False, "unknown"))
        self.assertEqual(
            scan_zone(np.full((720, 1280, 3), 130, dtype=np.uint8)), ZoneCue(None, False, "unknown")
        )
        tree = np.full((720, 1280, 3), 18, dtype=np.uint8)
        tree[8:24, 520:740] = (120, 95, 50)
        self.assertEqual(scan_zone(tree), ZoneCue(None, False, "unknown"))

    def test_boss_hp_down_to_zero_and_normal_enemy_rejection(self) -> None:
        for mk, fn in ((True, _make_mk_frame), (False, _make_ctl_frame)):
            for hp in (0.0, 0.015, 0.25, 0.80):
                f = fn(zone="combat")
                _draw_boss_bar(f, hp, mk=mk)
                cue = scan_zone(f)
                self.assertIsNotNone(cue.boss_hp, msg=f"Missed boss mk={mk} hp={hp}")
                assert cue.boss_hp is not None
                self.assertAlmostEqual(cue.boss_hp, hp, delta=0.04, msg=f"Bad hp mk={mk} target={hp}")
            # Normal narrow enemy bar must be rejected even with a gold crown painted above it.
            ne = fn(zone="combat")
            _draw_normal_enemy_bar(ne, mk=mk)
            ne[4:18, 540:740:2] = (155, 120, 52)
            self.assertIsNone(scan_zone(ne).boss_hp, msg=f"False boss on normal enemy mk={mk}")

    def test_controller_combat_survives_a_bright_lower_right_plate(self):
        f = _make_ctl_frame(zone="combat")
        f[619:621, 955:1120] = 242
        f[638:657, 1026:1048:2] = 155
        self.assertEqual(scan_zone(f).zone, "combat")

    def test_boss_hp_falls_back_when_layout_misclassified(self) -> None:
        # Compact MK boss bar with a bottom-center toast banner spoofing ctl layout.
        for hp in (0.0, 0.32, 0.405, 0.52, 0.59, 0.97):
            f = _make_mk_frame(overlay=False)
            f[619:621, 955:1120] = 156
            f[635:638, 420:820] = (235, 225, 195)
            f[638:690, 420:820] = (10, 10, 12)
            f[:9, 570:708] = (142, 115, 48)
            f[10:12, 397:883] = (118, 120, 118)
            f[15:33, 397:883] = (8, 7, 8)
            f[15:33, 397 : 397 + round(hp * 486)] = (121, 22, 34)
            f[34:36, 397:883] = (90, 88, 84)
            # Gold name printed across the center of the life bar.
            f[19:28, 584:696:3] = (230, 128, 66)
            cue = scan_zone(f)
            self.assertEqual(cue.zone, "combat")
            self.assertIsNotNone(cue.boss_hp)
            assert cue.boss_hp is not None
            self.assertAlmostEqual(cue.boss_hp, hp, delta=0.02)
            self.assertAlmostEqual(scan_zone(f[::2, ::2]).boss_hp, hp, delta=0.025)
        # Standard MK boss bar with bottom-center banner forcing ctl layout.
        mk_banner = _make_mk_frame(zone="combat")
        _draw_boss_bar(mk_banner, 0.65, mk=True)
        mk_banner[635:638, 420:820] = (235, 225, 195)
        mk_banner[638:690, 420:820] = (10, 10, 12)
        cue = scan_zone(mk_banner)
        self.assertEqual(cue.zone, "combat")
        self.assertIsNotNone(cue.boss_hp)
        assert cue.boss_hp is not None
        self.assertAlmostEqual(cue.boss_hp, 0.65, delta=0.04)
        # Controller boss bar with bright bottom-right edge forcing mk layout.
        ctl_spoof = _make_ctl_frame(zone="combat")
        _draw_boss_bar(ctl_spoof, 0.45, mk=False)
        ctl_spoof[634:637, 925:1055] = (240, 235, 225)
        ctl_spoof[637:685, 925:1055] = (8, 8, 10)
        cue = scan_zone(ctl_spoof)
        self.assertEqual(cue.zone, "combat")
        self.assertIsNotNone(cue.boss_hp)
        assert cue.boss_hp is not None
        self.assertAlmostEqual(cue.boss_hp, 0.45, delta=0.04)
        # Normal enemy + gold crown + bottom-center banner must stay rejected.
        ne = _make_mk_frame(zone="combat")
        _draw_normal_enemy_bar(ne, mk=True)
        ne[4:18, 540:740:2] = (155, 120, 52)
        ne[635:638, 420:820] = (235, 225, 195)
        ne[638:690, 420:820] = (10, 10, 12)
        self.assertIsNone(scan_zone(ne).boss_hp)

    def test_multi_resolution(self) -> None:
        for w, h in ((512, 288), (960, 540), (1280, 720), (1920, 1080)):
            f = _make_mk_frame(w, h, zone="combat")
            _draw_boss_bar(f, 0.02, mk=True)
            cue = scan_zone(f)
            self.assertEqual(cue.zone, "combat")
            self.assertIsNotNone(cue.boss_hp)
            self.assertEqual(scan_zone(_make_ctl_frame(w, h, zone="combat", overlay=True)).zone, "combat")
            self.assertTrue(scan_zone(_make_loading_frame(w, h)).loading)


class AreaTransitionTests(unittest.TestCase):
    def test_completion_needs_miller_gate_loading_and_confirmed_town_in_order(self):
        from live_poe2_labels import WorldPlate
        from live_poe2_quest import QuestObserver, QuestScan

        boss = QuestScan(True, boss_hp=0.02, zone="combat")
        gate = QuestScan(True, plate=WorldPlate("encampment", (0.56, 0.28)), zone="combat")
        load = QuestScan(True, stop_cue="loading")
        town = QuestScan(True, zone="town")
        unknown = QuestScan(True)
        for prefix, complete in (
            ([boss] * 2 + [gate] * 2 + [load] * 2, True),
            ([boss] * 2 + [gate] * 2 + [load], False),
            ([gate] * 2 + [load] * 2, False),
            ([boss] * 2 + [load] * 2, False),
            ([boss] * 2 + [gate] * 2 + [boss] * 2 + [load] * 2, False),
            ([], False),
        ):
            q = QuestObserver()
            states = [
                q.update(scan, timestamp_s=t / 5) for t, scan in enumerate(prefix + [unknown, town, town, town])
            ]
            self.assertNotEqual(states[-2].stage, "riverbank_completed")
            self.assertEqual(states[-1].stop_cue, "town")
            self.assertEqual(states[-1].stage == "riverbank_completed", complete)
            events = [ev.kind for state in states for ev in state.events]
            self.assertEqual(events.count("riverbank_completed"), int(complete))
            for other in [unknown, boss, boss]:
                self.assertEqual(q.update(other).stop_cue, "town")

    def test_glitches_do_not_resume_inputs_after_loading_or_confirm_a_gate(self):
        from live_poe2_labels import WorldPlate
        from live_poe2_quest import QuestObserver, QuestScan

        q = QuestObserver()
        for _ in range(2):
            q.update(QuestScan(True, boss_hp=0.08))
        for t in (2.0, 2.1):
            q.update(QuestScan(True, plate=WorldPlate("encampment", (0.55, 0.28))), timestamp_s=t)
        for t in (35, 35.1):
            self.assertEqual(q.update(QuestScan(True, "loading"), timestamp_s=t).stop_cue, "loading")
        for z in ("unknown", "combat", "unknown", "town", "town"):
            self.assertEqual(q.update(QuestScan(True, zone=z)).stop_cue, "confirm_area")
        self.assertEqual(q.update(QuestScan()).stop_cue, "confirm_area")
        self.assertEqual(q.update(QuestScan(True, zone="town")).stop_cue, "confirm_area")
        for t in (36.0, 36.0, 36.0):
            self.assertEqual(q.update(QuestScan(True, zone="town"), timestamp_s=t).stop_cue, "confirm_area")
        q.update(QuestScan(True, zone="town"))
        self.assertEqual(q.update(QuestScan(True, zone="town")).stage, "town_arrived")

    def test_pending_area_releases_only_after_two_combat_frames(self):
        from live_poe2_quest import QuestObserver, QuestScan

        q = QuestObserver()
        q.update(QuestScan(True, "loading"))
        q.update(QuestScan(True, "loading"))
        self.assertEqual(q.update(QuestScan(True, zone="combat")).stop_cue, "confirm_area")
        self.assertIsNone(q.update(QuestScan(True, zone="combat")).stop_cue)

    def test_compact_boss_uses_upper_rails_including_during_lightning(self):
        for hp in (1.0, 0.905, 0.32, 0.0):
            f = _make_mk_frame(overlay=False)
            f[:9, 570:708] = (142, 115, 48)
            f[10:12, 397:883] = (118, 120, 118)
            f[15:33, 397:883] = (8, 7, 8)
            f[15:33, 397 : 397 + round(hp * 486)] = (121, 22, 34)
            f[34:36, 397:883] = (90, 88, 84)
            f[45:62, 631:649] = (142, 125, 230)
            self.assertAlmostEqual(scan_zone(f).boss_hp, hp, delta=0.02)

    def test_monk_icon_uses_compact_keyboard_layout(self):
        f = _make_mk_frame(zone="town", overlay=False, skills="empty")
        f[619:621, 955:1120] = 156
        f[637:661, 1024:1048] = (145, 166, 167)
        for j in range(22):
            f[638 + j, 1044 - j : 1047 - j] = 43
        self.assertEqual(scan_zone(f).zone, "combat")

    def test_confirmed_town_can_commit_ocr_without_resuming_inputs(self):
        for background in (False, True):
            with self.subTest(background=background):
                self._assert_town_ocr(background)

    def _assert_town_ocr(self, background):
        from unittest.mock import patch

        import live_poe2_campaign as camp
        from test_live_poe2_campaign import _FakeClock, _make_tel

        town = _make_mk_frame(zone="town", overlay=False)
        town[600:680, 1150:1225] = (24, 40, 172)
        clock = _FakeClock()
        brain = camp.CampaignMacroBrain(
            step_id="a1_riverbank", enable_ocr=True, starter_monk=True, clock=clock, scan_hz=10
        )
        old_gen = brain._scan_gen

        def tick(frame, header):
            clock.advance(0.2)
            with (
                patch.object(
                    camp,
                    "scan_poe2_ui_frame",
                    return_value=camp.UiFrameScan(zone_ocr=None if background else header),
                ),
                patch.object(brain, "_maybe_start_async_ocr"),
            ):
                pending = brain.prepare_scan(frame, async_ocr=background)
                if background:
                    brain._ocr_pending = (brain._scan_gen, header)
                out, save = brain.commit_scan_and_decide(pending, _make_tel())
            self.assertTrue(out["control"]["pause_inputs"], out["macro"])
            self.assertFalse(any(out["control"]["buttons"].values()))
            self.assertIsNone(brain._map_memory)
            return save

        for frame in [_make_loading_frame()] * 3 + [town] * 2:
            self.assertIsNone(tick(frame, "Clearfell Encampment"))
            self.assertEqual(brain._ocr_cand_hits, 0)
        self.assertGreater(brain._scan_gen, old_gen)
        for _ in range(2):
            self.assertIsNone(tick(town, "Clearfell"))
        self.assertEqual(brain.current_step.id, "a1_riverbank")
        self.assertIsNone(tick(town, "Clearfell Encampment"))
        if background:
            brain._ocr_pending = (old_gen, "Clearfell Encampment")
            self.assertIsNone(brain.commit_scan_and_decide(None, _make_tel())[1])
        saved = tick(town, "Clearfell Encampment")
        self.assertEqual(saved[1:], ("a1_town", ["a1_riverbank"]))
        self.assertEqual(brain.current_step.id, "a1_town")
        for clipped in ("Clearfell Encampment", "Clearfell", "Clearfell", "Clearfell"):
            self.assertIsNone(tick(town, clipped))
            self.assertEqual(brain.current_step.id, "a1_town")
        # A replay request can arrive before the player actually leaves town.
        self.assertEqual(brain.prev_step(persist=False).id, "a1_riverbank")
        self.assertTrue(brain.decide(_make_tel())["control"]["pause_inputs"])
        for frame in [town] * 5 + [_make_loading_frame()] * 3:
            self.assertIsNone(tick(frame, "Clearfell Encampment"))
        self.assertEqual(brain.current_step.id, "a1_riverbank")
        from live_poe2_quest import QuestScan

        def combat():
            pending = camp.PreparedScan(
                brain._scan_gen,
                camp.UiFrameScan(),
                clock.advance(0.15),
                gray=np.zeros((8, 8)),
                quest=QuestScan(True, zone="combat"),
            )
            return brain.commit_scan_and_decide(pending, _make_tel())[0]["macro"]["state"]

        self.assertEqual(combat(), "TRANSITION")
        brain.set_navigation_active(False, interrupted=True)
        brain.set_navigation_active(True)
        for quest in (None, QuestScan(True, zone="combat")):
            for scan in (camp.UiFrameScan(menu_open=True), camp.UiFrameScan(dialog_open=True)):
                self.assertEqual(combat(), "TRANSITION")
                panel = camp.PreparedScan(brain._scan_gen, scan, clock.advance(0.05), quest=quest)
                blocked = brain.commit_scan_and_decide(panel, _make_tel())[0]
                self.assertTrue(blocked["control"]["pause_inputs"])
        self.assertEqual(combat(), "TRANSITION")
        self.assertNotIn(combat(), ("TOWN", "TRANSITION"))

    def test_pending_transition_blocks_old_route_and_held_buttons(self):
        from live_poe2_campaign import CampaignMacroBrain
        from test_live_poe2_campaign import _FakeClock, _make_tel
        from test_live_poe2_riverbank import beach

        clock = _FakeClock()
        brain = CampaignMacroBrain(step_id="a1_riverbank", starter_monk=True, clock=clock)
        brain.apply(beach(), _make_tel())
        town = _make_mk_frame(zone="town", overlay=False)
        town[600:680, 1150:1225] = (24, 40, 172)
        # A solid dark right half is an open inventory to the generic UI check.
        town[130:560, 740:1230] = beach()[130:560, 740:1230]
        for frame in [_make_loading_frame()] * 3 + [beach()] + [town] * 4:
            clock.advance(0.15)
            out = brain.apply(frame, _make_tel())
            self.assertTrue(out["control"]["pause_inputs"], out["macro"])
            self.assertFalse(any(out["control"]["buttons"].values()))
            self.assertIsNone(brain._map_memory)
        self.assertEqual(out["macro"]["state"], "TOWN")
        self.assertEqual(out["macro"]["quest_stage"], "town_arrived")

        # No OCR. Loading another area, losing capture and resetting transient
        # state must not let either the macro or a raw model command resume.
        for frame in [_make_loading_frame()] * 3 + [beach()] * 4:
            clock.advance(0.15)
            out = brain.apply(frame, _make_tel())
            self.assertTrue(out["control"]["pause_inputs"])
            self.assertEqual(out["macro"]["state"], "TOWN")
        brain.set_navigation_active(False, interrupted=True)
        brain.reset_runtime()
        for enabled in (False, True):
            brain.set_enabled(enabled)
            out = brain.commit_scan_and_decide(None, _make_tel())[0]
            self.assertTrue(out["control"]["pause_inputs"])
            self.assertFalse(any(out["control"]["buttons"].values()))
        # With OCR off the step is already Riverbank. G still deliberately
        # requests a replay, even if the town is visible for several scans.
        self.assertEqual(brain.prev_step(persist=False).id, "a1_riverbank")
        self.assertTrue(brain.decide(_make_tel())["control"]["pause_inputs"])
        combat = _make_mk_frame(zone="combat", overlay=False)
        combat[600:680, 1150:1225] = (24, 40, 172)
        panel = combat.copy()
        combat[130:560, 740:1230] = beach()[130:560, 740:1230]
        for frame in [town] * 4 + [_make_loading_frame()] * 3 + [combat, panel, panel, combat]:
            clock.advance(0.15)
            out = brain.apply(frame, _make_tel())
            self.assertTrue(out["control"]["pause_inputs"])
            self.assertEqual(out["macro"]["state"], "TRANSITION")
        clock.advance(0.15)
        self.assertNotIn(brain.apply(combat, _make_tel())["macro"]["state"], ("TRANSITION", "TOWN"))
        self.assertEqual(brain.advance_step(persist=False).id, "a1_town")
        self.assertTrue(brain.decide(_make_tel())["control"]["pause_inputs"])
        self.assertEqual(brain.advance_step(persist=False).id, "a1_clearfell")
        self.assertNotEqual(brain.decide(_make_tel())["macro"]["state"], "TOWN")


if __name__ == "__main__":
    unittest.main(verbosity=2)
