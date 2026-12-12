"""Falling Thunder must have a confirmed slot, target, mana and useful direction."""

import unittest
from dataclasses import replace

import numpy as np
from live_poe2_campaign import CampaignMacroBrain
from live_poe2_control import _aligned_for_attack
from live_poe2_encounter import Encounter, Target, melee_command
from live_poe2_quest import scan_stop_cue
from live_poe2_survival import Survival
from live_poe2_thunder import Thunder, thunder_equipped
from PIL import Image
from test_live_poe2_campaign import _FakeClock, _make_tel
from test_live_poe2_riverbank import beach, with_bar


def pack():
    frame = with_bar(692, 274)
    frame[274:278, 748:796] = (148, 19, 35)
    tile = frame[637:665, 1092:1120]
    tile[:] = (35, 100, 200)
    tile[:16, 24:] = (10, 25, 50)
    tile[4:12, 12:20] = tile[8:16, 8:12] = tile[20:, :8] = (180, 210, 252)
    return frame


class ThunderTests(unittest.TestCase):
    def test_icon_shape_not_just_blue(self):
        for width in (960, 1280, 1920):
            self.assertTrue(
                thunder_equipped(np.asarray(Image.fromarray(pack()).resize((width, width * 9 // 16))))
            )
        self.assertFalse(thunder_equipped(beach()))
        frame = pack()
        frame[637:665, 1092:1120] = (38, 115, 233)
        self.assertFalse(thunder_equipped(frame))
        self.assertFalse(thunder_equipped(frame[:, :-150]))

    def test_duplicate_target_or_backwards_pack_is_not_a_cone(self):
        hero = (0.5, 0.46)
        first = Target((0.55, 0.45), "target outline", 0.96)
        scene = Encounter(1, np.zeros((1, 1)), (), first, 1, 16 / 9, thunder_frames=2)
        thunder = Thunder()
        for xy in [(0.56, 0.47), (0.42, 0.44), (0.72, 0.46), (0.555, 0.62)]:
            other = Target(xy, "FOLO", 0.8)
            self.assertIsNone(
                thunder.advance(replace(scene, pack=(first, other)), 1, hero, 1, boss=False, striking=True)
            )
        self.assertIsNone(thunder.advance(scene, 1, hero, 1, boss=True, striking=True))
        boss = replace(scene, boss_active=True, miller_xy=first.xy)
        self.assertIsNotNone(thunder.advance(boss, 1, hero, 1, boss=True, striking=True))

    def test_stale_or_unconfirmed_or_out_of_mana_keeps_basic_attack(self):
        first = Target((0.55, 0.45), "health bar", 0.92)
        scene = Encounter(1, np.zeros((1, 1)), (), first, 1, 16 / 9, thunder_frames=2)
        scene = replace(scene, boss_active=True, miller_xy=first.xy)
        for s in (
            replace(scene, miller_xy=None),
            replace(scene, miller_xy=(0.41, 0.45)),
            replace(scene, boss_flash=(0.5, 0.42)),
            replace(scene, dodge_prompt=True),
            replace(scene, thunder_frames=1),
            replace(scene, seen=0.8),
            replace(scene, last_kill=0.95),
            replace(scene, target=replace(first, source="FOLO")),
            replace(scene, time=0.6, seen=0.6),
        ):
            self.assertIsNone(Thunder().advance(s, 1, (0.5, 0.46), 1, boss=True, striking=True))
        for mana in (0.0, 0.30, float("nan"), 1.2):
            self.assertIsNone(Thunder().advance(scene, 1, (0.5, 0.46), mana, boss=True, striking=True))
        self.assertIsNone(Thunder().advance(scene, 1, (0.5, 0.46), 1, boss=True, striking=False))

    def test_confirm_slot_fire_once_then_finish_and_resume_primary(self):
        clock = _FakeClock()
        brain = CampaignMacroBrain(step_id="a1_riverbank", starter_monk=True, clock=clock)

        def active(dt, mana=0.9):
            clock.advance(dt)
            out = brain.apply(pack(), dict(_make_tel(), mana_pct=mana))
            self.assertEqual(out["macro"]["state"], "COMBAT")
            return [key for key, pressed in out["control"]["buttons"].items() if pressed]

        self.assertEqual(active(0.13), ["primary_attack"])
        self.assertEqual(active(0.13, 0.15), ["primary_attack"])
        self.assertEqual(active(0.13), ["secondary_skill"])
        self.assertEqual(active(0.06), ["secondary_skill"])
        self.assertEqual(active(0.09), [])
        for _ in range(5):
            self.assertEqual(active(0.13), [])
        self.assertEqual(active(0.13), ["primary_attack"])
        for _ in range(5):
            self.assertEqual(active(0.13), ["primary_attack"])
        self.assertEqual(active(0.13), ["secondary_skill"])

    def test_model_cast_requires_a_fresh_confirmed_miller_and_yields_to_warning(self):
        target = Target((0.615, 0.42), "FOLO", 0.88)
        scene = Encounter(
            1,
            np.zeros((1, 1)),
            (),
            target,
            1,
            16 / 9,
            thunder_frames=2,
            boss_active=True,
            miller_xy=target.xy,
            pack=(target,),
        )

        def cast(action, sample):
            return action.advance(
                sample, sample.time, (0.50, 0.46), 0.95, boss=True, striking=False, approaching=True
            )

        weak = replace(target, score=0.65)
        for changes in (
            {"pack": ()},
            {"target": weak, "pack": (weak,)},
            {"rigid": True},
            {"miller_xy": None},
            {"seen": 0.98},
            {"thunder_frames": 1},
        ):
            self.assertIsNone(cast(Thunder(), replace(scene, **changes)))
        for danger in ({"boss_flash": target.xy}, {"dodge_prompt": True}):
            action = Thunder()
            aim, pressed = cast(action, scene)
            self.assertTrue(pressed)
            self.assertAlmostEqual(aim[1], target.xy[1] + 0.018)
            self.assertIsNone(cast(action, replace(scene, time=1.09, seen=1.09, **danger)))
            self.assertIsNone(cast(action, replace(scene, time=1.2, seen=1.2)))
            self.assertIsNone(cast(action, replace(scene, time=4.80, seen=4.80)))
            self.assertIsNotNone(cast(action, replace(scene, time=4.90, seen=4.90)))

    def test_boss_reach_and_interrupts_are_specific_to_the_body(self):
        target = Target((0.595, 0.46), "target outline", 0.92)
        scene = Encounter(
            1, np.zeros((1, 1)), (), target, 1, 16 / 9, thunder_frames=2, boss_active=True, miller_xy=target.xy
        )
        hero = (0.5, 0.46)
        self.assertTrue(melee_command(scene, 1, hero, None)[3])
        self.assertFalse(melee_command(replace(scene, miller_xy=None), 1, hero, None)[3])
        self.assertFalse(melee_command(replace(scene, seen=0.92), 1, hero, None)[3])
        self.assertIsNone(Thunder().advance(scene, 1, hero, 1, boss=True, striking=True, safe_window=False))
        self.assertIsNone(
            Thunder().advance(
                replace(scene, miller_xy=(0.41, 0.44), pack=(target, replace(target, xy=(0.54, 0.46)))),
                1,
                hero,
                1,
                boss=True,
                striking=True,
            )
        )
        survival = Survival()
        survival.update(1, 1, scene, None, (0, 1))
        survival.update(1.04, 0.86, scene, None, (0, 1))
        self.assertFalse(survival.can_wind_up(1.3))
        self.assertTrue(survival.can_wind_up(1.5))

    def test_tracking_lag_can_swing_but_cannot_click_a_plate_or_reverse_aim(self):
        rect = (100, 20, 1601, 901)
        ctrl = {"cursor_mode": "melee_target", "hero_x": 0.5, "hero_y": 0.5}
        self.assertTrue(_aligned_for_attack(ctrl, rect, (972, 460), (1015, 470)))
        self.assertFalse(_aligned_for_attack(ctrl, rect, (920, 470), (973, 470)))
        self.assertFalse(_aligned_for_attack(ctrl, rect, (888, 480), (933, 490)))
        self.assertFalse(_aligned_for_attack(ctrl, rect, (932, 470), (916, 510)))
        self.assertFalse(_aligned_for_attack(ctrl, rect, (960, 470), (1020, 470)))
        self.assertFalse(
            _aligned_for_attack(dict(ctrl, cursor_mode="nav_plate"), rect, (1010, 470), (1015, 470))
        )

    def test_early_slam_needs_a_converging_pair_on_two_distinct_scans(self):
        def group(t, x):
            pair = Target((x, 0.415), "FOLO", 0.91), Target((x, 0.51), "FOLO", 0.9)
            return Encounter(t, np.zeros((1, 1)), (), pair[0], t, 16 / 9, thunder_frames=2, pack=pair)

        def try_pair(thunder, seen):
            return thunder.advance(
                seen, seen.time, (0.5, 0.46), 0.75, boss=False, striking=False, approaching=True
            )

        thunder = Thunder()
        for t in (1.0, 1.0, 1.15):
            self.assertIsNone(try_pair(thunder, group(t, 0.59)))
        aim, right = try_pair(thunder, group(1.3, 0.57))
        self.assertTrue(right)
        self.assertAlmostEqual(aim[0], 0.57)
        self.assertAlmostEqual(aim[1], 0.4625)
        scene = group(2.14, 0.57)
        for invalid in (
            replace(scene, pack=scene.pack[:1]),
            replace(scene, boss_active=True),
            replace(scene, rigid=True),
            replace(scene, last_kill=1.8),
            replace(scene, target=replace(scene.target, score=0.55)),
            group(2.14, 0.60),
        ):
            thunder = Thunder()
            self.assertIsNone(try_pair(thunder, group(2, 0.59)))
            self.assertIsNone(try_pair(thunder, invalid))

    def test_action_picker_ends_a_cast_immediately(self):
        clock = _FakeClock()
        brain = CampaignMacroBrain(step_id="a1_riverbank", starter_monk=True, clock=clock)
        tel = dict(_make_tel(), mana_pct=0.82)
        brain.apply(pack(), tel)
        clock.advance(0.13)
        self.assertTrue(brain.apply(pack(), tel)["control"]["buttons"]["secondary_skill"])
        a = pack()
        a[442:626, 1022:1190] = (19, 18, 16)
        for y in [450, 506, 568]:
            a[y : y + 5, 1086:1128] = (165, 139, 75)
        self.assertEqual(scan_stop_cue(a), "skill_picker")
        torch = a.copy()
        for y in [450, 506, 568]:
            torch[y : y + 5, 1086:1128] = (119, 65, 39)
        self.assertIsNone(scan_stop_cue(torch))
        clock.advance(0.01)
        pause = brain.apply(a, tel)
        self.assertTrue(pause["control"]["pause_inputs"])
        self.assertFalse(any(pause["control"]["buttons"].values()))
        clock.advance(0.03)
        self.assertFalse(brain.apply(pack(), tel)["control"]["buttons"]["secondary_skill"])
