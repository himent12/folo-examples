"""Screen-only motion checks for stationary scenery, corpses and live re-entry."""

import unittest
from dataclasses import replace

import numpy as np
from live_poe2_encounter import Encounter, Target, melee_command
from live_poe2_rigidity import SceneHistory


class RigidityTests(unittest.TestCase):
    def setUp(self):
        self.pos = (0.55, 0.45)
        self.aspect = 16 / 9
        self.gray = np.random.default_rng(7).integers(12, 90, (180, 320), dtype=np.int16)

    def test_first_weak_box_in_nearby_motion_only_prompts_inspection(self):
        from unittest.mock import patch

        from live_poe2_encounter import observe

        rng = np.random.default_rng(51)

        def frame():
            return np.repeat(rng.integers(12, 90, (360, 640, 1), dtype=np.uint8), 3, axis=2)

        blank = observe(frame(), [], 0.0, None)
        weak = {"class_id": 1, "cx": 0.55, "cy": 0.45, "score": 0.34}
        with patch("live_poe2_encounter._motion", return_value=((0, 0), (self.pos,))):
            prop = observe(frame(), [weak], 0.14, blank)
            self.assertEqual(prop.target.source, "FOLO proposal")
            self.assertIsNone(melee_command(prop, prop.time, (0.5, 0.45), None))
            self.assertFalse(prop.pack)
            self.assertEqual(observe(frame(), [dict(weak, score=0.71)], 0.14, blank).target.source, "FOLO")
            self.assertEqual(observe(frame(), [weak], 0.14, blank, boss_active=True).target.source, "FOLO")
            self.assertEqual(observe(frame(), [weak], 0.44, prop).target.source, "FOLO proposal")

        # The same world location moved across the hero. A new prop at
        # the old screen position must not inherit its confirmation.
        new_pos = (0.45, 0.45)
        with patch("live_poe2_encounter._motion", return_value=((-0.10, 0), (new_pos, self.pos))):
            self.assertEqual(observe(frame(), [weak], 0.28, prop).target.source, "FOLO proposal")
            live = observe(frame(), [dict(weak, cx=new_pos[0])], 0.28, prop)
            self.assertEqual(live.target.source, "FOLO")
            self.assertTrue(melee_command(live, live.time, (0.5, 0.45), None)[3])

    def test_failed_hover_is_local_camera_relative_and_expires(self):
        history = SceneHistory().step(self.gray, 1, (0, 0), self.aspect, None, ()).inspected(self.pos)
        self.assertFalse(history.stationary(self.pos, self.aspect))
        step = (-0.045, 0.03)
        moved = (self.pos[0] + step[0], self.pos[1] + step[1])
        history = history.step(self.gray, 1.14, step, self.aspect, None, ()).inspected(moved)
        self.assertTrue(history.stationary(moved, self.aspect))
        self.assertFalse(history.stationary(self.pos, self.aspect))
        live = history.step(self.gray, 1.28, (0, 0), self.aspect, None, (moved,))
        self.assertFalse(live.stationary(moved, self.aspect))
        expired = history.step(self.gray, 7.2, (0, 0), self.aspect, None, ())
        self.assertFalse(expired.stationary(moved, self.aspect))
        # Discarding speculative scans cannot mutate the committed history.
        self.assertTrue(history.stationary(moved, self.aspect))

    def test_fallen_target_can_be_inspected_without_reversing_the_route(self):
        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 4, 0), 4, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        candidate = {"class_id": 1, "cx": 0.575, "cy": 0.45, "score": 0.96, "h": 0.12}
        previous = None
        for i in range(8):
            previous = observe(rgb, [candidate], i * 0.14, previous)
        self.assertEqual(previous.target.source, "FOLO proposal")
        self.assertFalse(previous.pack)
        self.assertIsNone(melee_command(previous, previous.time, (0.5, 0.45), None))
        other = dict(candidate, cx=0.40)
        current = observe(rgb, [candidate, other], 8 * 0.14, previous)
        self.assertEqual(current.target.xy, (0.40, 0.45))
        self.assertEqual(current.target.source, "FOLO")

    def test_rising_confidence_on_an_inspected_static_patch(self):
        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 4, 0), 4, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        candidate = {"class_id": 1, "cx": 0.575, "cy": 0.45, "score": 0.37, "h": 0.12}
        proposal = observe(rgb, [candidate], 0, None)
        self.assertEqual(proposal.target.source, "FOLO proposal")
        strong = dict(candidate, score=0.72)
        result = observe(rgb, [strong], 0.15, proposal)
        self.assertTrue(result.rigid)
        self.assertIsNone(melee_command(result, result.time, (0.5, 0.45), None))
        # A nearby living cue must win even during the initial single-baseline check.
        live = proposal.history.step(self.gray, 0.15, (0, 0), self.aspect, None, (proposal.target.xy,))
        self.assertFalse(live.rigid(proposal.target.xy, self.aspect, stale=False, inspected=True))

    def test_static_proposal_is_checked_before_player_occlusion(self):
        xy = (0.653, 0.45)
        history = SceneHistory()
        for i in range(4):
            history = history.step(self.gray, i * 0.14, (0, 0), self.aspect, None, ())
            history = history.inspect_approach([(0.82, 0.27, xy)] * 3, self.aspect, ())
            self.assertEqual(history.stationary(xy, self.aspect), i == 3)
        self.assertEqual(len(history.still), 2)
        drift = (-0.10, 0.0)
        at_player = (xy[0] + drift[0], xy[1])
        covered = np.roll(self.gray, -32, axis=1)
        covered[71:91, 170:184] = 255
        overlap = history.step(covered, 0.56, drift, self.aspect, None, ())
        self.assertTrue(overlap.stationary(at_player, self.aspect))
        self.assertFalse(overlap.stationary(xy, self.aspect))
        observed = overlap.step(covered, 0.70, (0, 0), self.aspect, None, (at_player,))
        self.assertFalse(observed.stationary(at_player, self.aspect))

    def test_independent_movement_releases_a_still_target(self):
        xy = (0.65, 0.45)
        boxes = [(0.79, 0.267, xy)]
        history = SceneHistory()
        for i in range(5):
            history = history.step(self.gray, i * 0.14, (0, 0), self.aspect, None, ())
            history = history.inspect_approach(boxes, self.aspect, (xy,))
        self.assertFalse(history.still)
        still = history.inspected(xy).step(self.gray, 0.70, (0, 0), self.aspect, None, ()).inspected(xy)
        self.assertTrue(still.stationary(xy, self.aspect))
        moving = self.gray.copy()
        moving[71:91, 201:215] = self.gray[101:121, 201:215]
        woke = still.step(moving, 0.84, (0, 0), self.aspect, None, ()).inspect_approach(boxes, self.aspect, ())
        self.assertFalse(woke.stationary(xy, self.aspect))
        self.assertTrue(still.stationary(xy, self.aspect))

    def test_raised_prop_allows_small_parallax_but_not_fresh_motion_or_hud_cues(self):
        a = SceneHistory().step(self.gray, 0, (0, 0), self.aspect, None, ())
        b = a.step(np.roll(self.gray, 1, axis=1), 0.14, (0, 0), self.aspect, None, ())
        self.assertFalse(b.static_contact(self.pos, self.aspect))
        c = b.step(np.roll(self.gray, 2, axis=1), 0.28, (0, 0), self.aspect, None, ())
        self.assertTrue(c.static_contact(self.pos, self.aspect))
        self.assertFalse(c.static_contact((0.0, 0.0), self.aspect))
        moving = b.step(np.roll(self.gray, 7, axis=1), 0.28, (0, 0), self.aspect, None, ())
        self.assertFalse(moving.static_contact(self.pos, self.aspect))
        live = b.step(np.roll(self.gray, 2, axis=1), 0.28, (0, 0), self.aspect, None, (self.pos,))
        self.assertFalse(live.static_contact(self.pos, self.aspect))

    def test_stale_box_cannot_start_attack_after_static_rejection(self):
        from unittest.mock import patch

        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 4, 0), 4, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        candidate = {"class_id": 1, "cx": self.pos[0], "cy": self.pos[1], "score": 0.95, "h": 0.12}
        with (
            patch.object(SceneHistory, "rigid", return_value=False),
            patch.object(SceneHistory, "static_contact", side_effect=[True, False]),
        ):
            rejected = observe(rgb, [candidate], 0, None)
            carried = observe(rgb, [], 0.10, rejected)
            fresh = observe(rgb, [candidate], 0.20, carried)
        self.assertTrue(rejected.rigid)
        self.assertTrue(carried.rigid)
        self.assertIsNone(melee_command(carried, 0.10, (0.5, 0.45), None))
        self.assertFalse(fresh.rigid)
        self.assertTrue(melee_command(fresh, 0.20, (0.5, 0.45), None)[3])

    def test_translation_gain_and_new_movement(self):
        step = (2 / 320, -3 / 180)
        a = SceneHistory().step(self.gray, 0, (0, 0), self.aspect, None, ())
        b = a.step(np.roll(self.gray, (-3, 2), axis=(0, 1)), 0.14, step, self.aspect, None, ())
        current = np.roll(self.gray, (-6, 4), axis=(0, 1)) * 2
        c = b.step(current, 0.28, step, self.aspect, None, ())
        self.assertFalse(a.rigid(self.pos, self.aspect, stale=False))
        self.assertFalse(b.rigid(self.pos, self.aspect, stale=False))
        self.assertTrue(c.rigid(self.pos, self.aspect, stale=False))
        changed = current.copy()
        changed[71:91, 169:183] = current[71:91, 109:123]
        moving = b.step(changed, 0.28, step, self.aspect, None, ())
        self.assertFalse(moving.rigid(self.pos, self.aspect, stale=False))
        self.assertTrue(c.rigid(self.pos, self.aspect, stale=False))

    def test_discard_old_scans_and_keep_a_recent_living_outline(self):
        history = SceneHistory()
        for i in range(4):
            history = history.step(
                self.gray, i * 0.14, (0, 0), self.aspect, None, (self.pos,) if i == 0 else ()
            )
        self.assertFalse(history.rigid(self.pos, self.aspect, stale=True))
        history = history.step(self.gray, 0.56, (0, 0), self.aspect, None, ())
        self.assertTrue(history.rigid(self.pos, self.aspect, stale=True))
        self.assertFalse(history.rigid((0.01, 0.01), self.aspect, stale=True))
        self.assertFalse(
            history.step(self.gray, 1.4, (0, 0), self.aspect, None, ()).rigid(self.pos, self.aspect, stale=True)
        )

    def test_multiple_deaths_preserve_living_replacements(self):
        h = SceneHistory()
        for i, pos in enumerate([self.pos, (0.42, 0.36)]):
            h = h.step(self.gray, 0.14 * i, (0, 0), self.aspect, pos, ())
        self.assertTrue(h.rigid(self.pos, self.aspect, stale=False))
        h = h.step(self.gray, 0.28, (0, 0), self.aspect, None, (self.pos,))
        self.assertFalse(h.rigid(self.pos, self.aspect, stale=False))
        self.assertTrue(h.rigid((0.42, 0.36), self.aspect, stale=False))

    def test_slow_scans_still_need_two_distinct_snapshots(self):
        h = SceneHistory().step(self.gray, 0, (0, 0), self.aspect, None, ())
        h = h.step(self.gray, 0.26, (0, 0), self.aspect, None, ())
        self.assertFalse(h.rigid(self.pos, self.aspect, stale=False))
        current = h.step(self.gray, 0.54, (0, 0), self.aspect, None, ())
        self.assertTrue(current.rigid(self.pos, self.aspect, stale=False))
        self.assertFalse(
            h.step(self.gray, 0.66, (0, 0), self.aspect, None, ()).rigid(self.pos, self.aspect, stale=False)
        )

    def test_earlier_kill_in_pack_does_not_trigger_pursuit(self):
        from unittest.mock import patch

        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 2, 0), 2, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        first, second = (0.605, 0.45), (0.405, 0.45)
        box = {"class_id": 1, "cx": 0.595, "cy": 0.45, "score": 0.96}
        prior = observe(rgb, [], 0.14, None)
        history = replace(prior.history, kills=((first, 0.0), (second, 0.14)))
        prior = replace(prior, history=history, fallen=second, last_kill=0.14)
        with patch("live_poe2_encounter._motion", return_value=((-0.01, 0), ())):
            e = observe(rgb, [box], 0.28, prior)
            self.assertIsNone(e.target)
            self.assertFalse(e.pack)
            # A recent live cue beside the older body allows reacquisition.
            live = replace(prior, history=replace(history, live=((first, 0.14),)))
            e = observe(rgb, [box], 0.28, live)
            self.assertEqual(e.target.source, "FOLO")
            self.assertTrue(e.pack)

    def test_post_kill_rigid_detection_outside_reach_only_gets_a_hover(self):
        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 2, 0), 2, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        box = {"class_id": 1, "cx": 0.595, "cy": 0.45, "score": 0.96}
        prior = observe(rgb, [], 0.0, None)
        prior = observe(rgb, [], 0.26, prior)
        old = observe(rgb, [box], 0.52, prior)
        self.assertEqual(old.target.source, "FOLO")
        self.assertIsNotNone(melee_command(old, old.time, (0.5, 0.45), None))
        # This patch lies outside the exact kill radius but inside the pack.
        history = replace(prior.history, kills=(((0.67, 0.45), -3.0),))
        duplicate = dict(box, cx=0.60)
        e = observe(rgb, [box, duplicate], 0.52, replace(prior, history=history))
        self.assertEqual(e.target.source, "FOLO proposal")
        self.assertFalse(e.pack)
        self.assertIsNone(melee_command(e, e.time, (0.5, 0.45), None))

    def test_locked_corpse_cannot_hide_or_join_a_live_target(self):
        from unittest.mock import patch

        from live_poe2_encounter import observe
        from live_poe2_thunder import pack_in_cone

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 2, 0), 2, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        prior = observe(rgb, [], 0.0, None)
        prior = observe(rgb, [], 0.26, prior)
        bar = Target((0.55, 0.40), "health bar", 0.92)
        # Melee edge, Falling Thunder cone, and a distant pursuit target.
        for cx in (0.595, 0.618, 0.752):
            grave = (cx + 0.075, 0.45)
            history = replace(prior.history, kills=((grave, -3.0),))
            box = {"class_id": 1, "cx": cx, "cy": 0.45, "score": 0.96}
            old = Target((cx, 0.45), "FOLO", 0.93)
            for target in (None, old):
                with self.subTest(cx=cx, locked=target is not None):
                    with patch("live_poe2_encounter._red_targets", return_value=([bar], None)):
                        e = observe(rgb, [box], 0.52, replace(prior, history=history, target=target))
                    self.assertEqual(e.target, bar)
                    self.assertEqual(e.pack, (bar,))
                    self.assertFalse(pack_in_cone(bar, e.pack, (0.5, 0.45), self.aspect))

    def test_far_kill_cannot_freeze_unrelated_enemy_or_prevent_reacquisition(self):
        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 2, 0), 2, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        xy = (0.76, 0.45)
        box = {"class_id": 1, "cx": xy[0], "cy": xy[1], "score": 0.96}
        e = observe(rgb, [], 0, None)
        e = observe(rgb, [], 0.26, e)
        e = replace(e, last_kill=0.26, history=replace(e.history, kills=(((0.40, 0.45), 0.26),)))
        for now in (0.52, 0.66):
            e = observe(rgb, [box], now, e)
            self.assertEqual(e.target.source, "FOLO")
            self.assertFalse(e.history.stationary(xy, self.aspect))
        # A mark acquired at the edge of pursuit can be overturned by motion
        # at the same spot before the player steps closer.
        still = ((xy, 0.52), (xy, 0.66))
        e = replace(e, history=replace(e.history, still=still))
        moved = rgb.copy()
        moved[132:190, 462:511] = 220 - moved[132:190, 462:511]
        awake = observe(moved, [box], 0.79, e)
        self.assertFalse(awake.history.stationary(xy, self.aspect))
        self.assertEqual(awake.target.source, "FOLO")

    def test_boss_size_alone_cannot_revive_the_latest_kill(self):
        from unittest.mock import patch

        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 2, 0), 2, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        box = {"class_id": 1, "cx": 0.59, "cy": 0.45, "score": 0.96, "h": 0.23, "w": 0.13}
        prior = observe(rgb, [box], 0.0, None, boss_active=True)
        self.assertIsNotNone(prior.target)
        with patch("live_poe2_encounter._experience", return_value=0.45):
            dead = observe(rgb, [box], 0.14, replace(prior, experience=0.42), boss_active=True)
            self.assertIsNone(dead.target)
            self.assertIsNone(dead.miller_xy)
            self.assertFalse(dead.pack)
            self.assertIsNone(melee_command(dead, dead.time, (0.5, 0.45), None))
            # A real bar can immediately reclaim this spot.
            bar = Target((0.59, 0.45), "health bar", 0.92)
            with patch("live_poe2_encounter._red_targets", return_value=([bar], None)):
                live = observe(rgb, [box], 0.28, dead, boss_active=True)
                self.assertEqual(live.target, bar)
                self.assertTrue(live.on_miller(bar))

    def test_still_minion_is_rejected_during_boss_fight(self):
        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 2, 0), 2, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        box = {"class_id": 1, "cx": 0.79, "cy": 0.45, "score": 0.96, "h": 0.12, "w": 0.06}
        prior = observe(rgb, [], 0, None, boss_active=True)
        prior = observe(rgb, [], 0.26, prior, boss_active=True)
        history = replace(prior.history, kills=(((0.79, 0.45), -3.0),))
        e = observe(rgb, [box], 0.52, replace(prior, history=history), boss_active=True)
        self.assertFalse(e.pack)
        self.assertIsNone(melee_command(e, e.time, (0.5, 0.45), None))

    def test_boss_size_cannot_revive_an_earlier_minion(self):
        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 2, 0), 2, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        prior = observe(rgb, [], 1.0, None, boss_active=True)
        history = replace(prior.history, kills=(((0.58, 0.45), 0.0), ((0.42, 0.45), 1.0)))
        prior = replace(prior, history=history, fallen=(0.42, 0.45), last_kill=1.0)
        corpse = {"class_id": 1, "cx": 0.58, "cy": 0.45, "score": 0.96, "h": 0.23, "w": 0.13}
        e = observe(rgb, [corpse], 1.14, prior, boss_active=True)
        self.assertIsNone(e.miller_xy)
        self.assertFalse(e.pack)
        self.assertIsNone(melee_command(e, e.time, (0.5, 0.45), None))

    def test_large_static_box_cannot_start_a_swing_or_hide_a_second_boss_box(self):
        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 2, 0), 2, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        corpse = {"class_id": 1, "cx": 0.58, "cy": 0.45, "score": 0.98, "h": 0.23, "w": 0.13}
        boss = dict(corpse, cx=0.42, cy=0.38, score=0.87)
        prior = observe(rgb, [], 0, None, boss_active=True)
        prior = observe(rgb, [], 0.14, prior, boss_active=True)
        alone = observe(rgb, [corpse], 0.28, prior, boss_active=True)
        self.assertIsNone(melee_command(alone, alone.time, (0.5, 0.45), None))
        history = replace(prior.history, kills=(((0.66, 0.45), 0.14),))
        prior = replace(prior, history=history, fallen=(0.66, 0.45), last_kill=0.14)
        both = observe(rgb, [corpse, boss], 0.28, prior, boss_active=True)
        self.assertEqual(both.miller_xy, (0.42, 0.38))
        self.assertFalse(any(t.xy == (0.58, 0.45) for t in both.pack))
        # Neither of two static shapes proves an enemy is alive.
        self.assertIsNone(melee_command(both, both.time, (0.5, 0.45), None))

    def test_reject_fallen_before_ranking_boss_candidates(self):
        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 2, 0), 2, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        corpse = {"class_id": 1, "cx": 0.54, "cy": 0.45, "score": 0.98, "h": 0.23, "w": 0.13}
        # Both are outside actual swing reach, including the narrow band
        # where the close-range rigidity check still runs.
        far = dict(corpse, cx=0.625, score=0.90)
        near = dict(corpse, cx=0.60125, score=0.90)
        prior = observe(rgb, [], 0, None, boss_active=True)
        prior = observe(rgb, [], 0.26, prior, boss_active=True)
        history = replace(prior.history, kills=(((0.54, 0.45), 0.26),))
        prior = replace(prior, history=history, fallen=(0.54, 0.45), last_kill=0.26)
        for boss, boxes in ((far, [corpse, far]), (far, [far, corpse]), (near, [near])):
            e = observe(rgb, boxes, 0.52, prior, boss_active=True)
            self.assertEqual(e.miller_xy, (boss["cx"], 0.45))
            self.assertEqual(e.target.xy, e.miller_xy)
            self.assertEqual(e.pack, (e.target,))
            self.assertIsNotNone(melee_command(e, e.time, (0.5, 0.45), None))

    def test_miller_can_cross_an_earlier_kill(self):
        from live_poe2_encounter import observe

        frame = np.repeat(np.repeat(self.gray.astype(np.uint8), 2, 0), 2, 1)
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        box = {"class_id": 1, "cx": 0.625, "cy": 0.45, "score": 0.96, "h": 0.23, "w": 0.13}
        prior = observe(rgb, [], 1.0, None, boss_active=True)
        dead = (0.625, 0.45)
        other = (0.42, 0.45)
        # A living cue identified the Miller crossing the earlier kill on
        # the prior scan. The bar can disappear between adjacent scans.
        history = replace(prior.history, kills=((dead, 0.0), (other, 1.0)), live=((dead, 1.0),))
        prior = replace(prior, history=history, fallen=other, last_kill=1.0)
        e = observe(rgb, [box], 1.14, prior, boss_active=True)
        self.assertEqual(e.miller_xy, dead)
        self.assertIsNotNone(e.target)
        self.assertTrue(e.on_miller(e.target))
        self.assertIsNotNone(melee_command(e, e.time, (0.5, 0.45), None))

    def test_rigidity_veto_only_applies_to_model_only_swings(self):
        target = Target(self.pos, "FOLO", 0.92)
        e = Encounter(0, self.gray, (), target, 0, self.aspect, rigid=True)

        def act(t):
            return melee_command(replace(e, target=t), 0.01, (0.5, 0.45), None)

        self.assertIsNone(act(target))
        self.assertTrue(act(replace(target, source="health bar"))[3])
        self.assertTrue(act(replace(target, source="target outline"))[3])
        self.assertGreater(act(replace(target, xy=(0.68, 0.46)))[1], 0)
