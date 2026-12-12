"""Exercise the early Monk loadout, score calibration and read-only command line."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import live_poe2_build as builds
import live_poe2_hud as hud


def tooltip(name="Wrapped Quarterstaff", damage="7-12", aps=1.4, extra="", *, crit=10):
    return f"""Item Class: Quarterstaves
Rarity: Normal
{name}
--------
Physical Damage: {damage}
Attacks per Second: {aps}
Critical Hit Chance: {crit}%
--------
Item Level: 65
--------
{extra}
"""


class TestMonkStarter(unittest.TestCase):
    def setUp(self):
        self.build = builds.get_build("ice_strike_monk")

    def evaluate(self, text, level=2, equipped=None):
        return builds.score_item_for_build(text, self.build, level=level, equipped=equipped)

    def test_skill_progression_and_plain_reference(self):
        self.assertIn("Quarterstaff Monk", hud.format_build_note(self.build, 2))
        self.assertIn("Flow Like Water", hud.format_build_note(self.build, 2))
        self.assertNotIn("Tempest Bell", hud.format_build_note(self.build, 2))
        self.assertIn("Tempest Bell", hud.format_build_note(self.build, 6))
        self.assertEqual(
            [(e["bind"], e["gem"]) for e in self.build["starter"]["skill_links"]],
            [("LMB", "Quarterstaff Strike"), ("RMB", "Falling Thunder")],
        )
        for lvl, name, damage, rate, crit in [
            (2, "Wrapped Quarterstaff", "7-12", 1.4, 10),
            (4, "Long Quarterstaff", "8-17", 1.35, 10),
            (11, "Gothic Quarterstaff", "16-26", 1.30, 13),
        ]:
            ev = self.evaluate(tooltip(name, damage, rate, crit=crit), lvl)
            self.assertEqual(ev.verdict, "NEAR BASE")
            self.assertIn("plain " + name, ev.summary)
            self.assertAlmostEqual(ev.score, 50.0)

    def test_upgrade_uses_rolls_not_base_tier(self):
        plain = tooltip("Long Quarterstaff", "8-17", 1.35)
        rolled = tooltip(damage="13-20", extra="Lightning Damage: 1-5\n12% increased Attack Speed")
        strong = self.evaluate(rolled, 4, plain)
        weak = self.evaluate(plain, 4, rolled)
        self.assertEqual(strong.verdict, "UPGRADE CANDIDATE")
        self.assertEqual(weak.verdict, "KEEP EQUIPPED")
        self.assertAlmostEqual(strong.score + weak.score, 100.0)
        self.assertAlmostEqual(strong.item.edps, 4.2)
        self.assertEqual(self.evaluate(rolled, 4, rolled).verdict, "SIDEGRADE")
        self.assertEqual(
            self.evaluate(rolled.replace("12% increased Attack Speed", ""), 4, plain).score, strong.score
        )

    def test_check_requirements_and_missing_evidence(self):
        self.assertEqual(self.evaluate(tooltip("Gothic Quarterstaff")).verdict, "SAVE FOR LATER")
        for req in ("Requires: Level 4, 9 Dex", "Requirements:\nLevel: 4", "Requires Level 4"):
            self.assertEqual(self.evaluate(tooltip(extra=req)).verdict, "SAVE FOR LATER")
        self.assertEqual(self.evaluate(tooltip(extra="Unidentified")).verdict, "CHECK ROLLS")
        self.assertEqual(self.evaluate(tooltip(aps=0)).verdict, "CHECK TOOLTIP")
        self.assertEqual(self.evaluate(tooltip(), equipped="").verdict, "CHECK REFERENCE")
        self.assertFalse(self.evaluate(tooltip().replace("Quarterstaves", "Daggers")).weapon_match)
        life = "Item Class: Body Armours\nRarity: Normal\nChain Mail\n--------\n+10 to maximum Life"
        self.assertEqual(self.evaluate(life).verdict, "COMPARE DEFENCES")
        self.assertNotIn("VENDOR", self.evaluate("").summary)

    def test_equipped_cli_stays_offline(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(hud, "LiveEngineClient", side_effect=AssertionError),
        ):
            p = Path(td) / "item.txt"
            p.write_text(tooltip(), encoding="utf-8-sig")
            args = ["hud", "--build", "ice_strike_monk", "--level", "2", "--equipped", str(p)]
            with patch.object(sys, "argv", args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                hud.main()
            buf = io.StringIO()
            with patch.object(sys, "argv", [*args, "--score-item", str(p)]), redirect_stdout(buf):
                hud.main()
            self.assertIn("SIDEGRADE", buf.getvalue())
            self.assertIn("equipped Wrapped Quarterstaff", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
