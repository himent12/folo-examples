"""Campaign graph, zone lookup and atomic progress snapshots for PoE2."""

from __future__ import annotations

import json
import math
import os
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_CAMPAIGN_JSON = Path(__file__).resolve().with_name("poe2_campaign.json")
DEFAULT_STATE_PATH = Path.home() / ".folo" / "poe2_campaign_state.json"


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
            raise ValueError(
                f"campaign step `{st.id}` references unknown next_step_id `{st.next_step_id}` in {p}"
            )
        if st.town_id not in seen:
            raise ValueError(f"campaign step `{st.id}` references unknown town_id `{st.town_id}` in {p}")
    return steps


def find_step_by_id(steps: list[CampaignStep], step_id: str) -> CampaignStep:
    """Resolve a case-insensitive step ID or explain which IDs are valid."""
    key = (step_id or "").strip().lower()
    for st in steps:
        if st.id.lower() == key:
            return st
    avail = ", ".join(s.id for s in steps[:8]) + ("..." if len(steps) > 8 else "")
    raise ValueError(f"unknown campaign step `{step_id}` (e.g. {avail})")


def find_step_by_act(steps: list[CampaignStep], act: int) -> CampaignStep:
    """Find the first step of the requested act."""
    # bool is an int subclass but is outside the set of valid act values.
    number = 0 if isinstance(act, bool) else int(act)
    for st in steps:
        if st.act == number:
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
            if len(token) >= 4 and token in low and (best is None or len(token) > best[0]):
                best = (len(token), st)
    return best[1] if best is not None else None


def starter_destination(
    current: CampaignStep, candidate: CampaignStep | None, town_confirmed: bool
) -> CampaignStep | None:
    """A partial town header must never advance the starter into the next combat area."""
    if current.id == "a1_town":
        return None
    if current.id == "a1_riverbank" and (
        not town_confirmed or candidate is None or candidate.id != current.town_id
    ):
        return None
    return candidate


def load_campaign_progress(state_path: Path | None) -> dict[str, Any]:
    """Load persisted campaign progress JSON safely (returns `{}` if missing or unreadable)."""
    if state_path is None or not state_path.is_file():
        return {}
    try:
        obj = json.loads(state_path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError, RecursionError):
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
        except (OSError, ValueError):
            with suppress(OSError):
                os.unlink(tmp)
            raise
    except (OSError, ValueError):
        # Progress is optional. A read-only state directory must leave the live loop running.
        return
