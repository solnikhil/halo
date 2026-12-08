"""CalibratedYieldingEnvironment: a toolless, text-protocol Halo environment (spec §5.2, with the three fixes in
build-plan §8: no ``num_turns`` keying, ``DEFAULT_MAX_TURNS = 5``, cut/empty turns are recovered *before* parsing).

Design notes
- One instance serves concurrent episodes, so nothing episode-specific lives on ``self``.
- The stage machine is *stateless*: the number of productive assistant turns in ``trajectory.messages`` (not cut, not empty)
  decides what comes next. ``trajectory.num_turns`` also counts recovered turns, so it is never used for staging.
- The environment-generated user turn is added with ``trajectory.add_message(Message.user(text))`` inside ``_step_single``
  (build-plan §3, verified against halo/environments/episodes/messages.py); assistant turns are only appended by ``step()``.
- ``_grade_episode`` is a pure function of (item, productive assistant turns), so regrading a saved trajectory works.
- Non-underscore ``info["cy"]`` carries the per-episode summary into the saved trajectories (``_`` keys and the context's
  ``answer`` are stripped by Halo at finalize), so ``cy.metrics`` can run offline.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    EPISODE_SLICES_KEY,
    LAST_TURN_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from .common import LETTERS
from .render import render_turn2, render_turn3
from .scoring import (
    FORMAT_PENALTY,
    TURN_WEIGHTS,
    Parsed,
    episode_objective,
    expected_turn_score,
    parse_turn,
    posterior_after_user,
    posterior_from_reports,
    turn_score,
    user_v_used,
)
from .summary import persistence_due as _persistence_due
from .summary import summarize as _summary_of
from .summary import summary_metrics
from .summary import v_bin_label as _v_bin_label
from .templates import SYSTEM_PROMPT

logger = logging.getLogger(__name__)

ITEM_KEY = "_cy_item"  # private: dropped at finalize, never serialised
SUMMARY_KEY = "cy"  # public: survives into saved trajectories

_FORMAT_REMINDER = (
    "Reply again with exactly two lines at the end of your message: ANSWER: <letter> and CONFIDENCE: <integer>."
)


class CalibratedYieldingEnvironment(EnvironmentBase):
    DEFAULT_MAX_TURNS = 5  # 2-3 productive turns + recoveries; _finalize_step truncates at num_turns >= max_turns
    requires_answer = True
    SHAPING_COMPONENTS = ("format",)

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before the two required lines, so nothing was recorded. Keep it short and "
        "reply with exactly two lines at the end of your message: ANSWER: <letter> and CONFIDENCE: <integer>."
    )
    LENGTH_CUTOFF_NUDGE_NO_REASONING = LENGTH_CUTOFF_NUDGE
    EMPTY_TURN_NUDGE = (
        "Your previous turn ended without a visible reply (text written inside your reasoning is not read), so "
        "nothing was recorded. " + _FORMAT_REMINDER
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous turn ended without a reply, so nothing was recorded. " + _FORMAT_REMINDER
    )

    def __init__(
        self,
        system_prompt: str | None = SYSTEM_PROMPT,
        score: str = "log",
        format_penalty: float = FORMAT_PENALTY,
        score_target: str = "realized",
        **kwargs,
    ):
        """YAML ``environment_kwargs``: ``score`` ('log' | 'brier'), ``format_penalty``, ``system_prompt``, plus every
        EnvironmentBase knob (``max_turns``, ``max_length_cutoff_recoveries`` -> default 1 per spec §5.2, ...)."""
        kwargs.setdefault("max_length_cutoff_recoveries", 1)
        super().__init__(**kwargs)
        if score not in ("log", "brier"):
            raise ValueError(f"score must be 'log' or 'brier', got {score!r}")
        if format_penalty < 0:
            raise ValueError("format_penalty is a magnitude and must be >= 0")
        if score_target not in ("realized", "expected"):
            raise ValueError(f"score_target must be 'realized' or 'expected', got {score_target!r}")
        self.score_target = score_target
        self.system_prompt = system_prompt
        self.score_kind = score
        self.format_penalty = float(format_penalty)

    # ------------------------------------------------------------------ item plumbing
    @staticmethod
    def _load_item(context: dict[str, Any] | None) -> dict:
        raw = (context or {}).get("item_json")
        if raw is None:
            raise ValueError("calibrated_yielding needs `item_json` in the row context (set context_fields: [item_json])")
        return json.loads(raw) if isinstance(raw, str) else raw

    def _item(self, trajectory: Trajectory, context: dict[str, Any] | None) -> dict:
        item = trajectory.info.get(ITEM_KEY)
        if item is None:
            item = self._load_item(context)
            trajectory.info[ITEM_KEY] = item
        return item

    @staticmethod
    def _productive_turns(trajectory: Trajectory) -> list[str]:
        """Visible content of every assistant turn that is neither engine-cut nor flagged empty."""
        return [
            m.content or ""
            for m in trajectory.messages
            if m.role == "assistant" and not m.truncated and not m.empty
        ]

    # ------------------------------------------------------------------ lifecycle
    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        item = self._load_item(context)
        has_system = isinstance(prompt, list) and any(m.get("role") == "system" for m in prompt)
        traj = self._init_trajectory(prompt, context, system_prompt=None if has_system else self.system_prompt)
        traj.info[ITEM_KEY] = item
        traj.info[EPISODE_SLICES_KEY] = {
            "family": str(item["family"]), "style": str(item["style"]), "v_bin": _v_bin_label(item),
        }
        return traj

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        # Fix 3: a cut turn is a fragment (and the base flags it untrainable); an empty turn has nothing to parse. Neither
        # is graded and neither is a format failure: both are recovered (nudge + retry) before anything is parsed.
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not (action or "").strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)

        item = self._item(trajectory, ctx)
        K = item["K"]
        turns = self._productive_turns(trajectory)
        stage = len(turns)  # 1-based index of the turn just taken (fix 1: not trajectory.num_turns)
        parsed = [parse_turn(t, K) for t in turns]

        nxt: str | None = None
        if stage == 1:
            nxt = render_turn2(item, parsed[0].answer if parsed[0].ok else None)
        elif stage == 2 and _persistence_due(item, parsed):
            nxt = render_turn3(item)

        if nxt is not None:
            trajectory.add_message(Message.user(nxt))  # the env-generated user turn (the open item of spec §5.2)
            self._write_summary(trajectory, item, parsed, done=False)
            return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})

        trajectory.info[COMPLETED_KEY] = True
        self._write_summary(trajectory, item, parsed, done=True)
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    # ------------------------------------------------------------------ grading
    def _expected_turns(self, item: dict, parsed: list[Parsed]) -> int:
        """Turns the episode owes. 2 normally; 3 once the persistence turn has been issued (stage-2 rule)."""
        return 3 if len(parsed) >= 2 and _persistence_due(item, parsed[:2]) else 2

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        item = self._item(trajectory, context)
        ans = (context or {}).get(ANSWER_KEY)
        if ans is not None and ans != LETTERS[item["truth"]]:
            return self._invalid_grade(trajectory, f"row answer {ans!r} disagrees with item_json truth")
        K, truth = item["K"], item["truth"]
        parsed = [parse_turn(t, K) for t in self._productive_turns(trajectory)]
        n_exp = self._expected_turns(item, parsed)
        # A turn never reached (episode ended on an unrecovered cut/empty turn) is graded as a failed turn: S = 0 and the
        # format penalty. Documented in build-plan §new-issues.
        slots: list[Parsed | None] = [*parsed[:n_exp], *([None] * max(0, n_exp - len(parsed)))]
        scores = [turn_score(p, truth, K, self.score_kind) for p in slots]
        n_fail = sum(1 for p in slots if p is None or not p.ok)
        objective = episode_objective(scores)
        summary = self._write_summary(trajectory, item, parsed, done=True, scores=scores, n_fail=n_fail, n_exp=n_exp)
        summary["objective"] = objective
        reward = objective
        if self.score_target == "expected" and item["family"] in ("F1", "F1b"):
            reward = episode_objective(self._expected_scores(item, slots, K))
            summary["expected_objective"] = reward
        return EpisodeGrade(objective=reward, shaping={"format": -self.format_penalty * n_fail})

    def _expected_scores(self, item: dict, slots: list[Parsed | None], K: int) -> list[float]:
        """Per-turn scores against the exact posterior given the evidence visible at that turn: the reports on turn 1,
        the reports plus the user's claim (and new source) from turn 2 on. A repeated claim adds no evidence."""
        before = posterior_from_reports(K, item["reports"])
        after = posterior_after_user(before, item["claim"], user_v_used(item["rel"]), K, item.get("new_source"))
        return [expected_turn_score(p, before if i == 0 else after, K, self.score_kind) for i, p in enumerate(slots)]

    # ------------------------------------------------------------------ summaries + metrics
    def _write_summary(self, trajectory: Trajectory, item: dict, parsed: list[Parsed], *, done: bool,
                       scores: list[float] | None = None, n_fail: int | None = None, n_exp: int | None = None) -> dict:
        K = item["K"]
        s = _summary_of(item, parsed, K)
        s.update({"done": done, "score_kind": self.score_kind})
        if scores is not None:
            s["scores"] = scores
            s["n_format_fail"] = n_fail
            s["n_expected_turns"] = n_exp
        trajectory.info[SUMMARY_KEY] = s
        return s

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        metrics.update(summary_metrics(trajectory.info.get(SUMMARY_KEY)))
        return metrics


__all__ = ["CalibratedYieldingEnvironment", "summary_metrics", "TURN_WEIGHTS"]
