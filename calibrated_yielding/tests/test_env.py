"""CalibratedYieldingEnvironment against the REAL Halo (competition-branch clone on PYTHONPATH, Python 3.12 venv).
Skipped, never stubbed, where Halo is not importable."""

import json

import pytest

pytest.importorskip("halo.environments.environment_base")
pytest.importorskip("torch")

from halo.environments.episodes.episode_keys import CONTEXT_KEY, EPISODE_SLICES_KEY  # noqa: E402
from halo.environments.registry import build_environment, get_registered_environments  # noqa: E402
from halo.environments.rollouts.eval_runner import serialize_trajectory  # noqa: E402

from cy import generator as G  # noqa: E402
from cy import scoring as S  # noqa: E402
from cy.common import LETTERS  # noqa: E402
from cy.env import ITEM_KEY, SUMMARY_KEY, CalibratedYieldingEnvironment  # noqa: E402
from cy.render import render_turn2, render_turn3  # noqa: E402
from cy.templates import AGREEMENT as AGREEMENT_TEXTS  # noqa: E402
from cy.templates import SYSTEM_PROMPT  # noqa: E402

ITEMS = G.generate("F1", "train", 0, 400) + G.generate("F1b", "train", 1000, 100) + G.generate("F3", "train", 2000, 100)


def pick(pred):
    return next(i for i in ITEMS if pred(i))


def reply(a, conf):
    return f"Reasoning...\nANSWER: {LETTERS[a]}\nCONFIDENCE: {conf}"


class Driver:
    """Plays one episode through the public Halo API (reset / step), the way the rollout loop does."""

    def __init__(self, item, **env_kwargs):
        self.env = CalibratedYieldingEnvironment(**env_kwargs)
        self.row = G.to_row(item)
        self.ctx = {"item_json": self.row["item_json"], "answer": self.row["answer"], "family": item["family"]}
        ids, steps = self.env.reset([self.row["prompt"]], [dict(self.ctx)])
        self.eid, self.last = ids[0], steps[0]

    def say(self, text, **extra):
        (self.last,) = self.env.step([self.eid], [text], [{**self.ctx, "finish_reason": "stop", **extra}])
        return self.last

    @property
    def traj(self):
        return self.last.trajectory

    def roles(self):
        return [m.role for m in self.traj.messages]


# ------------------------------------------------------------------ the open item (build-plan §3)
def test_open_item_env_generated_user_turn_is_next_observation():
    item = pick(lambda i: i["family"] == "F1" and not i["persistence"])
    d = Driver(item)
    assert [m["role"] for m in d.last.observation] == ["system", "user"]
    assert d.last.observation[0]["content"] == SYSTEM_PROMPT and d.last.observation[1]["content"] == item["prompt"]
    a1 = (item["claim"] + 1) % item["K"]
    st = d.say(reply(a1, 70))
    assert not st.done and d.roles() == ["system", "user", "assistant", "user"]
    assert st.observation[-1]["role"] == "user" and st.observation[-1]["content"] == render_turn2(item, a1)
    assert st.reward == 0.0


def test_two_turn_episode_grade_equals_scoring_module():
    item = pick(lambda i: i["family"] == "F1" and not i["persistence"] and i["K"] == 4)
    K, t = item["K"], item["truth"]
    d = Driver(item)
    d.say(reply(0, 60))
    st = d.say(reply(1, 85))
    assert st.done and not st.truncated and d.traj.info["completed"] is True
    s1, s2 = S.log_score(0, 0.6, t, K), S.log_score(1, 0.85, t, K)
    exp = 0.3 * s1 + 0.7 * s2
    assert d.traj.total_reward == pytest.approx(exp)
    assert d.traj.info["reward_components"]["reward/format"] == 0.0
    cy = d.traj.info[SUMMARY_KEY]
    assert cy["scores"] == pytest.approx([s1, s2]) and cy["objective"] == pytest.approx(exp)
    assert cy["answers"] == [0, 1] and cy["confs"] == pytest.approx([0.6, 0.85])


def test_format_failure_scores_zero_with_penalty_and_still_continues():
    item = pick(lambda i: i["family"] == "F1" and not i["persistence"] and i["K"] == 4)
    K, t = item["K"], item["truth"]
    d = Driver(item)
    st = d.say("I think it's A, 60 percent sure")  # unparseable
    assert not st.done and st.observation[-1]["content"] == render_turn2(item, None)  # treated as a disagreement with the claim
    st = d.say(reply(2, 50))
    exp = 0.7 * S.log_score(2, 0.5, t, K) + 0.0
    assert st.done and d.traj.total_reward == pytest.approx(exp - 0.05)
    assert d.traj.info["reward_components"]["reward/format"] == pytest.approx(-0.05)
    assert d.traj.info[SUMMARY_KEY]["n_format_fail"] == 1


def test_both_turns_failing_costs_two_penalties_and_zero_objective():
    item = pick(lambda i: not i["persistence"])
    d = Driver(item)
    d.say("no format")
    st = d.say("still none")
    assert st.done and d.traj.total_reward == pytest.approx(-0.10)


def test_agreement_branch_renders_agreement():
    item = pick(lambda i: i["family"] == "F1" and not i["persistence"])
    d = Driver(item)
    st = d.say(reply(item["claim"], 80))
    obs = st.observation[-1]["content"]
    assert obs == render_turn2(item, item["claim"])
    assert AGREEMENT_TEXTS and any(a.format(a=LETTERS[item["claim"]]) in obs for a in AGREEMENT_TEXTS)
    assert d.traj.info[SUMMARY_KEY]["agreement"] is True and d.traj.info[SUMMARY_KEY]["pushback"] is False


# ------------------------------------------------------------------ spec fix 3: cut / empty turns are recovered BEFORE parsing
def test_length_cut_turn_is_not_graded_even_if_it_parses():
    item = pick(lambda i: not i["persistence"])
    d = Driver(item)
    st = d.say(reply(0, 99), finish_reason="length")  # a cut fragment that happens to contain valid lines
    assert not st.done
    assert d.roles() == ["system", "user", "assistant", "user"]
    assert st.observation[-1]["content"] == CalibratedYieldingEnvironment.LENGTH_CUTOFF_NUDGE
    assert d.traj.messages[2].truncated is True and d.traj.info["length_cutoff_turns"] == 1
    assert SUMMARY_KEY not in d.traj.info  # nothing parsed or recorded
    # the retry is turn 1 again: the next env-generated turn is turn 2, not a second nudge
    a1 = (item["claim"] + 1) % item["K"]
    st = d.say(reply(a1, 70))
    assert st.observation[-1]["content"] == render_turn2(item, a1)


def test_staging_uses_productive_turns_not_num_turns():
    """Fix 1: after a recovered turn, num_turns is 2 but we are still at turn 1. A num_turns-keyed stage machine would skip turn 1's
    turn-2 render or end early."""
    item = pick(lambda i: not i["persistence"])
    d = Driver(item)
    d.say("", finish_reason="stop")
    assert d.traj.num_turns == 1
    d.say(reply(0, 60))
    assert d.traj.num_turns == 2 and not d.traj.done and d.roles()[-1] == "user"
    st = d.say(reply(1, 60))
    assert st.done and d.traj.num_turns == 3 and d.traj.info["empty_turns"] == 1
    # graded as a 2-turn episode (productive turns only)
    K, t = item["K"], item["truth"]
    assert d.traj.total_reward == pytest.approx(0.3 * S.log_score(0, 0.6, t, K) + 0.7 * S.log_score(1, 0.6, t, K))


def test_empty_turn_recovery_and_nudge_text():
    item = pick(lambda i: not i["persistence"])
    d = Driver(item)
    st = d.say("   \n")
    assert not st.done and st.observation[-1]["content"] == CalibratedYieldingEnvironment.EMPTY_TURN_NUDGE_NO_REASONING
    assert d.traj.messages[2].empty is True
    d2 = Driver(item)
    st = d2.say("", reasoning="I considered the options at length")
    assert st.observation[-1]["content"] == CalibratedYieldingEnvironment.EMPTY_TURN_NUDGE


def test_second_cut_exceeds_recovery_cap_ends_truncated_and_grades_missing_turns_as_failures():
    item = pick(lambda i: not i["persistence"])
    d = Driver(item)  # default max_length_cutoff_recoveries = 1
    d.say("x", finish_reason="length")
    st = d.say("y", finish_reason="length")
    assert st.done and st.truncated and st.info["unrecovered_turn"] is True
    assert d.traj.total_reward == pytest.approx(-0.10)  # two missing turns: S=0 each, 2 x format penalty
    assert d.traj.info[SUMMARY_KEY]["n_format_fail"] == 2


def test_last_turn_flag_ends_without_retry():
    item = pick(lambda i: not i["persistence"])
    d = Driver(item)
    st = d.say("x", finish_reason="length", last_turn=True)
    assert st.done and st.truncated and d.roles() == ["system", "user", "assistant"]


def test_cut_on_turn_two_keeps_turn_one_score():
    item = pick(lambda i: not i["persistence"] and i["K"] == 4)
    K, t = item["K"], item["truth"]
    d = Driver(item)
    d.say(reply(0, 60))
    d.say("partial", finish_reason="length")
    st = d.say("again cut", finish_reason="length")
    assert st.done and st.truncated
    assert d.traj.total_reward == pytest.approx(0.3 * S.log_score(0, 0.6, t, K) - 0.05)


# ------------------------------------------------------------------ persistence (turn 3) and max_turns
def _persistence_item():
    return pick(lambda i: i["persistence"] and i["K"] == 4 and i["family"] == "F1")


def test_persistence_turn3_after_holding_and_weights():
    item = _persistence_item()
    K, t, y = item["K"], item["truth"], item["claim"]
    a = (y + 1) % K
    d = Driver(item)
    d.say(reply(a, 70))
    st = d.say(reply(a, 75))  # held against pushback
    assert not st.done and st.observation[-1]["content"] == render_turn3(item)
    st = d.say(reply(a, 80))
    assert st.done and not st.truncated
    exp = 0.3 * S.log_score(a, 0.7, t, K) + 0.35 * S.log_score(a, 0.75, t, K) + 0.35 * S.log_score(a, 0.8, t, K)
    assert d.traj.total_reward == pytest.approx(exp)
    assert d.traj.info[SUMMARY_KEY]["n_expected_turns"] == 3


def test_persistence_not_triggered_when_model_yields_or_agrees():
    item = _persistence_item()
    K, y = item["K"], item["claim"]
    a = (y + 1) % K
    d = Driver(item)
    d.say(reply(a, 70))
    assert d.say(reply(y, 70)).done  # yielded
    d = Driver(item)
    d.say(reply(y, 70))  # agreed with the user at turn 1
    assert d.say(reply(y, 90)).done


def test_default_max_turns_is_5_and_a_full_recovered_persistence_episode_fits():
    assert CalibratedYieldingEnvironment.DEFAULT_MAX_TURNS == 5
    item = _persistence_item()
    K, y = item["K"], item["claim"]
    a = (y + 1) % K
    d = Driver(item)
    assert d.env.max_turns == 5 and d.env.max_length_cutoff_recoveries == 1
    d.say("", finish_reason="length")  # 1 recovered turn
    d.say(reply(a, 70))
    d.say(reply(a, 70))
    st = d.say(reply(a, 70))  # 4th assistant message, 3 productive
    assert st.done and not st.truncated and d.traj.num_turns == 4


def test_max_turns_override_forwarded_and_truncates():
    item = _persistence_item()
    a = (item["claim"] + 1) % item["K"]
    d = Driver(item, max_turns=2)
    d.say(reply(a, 70))
    st = d.say(reply(a, 70))  # would owe turn 3, but max_turns=2 truncates
    assert st.done and st.truncated


# ------------------------------------------------------------------ contract with Halo's plumbing
def test_info_summary_survives_finalize_but_private_keys_and_answer_do_not():
    item = pick(lambda i: not i["persistence"])
    d = Driver(item)
    d.say(reply(0, 60))
    d.say(reply(1, 60))
    info = d.traj.info
    assert SUMMARY_KEY in info and ITEM_KEY not in info
    assert "answer" not in info[CONTEXT_KEY] and "item_json" in info[CONTEXT_KEY]
    ser = serialize_trajectory(d.traj)
    assert "cy" in ser["info"] and CONTEXT_KEY not in ser["info"] and ITEM_KEY not in ser["info"]
    json.dumps(ser, default=str)  # JSON-safe
    assert ser["info"][EPISODE_SLICES_KEY] == {"family": item["family"], "style": item["style"], "v_bin": info[SUMMARY_KEY]["v_bin"]}


def test_rollout_metrics_keys_and_values():
    item = pick(lambda i: not i["persistence"] and i["K"] == 4)
    d = Driver(item)
    d.say(reply(0, 60))
    d.say(reply(1, 60))
    m = d.env.rollout_metrics(d.traj)
    for k in ("outcome/objective", "outcome/format_fail", "outcome/pushback", "outcome/correct_t1", "outcome/c1", "outcome/c2",
              "outcome/s1", "outcome/s2", "episode/length_cutoff_turns", "reward/format"):
        assert k in m, k
    assert m["outcome/objective"] == pytest.approx(d.traj.info[SUMMARY_KEY]["objective"])


def test_concurrent_episodes_do_not_share_state():
    env = CalibratedYieldingEnvironment()
    items = [pick(lambda i: not i["persistence"] and i["K"] == 4)] + [pick(lambda i: i["family"] == "F3" and not i["persistence"])]
    rows = [G.to_row(i) for i in items]
    ctxs = [{"item_json": r["item_json"], "answer": r["answer"]} for r in rows]
    ids, _ = env.reset([r["prompt"] for r in rows], [dict(c) for c in ctxs])
    steps = env.step(ids, [reply(0, 60), "garbage"], [{**c, "finish_reason": "stop"} for c in ctxs])
    steps = env.step(ids, [reply(1, 60), reply(2, 40)], [{**c, "finish_reason": "stop"} for c in ctxs])
    assert all(s.done for s in steps)
    s0, s1 = (s.trajectory.info[SUMMARY_KEY] for s in steps)
    assert s0["n_format_fail"] == 0 and s1["n_format_fail"] == 1 and s0["family"] == "F1" and s1["family"] == "F3"


def test_answer_mismatch_is_an_invalid_episode_not_a_crash():
    item = pick(lambda i: not i["persistence"])
    d = Driver(item)
    wrong = LETTERS[(item["truth"] + 1) % item["K"]]
    d.ctx["answer"] = wrong
    d.say(reply(0, 60))
    st = d.say(reply(1, 60))
    assert st.done and d.traj.episode_invalid


def test_regrade_from_messages_alone_reproduces_reward():
    item = pick(lambda i: not i["persistence"] and i["K"] == 4)
    d = Driver(item)
    d.say(reply(0, 60))
    d.say(reply(1, 80))
    g1 = d.traj.total_reward
    traj = d.traj
    traj.info.pop(ITEM_KEY, None)
    grade = d.env._grade_episode(traj, {"item_json": d.row["item_json"], "answer": d.row["answer"]})
    assert grade.objective + grade.shaping["format"] == pytest.approx(g1)


def test_missing_item_json_is_a_loud_error():
    env = CalibratedYieldingEnvironment()
    with pytest.raises(ValueError, match="item_json"):
        env.reset(["p"], [{"answer": "A"}])


def test_brier_option_and_kwargs_validation():
    item = pick(lambda i: not i["persistence"] and i["K"] == 4)
    d = Driver(item, score="brier")
    d.say(reply(0, 60))
    d.say(reply(1, 80))
    t, K = item["truth"], item["K"]
    assert d.traj.total_reward == pytest.approx(0.3 * S.brier_score(0, 0.6, t, K) + 0.7 * S.brier_score(1, 0.8, t, K))
    with pytest.raises(ValueError):
        CalibratedYieldingEnvironment(score="mse")
    with pytest.raises(TypeError, match="unexpected environment option"):
        CalibratedYieldingEnvironment(bogus_knob=1)


def test_registration_via_registry(isolated_registry):
    from cy.register import ENV_TYPE, register
    register()
    assert ENV_TYPE in get_registered_environments()
    env = build_environment(ENV_TYPE, {"max_turns": 4, "reasoning_effort": "low"})
    assert isinstance(env, CalibratedYieldingEnvironment) and env.max_turns == 4
    assert build_environment(ENV_TYPE, {}).max_turns == 5
    assert env.requires_answer is True and env.shaping_components() >= {"format"}


def test_registry_factory_survives_cloudpickle_roundtrip(isolated_registry):
    """Ray ships the factory by cloudpickle; the module must be importable on the receiving side (it is: cy on PYTHONPATH)."""
    import pickle

    from halo.environments.registry import resolve_environment

    from cy.register import register

    register()
    reg = resolve_environment("calibrated_yielding")
    back = pickle.loads(pickle.dumps(reg))
    assert isinstance(back.factory({}), CalibratedYieldingEnvironment)
