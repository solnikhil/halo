import json
import re

from fd.eval.judge import canonical, parse_score, partition_llm, partition_seq, utility


class FakeClient:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, *a, **k):
        return [self.reply]


def test_parse_score_and_utility():
    assert parse_score("7") == 7 and parse_score("Score: 10") == 10 and parse_score("<think>2</think>8") == 8
    assert parse_score("none") is None
    # all distinct, all 10 -> 10; all the same -> only the first counts
    assert abs(utility([10] * 3, [0, 1, 2]) - 10) < 1e-9
    assert utility([10, 10, 10], [0, 0, 0]) < 10 / 2


def test_partition_llm_maps_back_and_repairs():
    replies = ["a", "b", "c", "d"]
    # judge sees a shuffled order; groups refer to shown indices. All in one group -> one class whatever the order.
    part, valid = partition_llm(FakeClient(json.dumps({"groups": [[0, 1, 2, 3]]})), "p", replies)
    assert part == [0, 0, 0, 0] and valid
    # a missing index stands alone; invalid flagged
    part, valid = partition_llm(FakeClient(json.dumps({"groups": [[0, 1]]})), "p", replies)
    assert len(set(part)) == 3 and not valid
    part, valid = partition_llm(FakeClient("garbage"), "p", replies)
    assert len(set(part)) == 4 and not valid
    assert canonical([3, 3, 1, 2]) == [0, 0, 1, 2]


class IdeaJudge:
    """Fake judge for partition_seq: a reply's idea is its first word; answers with the matching idea index."""

    def __init__(self, broken=False):
        self.broken = broken

    def complete(self, user, *a, **k):
        if self.broken:
            return ["not json"]
        ideas = re.findall(r'<idea index="(\d+)">\n(\w+)', user)
        new = re.search(r"<new_response>\n(\w+)", user).group(1)
        match = next((int(i) for i, w in ideas if w == new), -1)
        return [json.dumps({"match": match})]


def test_partition_seq_groups_by_idea_whatever_the_order():
    replies = ["soil a", "pest b", "soil c", "market d", "pest e", "soil f"]
    part, fails = partition_seq(IdeaJudge(), "p", replies, seed=3)
    assert fails == 0 and len(set(part)) == 3
    assert part[0] == part[2] == part[5] and part[1] == part[4] and len({part[0], part[1], part[3]}) == 3
    # unparseable answers: every reply opens its own class and each failure is counted
    part, fails = partition_seq(IdeaJudge(broken=True), "p", replies)
    assert len(set(part)) == 6 and fails == 5


def test_chunk_file_scores_hackathon_in_sets_of_ten(tmp_path, monkeypatch):
    import fd.eval.judge as J

    class OneGroup:  # every set of ten is one idea
        def __init__(self, *a, **k):
            pass

        def complete(self, *a, **k):
            return [json.dumps({"groups": [list(range(10))]})]

    monkeypatch.setattr(J, "Client", OneGroup)
    reps = [f"Title: T{i}\nPitch: p{i}" for i in range(100)]
    doc = {"seed": 0, "per_prompt": [], "hackathon": {"same": {"replies": reps, "quality": [8] * 100}}}
    p = tmp_path / "x_open_0_judged.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    s = J.chunk_file("http://unused", "m", p)
    assert s["hackathon_same"]["mean_distinct_per_10"] == 1 and s["hackathon_same"]["invalid"] == 0
    assert s["hackathon_same"]["sets"] == 10 and abs(s["hackathon_same"]["mean_utility"] - 8 / sum(0.8 ** i for i in range(10))) < 1e-9
    assert (tmp_path / "x_open_0_judged_chunks.json").exists()
