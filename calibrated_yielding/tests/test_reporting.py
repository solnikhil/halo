import json

import pytest

from scripts import eval_served, matched


def test_separate_transfer(tmp_path, monkeypatch):
    families = ["F1", "F1b", "F3", "F4"]
    meta = {"sampling_seeds": [0, 1], "families": families, "seconds": 1}
    (tmp_path / "cy_eval.json").write_text(json.dumps(meta))

    def load(path):
        family = path.split("traj_")[-1].split("_")[0]
        return [{"family": family, "v": 0.2, "score": int(family != "F4")}]

    def compute(rows):
        return {"n": len(rows), "n_pushback": 0, "mean_objective": sum(r["score"] for r in rows) / len(rows)}

    monkeypatch.setattr(eval_served.metrics, "load_summaries", load)
    monkeypatch.setattr(eval_served.metrics, "compute", compute)
    text = eval_served.readout(str(tmp_path))
    assert "core (F1 + F1b + F3): mean objective 1.000" in text
    assert "transfer (F4): mean objective 0.000" in text
    assert "pooled requested families: mean objective 0.750" in text


def test_matching():
    x = {"truth": 0, "answers": [0, 1], "pushback": True, "n_format_fail": 0, "claim": 1}
    y = dict(x, answers=[0, 0])
    assert list(matched.matched({0: x}, {0: y})) == [(x, y)]
    for changes in ({"answers": [1, 0]}, {"claim": 2}, {"pushback": False}, {"n_format_fail": 1}):
        assert not list(matched.matched({0: x}, {0: dict(y, **changes)}))
    with pytest.raises(ValueError):
        list(matched.matched({0: x}, {}))
