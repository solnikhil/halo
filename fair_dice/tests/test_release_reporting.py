import json
from pathlib import Path

import pytest
from fd.eval.judge import load_open_results
from fd.eval.report import one_to_ten_counts


@pytest.mark.parametrize("folder,model,sevens", [("r3", "base", 1798), ("r4checks", "v3", 328)])
def test_chart_includes_all_seeds(folder, model, sevens):
    root = Path(__file__).resolve().parents[1] / "results" / folder
    results = [json.loads((root / f"{model}_eval_{i}.json").read_bytes()) for i in range(5)]
    counts = one_to_ten_counts(results)
    assert sum(counts.values()) == 3000
    assert counts["7"] == sevens
    with pytest.raises(ValueError):
        one_to_ten_counts(results[:-1])


def test_judge_input(tmp_path):
    path = tmp_path / "eval.json"
    data = {"per_prompt": [{"replies": ["answer"]}]}
    for doc in (data, {"open": data}):
        path.write_text(json.dumps(doc))
        assert load_open_results(path) == data
    path.write_text(json.dumps({"errors": {"open": "offline"}}))
    with pytest.raises(ValueError, match="offline"):
        load_open_results(path)
