import json

from fd.data.tools import TOOLS, build
from fd.eval.tools import TOOLS as EVAL_TOOLS


def test_tool_rows_deterministic_and_shaped():
    rows = build(200, 0)
    assert rows == build(200, 0) and len(rows) == 200
    for r in rows:
        offered = {t["function"]["name"] for t in json.loads(r["tools"])}
        for m in r["messages"]:
            for c in m.get("tool_calls") or []:
                assert c["function"]["name"] in offered
                assert isinstance(json.loads(c["function"]["arguments"]), dict)


def test_training_tools_disjoint_from_eval_tools():
    assert not set(TOOLS) & {t["function"]["name"] for t in EVAL_TOOLS}
