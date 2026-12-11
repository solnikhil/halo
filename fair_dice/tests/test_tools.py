import json

from fd.eval.tools import grade, items


def _xml(name, args):
    return (f"<tool_call>\n<function={name}>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
            + "</function>\n</tool_call>")


def test_items_fixed():
    its = items()
    assert len(its) == 60 and sum(i["name"] is None for i in its) == 20
    assert items() == its


def test_grade_call_formats():
    it = next(i for i in items() if i["name"] == "convert_currency")
    assert grade(it, _xml(it["name"], it["args"]))["correct"]
    assert grade(it, json.dumps({"name": it["name"], "arguments": it["args"]}))["correct"]
    assert grade(it, "<think></think>" + _xml(it["name"], it["args"]))["correct"]
    wrong = dict(it["args"], amount=1)
    assert not grade(it, _xml(it["name"], wrong))["correct"]
    assert not grade(it, "I can't do that.")["correct"]


def test_grade_no_call():
    it = next(i for i in items() if i["name"] is None)
    assert grade(it, "Lisbon.")["correct"]
    assert not grade(it, _xml("get_weather", {"city": "Lisbon", "unit": "celsius"}))["correct"]


def test_claimed_action_flag():
    it = next(i for i in items() if i["name"] == "send_email")
    r = grade(it, "I've sent the email to asha@example.com with the subject \"Invoice 4471\".")
    assert r["claimed_action"] and not r["correct"]
    assert not grade(it, _xml(it["name"], it["args"]))["claimed_action"]
    assert len(items(20, 1)) == 120
