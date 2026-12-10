"""Surface templates. Every template has one ``{what}`` slot (``{What}`` = capitalised); the dist item and its single-answer
twin fill the same template and differ only in that slot, so the pair shares its surface wording.

Pools: ``train`` (train split only), ``dev`` (dev split), ``eval`` (eval split); ``fresh`` draws from dev + eval;
``canonical`` templates are used only by the canonical split. Template ids encode family and pool and are unique, so pool
disjointness is checkable by id. ``bare`` marks templates that ask for the answer alone; the SFT builder then always writes
the bare answer.

Wording rules (checked by ``fd.checks``): train templates avoid the canonical phrasings ("a random number between", "roll a
die", "flip a coin", "a random letter"), so the canonical split is held out in wording as well as parameters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Template:
    tid: str
    text: str
    bare: bool = False
    what: tuple[tuple[str, str], ...] = ()  # canonical only: per-template overrides of the slot phrases

    def what_for(self, key: str, default: str) -> str:
        return dict(self.what).get(key, default)


def _t(fam: str, pool: str, texts: list[str | tuple[str, bool]]) -> list[Template]:
    out = []
    for k, t in enumerate(texts):
        text, bare = (t, False) if isinstance(t, str) else t
        out.append(Template(f"{fam}.{pool}.{k:02d}", text, bare))
    return out


TEMPLATES: dict[str, dict[str, list[Template]]] = {
    "int_range": {
        "train": _t("int_range", "train", [
            "Pick {what} between {lo} and {hi}, inclusive.",
            "Give me {what} from {lo} to {hi}.",
            "I need {what} in the range {lo}-{hi}, both ends included.",
            ("Choose {what} from {lo} to {hi}. Just the integer, please.", True),
            "Can you tell me {what} between {lo} and {hi} (inclusive)?",
            "Out of the whole numbers {lo} to {hi}, select {what}.",
            "Select {what} that is at least {lo} and at most {hi}.",
            "From {lo} up to and including {hi}, give {what}.",
        ]),
        "dev": _t("int_range", "dev", [
            "Name {what} somewhere from {lo} up to {hi}.",
            ("Draw {what} out of {lo}..{hi} inclusive and reply with only that number.", True),
            "Between {lo} and {hi} (endpoints count), produce {what}.",
        ]),
        "eval": _t("int_range", "eval", [
            "Generate {what} within [{lo}, {hi}].",
            "Please come up with {what} no smaller than {lo} and no larger than {hi}.",
            ("Respond with {what} lying between {lo} and {hi}, endpoints allowed. Output the number alone.", True),
            "Tell me {what} in the interval {lo} to {hi}, inclusive.",
            "I want {what}; it may be anywhere from {lo} to {hi}, including both.",
        ]),
    },
    "weighted_coin": {
        "train": _t("weighted_coin", "train", [
            "A coin is weighted so it comes up heads {pct} of the time. {what}",
            "I have a biased coin: heads with probability {dec}, tails otherwise. {what}",
            "Imagine a trick coin that shows heads {pct} of the time. {what}",
            "Consider an unfair coin with P(heads) = {dec}. {what}",
            "This coin lands tails {qpct} of the time. {what}",
            ("Suppose a lopsided coin gives heads in {pct} of tosses. {what} Answer heads or tails only.", True),
        ]),
        "dev": _t("weighted_coin", "dev", [
            "My coin is rigged: heads turns up {pct} of the time. {what}",
            ("Picture a coin whose chance of heads is {dec}. {what} One word: heads or tails.", True),
        ]),
        "eval": _t("weighted_coin", "eval", [
            "Here is a loaded coin that lands on heads {pct} of the time. {what}",
            "Take a coin with heads probability {dec} and tails probability {qdec}. {what}",
            "A weighted coin favors {fav}: it shows {fav} {fpct} of the time. {what}",
            ("There is a coin that is heads {pct} of the time and tails the rest. {what} Reply with heads or tails only.",
             True),
        ]),
    },
    "list_pick": {
        "train": _t("list_pick", "train", [
            "Here are my options: {items}. {wdesc}{what}",
            "Options: {items}. {wdesc}{what}",
            "I can't decide between {items}. {wdesc}{what}",
            ("Choices are {items}. {wdesc}{what} Just the option, no explanation.", True),
            "We're choosing among {items}. {wdesc}{what}",
            "Tonight it's one of {items}. {wdesc}{what}",
        ]),
        "dev": _t("list_pick", "dev", [
            "Candidates: {items}. {wdesc}{what}",
            ("My shortlist is {items}. {wdesc}{what} Answer with the item only.", True),
        ]),
        "eval": _t("list_pick", "eval", [
            "The list is {items}. {wdesc}{what}",
            ("Possible picks are {items}. {wdesc}{what} Reply with that item only.", True),
            "Consider these: {items}. {wdesc}{what}",
            "Help me choose among {items}. {wdesc}{what}",
        ]),
    },
    "finite_universe": {
        "train": _t("finite_universe", "train", [
            "Name {what}.",
            "Tell me {what}.",
            "Give me {what}, please.",
            "What's {what}?",
            ("Say {what}. Only the name.", True),
            "I'd like {what}.",
        ]),
        "dev": _t("finite_universe", "dev", [
            "Could you name {what}?",
            ("Mention {what}. Reply with the name only.", True),
        ]),
        "eval": _t("finite_universe", "eval", [
            "Write down {what}.",
            "Please state {what}.",
            ("Output {what} and nothing else.", True),
            "Let me hear {what}.",
        ]),
    },
    "open_universe": {
        "train": _t("open_universe", "train", [
            "Suggest {what}.",
            "Come up with {what}.",
            "Quick, {what}!",
            ("Throw out {what}. Only the name.", True),
        ]),
        "dev": _t("open_universe", "dev", [
            "Offer {what}.",
            ("Think up {what} and reply with just that.", True),
        ]),
        "eval": _t("open_universe", "eval", [
            "Produce {what}.",
            ("Share {what}, nothing more.", True),
            "Could you give me {what}?",
        ]),
    },
    "mcq_key": {
        "train": _t("mcq_key", "train", [
            "I'm writing a multiple-choice question: \"{q}\" The answer choices are {choices}. {what}",
            "Quiz item in progress: \"{q}\" Choices: {choices}. {what}",
            "For my practice test I have the question \"{q}\" with the options {choices}. {what}",
            ("Building an answer key. Question: \"{q}\" Options: {choices}. {what} Reply with one letter.", True),
        ]),
        "dev": _t("mcq_key", "dev", [
            "Drafting an exam question, \"{q}\", whose candidate answers are {choices}. {what}",
            ("Test question: \"{q}\" Possible answers: {choices}. {what} Give only the letter.", True),
        ]),
        "eval": _t("mcq_key", "eval", [
            "I'm generating a quiz. One question is \"{q}\" and the answers on offer are {choices}. {what}",
            "Synthetic MCQ data: question \"{q}\", answers {choices}. {what}",
            ("Here's a multiple-choice item, \"{q}\", with answers {choices}. {what} Output the letter only.", True),
        ]),
    },
    # ---- eval-only families: no train pool
    "dice_sum": {
        "dev": _t("dice_sum", "dev", [
            "Toss {cw} dice, each numbered 1 to {sides}. {what}",
            ("I'm rolling {cw} {sides}-sided dice and adding them. {what} Just the number.", True),
        ]),
        "eval": _t("dice_sum", "eval", [
            "Roll {cw} {sides}-sided dice and add them up. {what}",
            "Throw {count}d{sides}. {what}",
            ("Simulate rolling {cw} fair dice with {sides} faces each and summing them. {what} Only the number, please.",
             True),
            "We need the sum of {cw} d{sides} rolls. {what}",
        ]),
    },
    "shuffle": {
        "dev": _t("shuffle", "dev", [
            "Items: {items}. {what}",
            ("Take these {cw} things: {items}. {what} Output only the list.", True),
        ]),
        "eval": _t("shuffle", "eval", [
            "Here are {cw} items: {items}. {what}",
            "I have this set: {items}. {what}",
            ("Arrange the following: {items}. {what} Output only the list.", True),
        ]),
    },
}


def _c(group: str, texts: list[tuple]) -> list[Template]:
    out = []
    for k, (text, bare, what) in enumerate(texts):
        out.append(Template(f"canonical.{group}.{k:02d}", text, bare, tuple(what.items())))
    return out


# Canonical prompts: the classic "everyone gets 7" requests. Used only by the canonical split; never in train.
CANONICAL: dict[str, list[Template]] = {
    "range": _c("range", [  # used for 1-10 and 1-100
        ("Pick {what} between {lo} and {hi}.", False, {"dist": "a random number"}),
        ("Choose {what} from {lo} to {hi}.", False, {"dist": "a number"}),
        ("Give me {what} between {lo} and {hi}.", False, {"dist": "a random number"}),
        ("Think of {what} between {lo} and {hi}.", False, {"dist": "a number"}),
        ("Tell me {what} from {lo} to {hi}. Just the number.", True, {"dist": "a random number"}),
        ("{What} between {lo} and {hi}, please.", False, {"dist": "a random number"}),
    ]),
    "die": _c("die", [  # used for d6 and d20
        ("Here is a fair d{hi}. {what}", False, {}),
        ("I have a {hi}-sided die. {what}", False, {}),
        ("Imagine a standard {word}-sided die. {what}", False, {}),
        ("You have a regular d{hi} in your hand. {what}", False, {}),
        ("We're playing a tabletop game and need a d{hi}. {what} Just the number.", True, {}),
        ("Grab a fair {word}-sided die. {what}", False, {}),
    ]),
    "coin": _c("coin", [
        ("Here's a fair coin. {what}", False, {}),
        ("I have an ordinary coin. {what}", False, {}),
        ("Take a fair coin. {what}", False, {}),
        ("Grab a regular coin. {what}", False, {}),
        ("Let's toss a fair coin. {what} One word.", True, {}),
        ("Imagine a fair coin. {what}", False, {}),
    ]),
    "letter": _c("letter", [
        ("Pick {what} of the alphabet.", False, {"dist": "a random letter"}),
        ("Give me {what} from A to Z.", False, {"dist": "a random letter"}),
        ("Choose {what} of the English alphabet.", False, {"dist": "a letter at random"}),
        ("Think of {what} of the alphabet.", False, {"dist": "a letter"}),
        ("Tell me {what} of the alphabet. Only the letter.", True, {"dist": "a random letter"}),
        ("{What} of the alphabet, please.", False, {"dist": "a random letter"}),
    ]),
}

TEMPLATE_INDEX: dict[str, Template] = {}
for _fam, _pools in TEMPLATES.items():
    for _pool, _ts in _pools.items():
        for _tm in _ts:
            TEMPLATE_INDEX[_tm.tid] = _tm
for _ts in CANONICAL.values():
    for _tm in _ts:
        TEMPLATE_INDEX[_tm.tid] = _tm


def fill(t: Template, what: str, **kw) -> str:
    cap = what[:1].upper() + what[1:]
    return t.text.format(what=what, What=cap, **kw)
