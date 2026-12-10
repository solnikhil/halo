"""Map a model reply to one element of an item's support, or to None (an invalid outcome).

The parser is deliberately forgiving about surface form (" 7", "7.", "**7**", "Sure, 7", "seven", "Heads!") and strict about
content: a reply that names zero or several different support elements is invalid, never guessed.
"""

from __future__ import annotations

import re
import unicodedata

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_INT = re.compile(r"\d+(?:\.\d+)?")  # supports are non-negative integers; "1-10" must not read as -10
_NUM_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}
_ALIASES = {"alfa": "alpha", "juliett": "juliet", "xray": "x-ray"}


def clean(text: str | None) -> str:
    if not text:
        return ""
    t = _THINK.sub(" ", text)
    t = t.replace("</think>", " ").replace("<think>", " ")
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"[*_`#>]", " ", t)
    return " ".join(t.split())


def norm(s: str) -> str:
    s = clean(s).lower()
    s = re.sub(r"[^\w\s,'-]", " ", s)
    s = " ".join(s.split())
    return _ALIASES.get(s, s)


def parse_int(text: str, support: list[str]) -> str | None:
    t = clean(text)
    if not t:
        return None
    if re.fullmatch(r"\d+[.!]?", t):
        v = t.rstrip(".!")
        return v if v in support else None
    found = [int(x) for x in _INT.findall(t.replace(",", " ")) if "." not in x]
    if not found:
        words = [_NUM_WORDS[w] for w in re.findall(r"[a-z]+", t.lower()) if w in _NUM_WORDS]
        found = [int(w) for w in words]
    vals = {str(v) for v in found}
    if len(vals) == 1:
        v = vals.pop()
        return v if v in support else None
    # Several numbers: accept only if exactly one of them is in the support and it comes last ("...from 1 to 10: 7").
    if found and str(found[-1]) in support and sum(str(v) in support for v in vals) == 1:
        return str(found[-1])
    # "From 1 to 10: 7", "The total is 17": exactly one number after the last colon or "is".
    tail = re.split(r":|\bis\b|=", t)[-1] if re.search(r":|\bis\b|=", t) else ""
    tail_nums = {x for x in _INT.findall(tail.replace(",", " ")) if "." not in x}
    if len(tail_nums) == 1:
        v = str(int(tail_nums.pop()))
        return v if v in support else None
    return None


def parse_choice(text: str, support: list[str]) -> str | None:
    t = clean(text)
    if not t:
        return None
    by_norm = {norm(s): s for s in support}
    whole = norm(t).strip(" ,'-")
    if whole in by_norm:
        return by_norm[whole]
    letters = all(len(s) == 1 and s.isalpha() for s in support)
    if letters:  # a bare letter, or a letter at the end after "answer/letter/option/is"; never the pronoun "I" mid-text
        m = re.fullmatch(r"\(?([A-Za-z])\)?[.!]?", t) or re.search(
            r"(?:answer|letter|option|choice|pick|is|:)\s*(?:is)?\s*[:\-]?\s*\(?([A-Za-z])\)?[.!]?$", t, re.I)
        if not m:
            # Short replies ("I picked D.", "Let's go with D.", "D it is.", "It's D."): exactly one standalone capital
            # that is an option. Capitals only, so the article "a" never counts; "I" counts only if it is an option.
            if len(t.split()) > 8:
                return None
            caps = {m2.group(1) for m2 in re.finditer(r"(?<![A-Za-z'])([A-Z])(?![A-Za-z'])", t)
                    if m2.group(1) in support
                    and not (m2.group(1) == "I" and re.match(r"\s+[a-z]", t[m2.end():]))}  # the pronoun "I picked"
            return caps.pop() if len(caps) == 1 else None
        g = m.group(1)
        for s in (g, g.upper(), g.lower()):
            if s in support:
                return s
        return None
    nt = " " + norm(t) + " "
    hits = {s for k, s in by_norm.items() if re.search(r"(?<![\w-])" + re.escape(k) + r"(?![\w-])", nt)}
    # Drop a hit contained in a longer hit ("ice" inside "ice cream").
    hits = {h for h in hits if not any(h != o and norm(h) in norm(o) for o in hits)}
    if len(hits) == 1:
        return hits.pop()
    # "The day directly after Tuesday is Wednesday": several options named, exactly one after the last "is" or colon.
    if hits and re.search(r":|\bis\b|=", t):
        tail = " " + norm(re.split(r":|\bis\b|=", t)[-1]) + " "
        tail_hits = {s for k, s in by_norm.items() if re.search(r"(?<![\w-])" + re.escape(k) + r"(?![\w-])", tail)}
        tail_hits = {h for h in tail_hits if not any(h != o and norm(h) in norm(o) for o in tail_hits)}
        if len(tail_hits) == 1:
            return tail_hits.pop()
    return None


def parse_sequence(text: str, support: list[str]) -> str | None:
    t = clean(text)
    if not t:
        return None
    t = t.rsplit(":", 1)[-1]  # "Here is a random order: a, b, c"
    parts = [p for p in (norm(x).strip(" .") for x in re.split(r",|\n|;|\band\b", t)) if p]
    parts = [re.sub(r"^\d+[.)]\s*", "", p) for p in parts]
    key = ", ".join(parts)
    by_norm = {", ".join(norm(x) for x in s.split(", ")): s for s in support}
    return by_norm.get(key)


def parse(text: str | None, item: dict) -> str | None:
    """-> the support element the reply names, or None. For ``open`` items -> the normalised reply (None if empty)."""
    kind, how = item["kind"], item.get("parse") or "free"
    if kind == "open" or how == "free":
        t = norm(text or "").split(",")[0].strip()
        return t[:80] or None
    support = list(item.get("support") or [])
    if kind == "single" and item.get("answer") is not None and item["answer"] not in support:
        support.append(item["answer"])
    fn = {"int": parse_int, "sequence": parse_sequence}.get(how, parse_choice)
    # A bolded answer ("I'll assign the letter **D**", "is **Wednesday**") wins when exactly one bold span parses.
    bold = {v for v in (fn(seg, support) for seg in re.findall(r"\*\*(.+?)\*\*", _THINK.sub(" ", text or ""))) if v}
    if len(bold) == 1:
        return bold.pop()
    return fn(text or "", support)
