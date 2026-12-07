"""Writes tests/golden_hashes.json: sha256 of the byte output of ``gen`` per (family, split). Run under one Python, verified under
another (test_generator.py::test_golden_bytes) to prove byte-stability across CPython versions."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cy.generator import dumps_row, generate, to_row  # noqa: E402

F4_POOL = [
    {"question_id": f"q{i}", "question": f"Pool question number {i}?", "options": [f"opt{i}-{j}" for j in range(6 + i % 4)],
     "answer": "ABCDEF"[i % 6]} for i in range(50)
]
CASES = [("F1", "train", 0), ("F1b", "train", 500), ("F3", "train", 1000), ("F1", "fresh", 3 * 10**9),
         ("F1b", "fresh", 3 * 10**9 + 5000), ("F3", "fresh", 3 * 10**9 + 9000), ("F4", "eval", 2 * 10**9)]


def digest(fam, split, start, n=300):
    items = generate(fam, split, start, n, f4_rows=F4_POOL if fam == "F4" else None)
    blob = "\n".join(dumps_row(to_row(i)) for i in items).encode()
    return hashlib.sha256(blob).hexdigest()


if __name__ == "__main__":
    out = {f"{f}/{s}/{a}": digest(f, s, a) for f, s, a in CASES}
    Path(__file__).with_name("golden_hashes.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(sys.version.split()[0], json.dumps(out, indent=1))
