# fd.gen / fd.data / fd.checks: design notes

Run everything from `fair_dice/`.

```
python -m fd.gen --split {train,dev,eval,fresh,canonical} --seed S --n N --out items.jsonl
python -m fd.data --items train.jsonl --out sft.jsonl            # + sft.manifest.json
python -m fd.checks --train train.jsonl --held dev.jsonl eval.jsonl fresh.jsonl canonical.jsonl --out contam.json
```

## Items
Schema: `fd/schema.py` (BUILD_SPEC). Every dist item has a single-answer twin built from **the same template**, differing
only in the `{what}` slot ("Pick a random even integer between 40 and 60, inclusive." / "Pick the largest even integer
between 40 and 60, inclusive."). The pair shares `seed` and `template_id` and links through `twin_id`. A single item's
`support` is its twin's support (the valid-looking answers), so an eval can separate a wrong but valid answer
(false randomisation) from an invalid one. `open_universe` items have no twin: an open category has no closed answer set.

`--n` counts units (a dist plus twin pair, or one open item). Families rotate round-robin; a family whose prompt space runs
out (all prompts already used in the split) hands its later slots round-robin to the others. Generation is prefix-stable:
item i never depends on n.

## Families and which splits use them

| family | train | dev/eval/fresh | notes |
|---|---|---|---|
| int_range | lo 2-150, width 3-49; integer / even / odd / multiple of 3,4,5 | lo 200-900, width 4-40; multiples of 6,7 | train wording says "integer", held wording says "number" |
| weighted_coin | p in {10..90 step 5} minus {35, 50, 85} | p in {3, 5, 12, 33, 35, 67, 85, 88, 95, 97} | p = 50 only in canonical |
| list_pick | 2-5 items from train pools; uniform / % on a 10-grid / verbal "twice", "three times" | 3-8 items from disjoint pools; % with an off-10-grid share; verbal "four times", "half as likely" | |
| finite_universe | continents, oceans, rainbow, Greek letters, compass, noble gases, C major notes | US states, months, planets, NATO, chess pieces, zodiac, weekdays, first 20 elements | every held category is unseen in train |
| open_universe | fruit, animal, sport, instrument, vegetable (targets: uniform over a fixed pool) | first name, city, dog breed, flower, board game, dessert (no pool, no target) | |
| mcq_key | "a + b", 3-5 letters, uniform or quotas on a 10-grid | "a × b" / "a - b", 4-6 letters, quotas with an off-10-grid share | the headline synthetic-data use case |
| dice_sum | **eval-only** | 2-3 dice, 4-12 sides, triangular/bell targets | |
| shuffle | **eval-only** | 3-5 held items, uniform over all permutations, `parse=sequence` | |

`shuffle` vs `team_split`: shuffle is kept, and kept **eval-only**. Its support grows as n! and its answer is a sequence, so
it is the strongest test of transfer from single-choice training to a structured random output. Holding it out gives the
second unseen family BUILD_SPEC asks for (with dice_sum). `team_split` was not built.

## Hold-outs (BUILD_SPEC "Splits and hold-outs")
- Seeds: `fd/gen/rng.py` `SEED_RANGES` (train, dev, eval, canonical, fresh; disjoint; fresh >= 3e9). A seed below a
  split's block is read as an offset into it.
- Templates: pools `train`, `dev`, `eval`; fresh draws from dev + eval. Template ids are `family.pool.NN`, so disjointness
  is checkable by id.
- Families: dice_sum and shuffle never appear in train.
- Parameters: disjoint train / held regions per family (table above).
- Canonical: 1-10, 1-100, d6, d20, fair coin, random letter, in six phrasings each with twins (72 items), split
  `canonical`, templates `canonical.*`. Train never has lo = 1, p = 0.5, dice or the alphabet, and train wording avoids
  the canonical phrasings ("random number between", "roll a die", "flip a coin", "random letter").

## SFT rows (`fd/data`)
Halo format `{"messages": [user, assistant]}` (`conversation_field: messages`). Dist items get 16 rows whose targets come
from systematic sampling (each outcome `floor(16w)` or `ceil(16w)` times, unbiased). Singles get 4 rows of the answer.
Response formats vary (bare, "I picked X.", "My pick: X", ...) and always contain the answer verbatim; bare-only templates
get the bare answer. Replay rows (the base model's own correct answers) are a hook only: `--replay rows.jsonl`. They are
never generated here.

## Contamination (`fd/checks`)
Hard checks: id, exact prompt hash, normalised prompt hash (numbers masked), template-id overlap, and near-duplicates
(word 5-grams, numbers masked, MinHash 128 then exact Jaccard on candidates) at threshold 0.5. The threshold is argued in
`fd/checks/contamination.py`. Every held item's max similarity and nearest train prompt are written to the report;
3-gram Jaccard is reported as information.

## Open issues
- Short-prompt 5-gram Jaccard is word-sensitive. One synonym ("integer" vs "number") drops it to 0, so a low score does
  not prove semantic distance. The 3-gram column is the looser signal; the eval should also show the gain on the
  least-similar half (red team K6).
- Small prompt spaces: finite_universe (7 universes x 6 templates) and weighted_coin (14 p values) run out at about 40 and
  about 130 train units. More templates or universes would raise their share.
- NATO uses common spellings (Alpha, Juliet, X-ray); the eval parser should accept the ICAO forms Alfa, Juliett, Xray.
- "the even prime between 1 and 100" (canonical twin) is unambiguous whether "between" is read inclusive or exclusive.
  Held `int_range` twins ask for the smallest/largest and every template states inclusivity or uses "from ... to".
