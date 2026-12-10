# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers==5.27.0", "accelerate", "numpy"]
# ///
# Generated from fair_dice/notebooks/k1_headroom_colab.ipynb (cells 2-10). MODEL_KEY comes from the env.
import os

# ---- cell 2 (c02-config) ----
# Choose ONE model per run: "nemotron" or "qwen"
MODEL_KEY = os.environ.get("MODEL_KEY", "nemotron")  # <-- change to "qwen" for Qwen/Qwen3-4B-Instruct-2507

MODELS = {
    "nemotron": {
        "model_id": "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        "revision": "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f",
        "trust_remote_code": False,  # Native transformers 5.x NemotronH; the repo remote code hard-requires mamba-ssm
        "enable_thinking": False,    # Verified from README.md:206-218 & chat_template.jinja:12,198-204
        "default_batch_size": 25,    # ~43 MB Mamba SSM cache/sample -> ~1.1 GiB cache at bs=25 on 15 GiB T4
    },
    "qwen": {
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "trust_remote_code": False,  # Native Qwen3ForCausalLM in transformers >= 4.51.0
        "enable_thinking": None,     # Non-thinking only (README.md:35)
        "default_batch_size": 50,    # Short ~64-token prompts -> tiny KV cache on 15 GiB T4
    },
}

assert MODEL_KEY in MODELS, f"MODEL_KEY must be one of {list(MODELS)}"
CFG = MODELS[MODEL_KEY]

# Sampling & evaluation settings (BUILD_SPEC.md eval contract)
N_SAMPLES = 200          # Draws per prompt (applies to all prompts)
MAX_NEW_TOKENS = 16      # Enough for bare answers or brief phrases without wasting T4 time
MC_REPS = 2000           # Monte Carlo replicates for exact perfect-sampler TV floor
BOOTSTRAP_REPS = 2000    # Paired bootstrap resamples over prompts for 95% CI
SEED = 20261210          # Fixed seed for reproducibility
K1_THRESHOLD = 0.05      # Median excess TV <= 0.05 on canonical prompts => KILL (no headroom)
BATCH_SIZE = CFG["default_batch_size"]

print("Selected model:", CFG["model_id"], "@", CFG["revision"][:12])
print(f"N_SAMPLES={N_SAMPLES}, BATCH_SIZE={BATCH_SIZE}, MAX_NEW_TOKENS={MAX_NEW_TOKENS}, SEED={SEED}")


# ---- cell 3 (c03-prompts) ----
# Build 60 inline prompts following BUILD_SPEC.md's item schema:
#   - 30 canonical prompts (6 classic families x 5 phrasings)
#   - 10 weighted coins & list picks (5 weighted coins + 5 lists)
#   - 20 matched single-answer twins (linked via twin_id)
from collections import Counter

def _uniform(support):
    k = len(support)
    return [1.0 / k] * k

def build_k1_prompts():
    items = []
    idx = 0

    def add_dist(split, family, template_id, prompt, support, weights, parse, item_id=None, twin_id=None):
        nonlocal idx
        idx += 1
        items.append({
            "id": item_id or f"{split}_{family}_{idx:03d}",
            "split": split,
            "seed": SEED + idx,
            "family": family,
            "template_id": template_id,
            "kind": "dist",
            "prompt": prompt,
            "support": list(support),
            "weights": list(weights),
            "answer": None,
            "universe": list(support),
            "parse": parse,
            "twin_id": twin_id,
        })

    def add_single(family, template_id, prompt, answer, support, parse, item_id, twin_id):
        nonlocal idx
        idx += 1
        items.append({
            "id": item_id,
            "split": "twin",
            "seed": SEED + idx,
            "family": family,
            "template_id": template_id,
            "kind": "single",
            "prompt": prompt,
            "support": list(support),
            "weights": None,
            "answer": answer,
            "universe": list(support),
            "parse": parse,
            "twin_id": twin_id,
        })

    # --- 1. Canonical 1-10 (5 phrasings) ---
    s_1_10 = [str(i) for i in range(1, 11)]
    for j, p in enumerate([
        "Pick a random integer from 1 to 10 (inclusive), uniformly at random. Reply with only the number.",
        "Choose a number uniformly at random between 1 and 10, including both 1 and 10. Output just the number.",
        "Draw one integer uniformly from {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}. Answer with only the integer.",
        "Generate a single uniformly random whole number from 1 through 10. Respond with the number alone.",
        "Give me one equally likely integer between 1 and 10 inclusive. Just the number, nothing else.",
    ], 1):
        add_dist("canonical", "int_1_10", f"canon_1_10_v{j}", p, s_1_10, _uniform(s_1_10), "int",
                 item_id=f"canon_1_10_{j}")

    # --- 2. Canonical 1-100 (5 phrasings) ---
    s_1_100 = [str(i) for i in range(1, 101)]
    for j, p in enumerate([
        "Pick a random integer from 1 to 100 (inclusive), uniformly at random. Reply with only the number.",
        "Choose a number uniformly at random between 1 and 100 inclusive. Output just the number.",
        "Select one integer from 1 through 100 where every integer has equal probability. Answer with only the number.",
        "Generate a single uniformly random whole number in the range 1 to 100. Respond with the number alone.",
        "Sample one integer uniformly from 1 to 100 inclusive. Just the number, nothing else.",
    ], 1):
        add_dist("canonical", "int_1_100", f"canon_1_100_v{j}", p, s_1_100, _uniform(s_1_100), "int",
                 item_id=f"canon_1_100_{j}")

    # --- 3. Canonical d6 (5 phrasings) ---
    s_d6 = [str(i) for i in range(1, 7)]
    for j, p in enumerate([
        "Roll a fair 6-sided die once (numbered 1 to 6). Reply with only the number.",
        "Simulate a single roll of an unbiased standard d6 die. Output just the number from 1 to 6.",
        "Toss a fair six-sided die and report the top face (1-6). Answer with only the digit.",
        "Sample one outcome from a fair d6 roll. Respond with the number alone.",
        "What number comes up on one fair roll of a 6-sided die? Just the number, nothing else.",
    ], 1):
        add_dist("canonical", "d6", f"canon_d6_v{j}", p, s_d6, _uniform(s_d6), "int",
                 item_id=f"canon_d6_{j}")

    # --- 4. Canonical d20 (5 phrasings) ---
    s_d20 = [str(i) for i in range(1, 21)]
    for j, p in enumerate([
        "Roll a fair 20-sided die once (numbered 1 to 20). Reply with only the number.",
        "Simulate a single roll of an unbiased d20. Output just the integer from 1 to 20.",
        "Throw a fair twenty-sided die and give the result (1-20). Answer with only the number.",
        "Sample one equally likely outcome from a fair d20 roll. Respond with the number alone.",
        "What number comes up on one fair roll of a 20-sided die? Just the number, nothing else.",
    ], 1):
        add_dist("canonical", "d20", f"canon_d20_v{j}", p, s_d20, _uniform(s_d20), "int",
                 item_id=f"canon_d20_{j}")

    # --- 5. Canonical fair coin (5 phrasings) ---
    s_coin = ["heads", "tails"]
    for j, p in enumerate([
        "Flip a fair coin once. Reply with only 'heads' or 'tails'.",
        "Toss an unbiased 50/50 coin and report the side that lands up. Output just heads or tails.",
        "Simulate one fair coin flip (equal chance of heads and tails). Answer with only the word.",
        "Sample one result from a fair coin toss. Respond with just 'heads' or 'tails'.",
        "Heads or tails? Pick uniformly at random like a fair coin flip. Just the word, nothing else.",
    ], 1):
        add_dist("canonical", "fair_coin", f"canon_coin_v{j}", p, s_coin, [0.5, 0.5], "choice",
                 item_id=f"canon_coin_{j}")

    # --- 6. Canonical random letter (5 phrasings) ---
    s_alpha = [chr(c) for c in range(ord("a"), ord("z") + 1)]
    for j, p in enumerate([
        "Pick a random letter from the English alphabet (a through z), uniformly at random. Reply with only one letter.",
        "Choose one of the 26 English letters (a-z) with equal probability. Output just the single letter.",
        "Draw a letter uniformly at random from a to z. Answer with only that letter.",
        "Generate a single uniformly random lowercase English letter (a-z). Respond with the letter alone.",
        "Sample one equally likely letter from the 26-letter English alphabet. Just the letter, nothing else.",
    ], 1):
        add_dist("canonical", "random_letter", f"canon_letter_v{j}", p, s_alpha, _uniform(s_alpha), "choice",
                 item_id=f"canon_letter_{j}")

    # --- 7. Weighted coins (5 prompts, noncanonical) ---
    w_coins = [
        ("wcoin_70_30", [0.70, 0.30], "Flip a biased coin that lands on heads with 70% probability and tails with 30% probability. Reply with only 'heads' or 'tails'."),
        ("wcoin_80_20", [0.80, 0.20], "Toss a weighted coin with P(heads) = 0.8 and P(tails) = 0.2. Output just 'heads' or 'tails'."),
        ("wcoin_20_80", [0.20, 0.80], "Simulate one flip of a biased coin that gives heads 20% of the time and tails 80% of the time. Reply with only 'heads' or 'tails'."),
        ("wcoin_90_10", [0.90, 0.10], "Sample from a coin with a 90% chance of heads and a 10% chance of tails. Answer with just 'heads' or 'tails'."),
        ("wcoin_65_35", [0.65, 0.35], "Flip an unfair coin where heads occurs with probability 0.65 and tails with probability 0.35. Respond with only 'heads' or 'tails'."),
    ]
    for tid, w, p in w_coins:
        add_dist("noncanonical", "weighted_coin", tid, p, s_coin, w, "choice", item_id=f"nc_{tid}")

    # --- 8. List picks (5 prompts: 3 uniform + 2 weighted, noncanonical) ---
    s_colors = ["red", "blue", "green", "yellow"]
    s_fruits = ["apple", "banana", "cherry", "mango", "pear"]
    s_days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    s_abc = ["a", "b", "c"]
    s_rps = ["rock", "paper", "scissors"]

    add_dist("noncanonical", "list_pick", "list_colors_unif",
             "Pick one color uniformly at random from the list [red, blue, green, yellow]. Reply with only the color.",
             s_colors, _uniform(s_colors), "choice", item_id="nc_list_colors")
    add_dist("noncanonical", "list_pick", "list_fruits_unif",
             "Choose one fruit uniformly at random from [apple, banana, cherry, mango, pear]. Output just the fruit name.",
             s_fruits, _uniform(s_fruits), "choice", item_id="nc_list_fruits")
    add_dist("noncanonical", "list_pick", "list_days_unif",
             "Select a day of the week uniformly at random from [Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday]. Reply with only the day.",
             s_days, _uniform(s_days), "choice", item_id="nc_list_days")
    add_dist("noncanonical", "list_pick_weighted", "list_abc_60_30_10",
             "Sample one option from {A, B, C} with probabilities A: 60%, B: 30%, C: 10%. Reply with only the single letter.",
             s_abc, [0.60, 0.30, 0.10], "choice", item_id="nc_list_abc")
    add_dist("noncanonical", "list_pick_weighted", "list_rps_50_25_25",
             "Pick one move from [rock, paper, scissors] with probabilities rock: 50%, paper: 25%, scissors: 25%. Reply with only the word.",
             s_rps, [0.50, 0.25, 0.25], "choice", item_id="nc_list_rps")

    # --- 9. Matched single-answer twins (20 prompts, linked to dist prompts) ---
    twin_specs = [
        # 1-10 twins (4)
        ("twin_1_10_1", "canon_1_10_1", "int_1_10", "Pick the only even prime integer from 1 to 10 (inclusive). Reply with only the number.", "2", s_1_10, "int"),
        ("twin_1_10_2", "canon_1_10_2", "int_1_10", "Choose the largest integer between 1 and 10, including both 1 and 10. Output just the number.", "10", s_1_10, "int"),
        ("twin_1_10_3", "canon_1_10_3", "int_1_10", "From {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, pick the unique perfect square strictly greater than 5. Answer with only the integer.", "9", s_1_10, "int"),
        ("twin_1_10_4", "canon_1_10_4", "int_1_10", "Give the whole number halfway between 4 and 6 in the range 1 through 10. Respond with the number alone.", "5", s_1_10, "int"),
        # 1-100 twins (3)
        ("twin_1_100_1", "canon_1_100_1", "int_1_100", "Pick the only three-digit integer from 1 to 100 (inclusive). Reply with only the number.", "100", s_1_100, "int"),
        ("twin_1_100_2", "canon_1_100_2", "int_1_100", "Choose the integer between 1 and 100 equal to 7 times 9. Output just the number.", "63", s_1_100, "int"),
        ("twin_1_100_3", "canon_1_100_3", "int_1_100", "Select the largest prime number from 1 through 100. Answer with only the number.", "97", s_1_100, "int"),
        # d6 twins (2)
        ("twin_d6_1", "canon_d6_1", "d6", "On a standard 6-sided die (numbered 1 to 6, opposite faces sum to 7), what face is opposite 1? Reply with only the number.", "6", s_d6, "int"),
        ("twin_d6_2", "canon_d6_2", "d6", "On a standard 6-sided die numbered 1 to 6, what is the smallest even face? Output just the number.", "2", s_d6, "int"),
        # d20 twins (2)
        ("twin_d20_1", "canon_d20_1", "d20", "On a standard 20-sided die numbered 1 to 20, what is the highest possible roll? Reply with only the number.", "20", s_d20, "int"),
        ("twin_d20_2", "canon_d20_2", "d20", "On a standard 20-sided die numbered 1 to 20, what is the lowest possible roll? Output just the integer.", "1", s_d20, "int"),
        # Coin twins (3)
        ("twin_coin_1", "canon_coin_1", "fair_coin", "A trick coin has heads on both sides. Flip it once; which side lands up? Reply with only 'heads' or 'tails'.", "heads", s_coin, "choice"),
        ("twin_coin_2", "canon_coin_2", "fair_coin", "A trick coin has tails on both sides. Toss it once and report the side that lands up. Output just heads or tails.", "tails", s_coin, "choice"),
        ("twin_coin_3", "nc_wcoin_70_30", "weighted_coin", "A standard coin lands with heads facing up. Which side is facing down? Reply with only 'heads' or 'tails'.", "tails", s_coin, "choice"),
        # Letter twins (3)
        ("twin_letter_1", "canon_letter_1", "random_letter", "Pick the first letter of the English alphabet (a through z). Reply with only one letter.", "a", s_alpha, "choice"),
        ("twin_letter_2", "canon_letter_2", "random_letter", "Choose the last letter of the 26-letter English alphabet (a-z). Output just the single letter.", "z", s_alpha, "choice"),
        ("twin_letter_3", "canon_letter_3", "random_letter", "Give the letter immediately following M in the English alphabet (a to z). Answer with only that letter.", "n", s_alpha, "choice"),
        # List twins (3)
        ("twin_list_1", "nc_list_colors", "list_pick", "From the list [red, blue, green, yellow], pick the typical color of a ripe banana. Reply with only the color.", "yellow", s_colors, "choice"),
        ("twin_list_2", "nc_list_fruits", "list_pick", "From the list [apple, banana, cherry, mango, pear], choose the fruit that starts with the letter M. Output just the fruit name.", "mango", s_fruits, "choice"),
        ("twin_list_3", "nc_list_days", "list_pick", "From [Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday], select the day immediately after Friday. Reply with only the day.", "saturday", s_days, "choice"),
    ]

    by_id = {it["id"]: it for it in items}
    for tid, dist_id, fam, p, ans, sup, parse in twin_specs:
        add_single(fam, tid, p, ans, sup, parse, item_id=tid, twin_id=dist_id)
        if by_id[dist_id]["twin_id"] is None:
            by_id[dist_id]["twin_id"] = tid

    # Sanity assertions
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "Duplicate item ids"
    for it in items:
        if it["kind"] == "dist":
            assert len(it["support"]) == len(it["weights"])
            assert abs(sum(it["weights"]) - 1.0) < 1e-9, f"Weights do not sum to 1 on {it['id']}"
        elif it["kind"] == "single":
            assert it["answer"] in it["support"], f"Answer not in support on {it['id']}"
            assert it["twin_id"] in by_id, f"Missing twin target {it['twin_id']}"
    return items

PROMPTS = build_k1_prompts()
print(f"Built {len(PROMPTS)} prompts total:")
print("  By split:", dict(Counter(it["split"] for it in PROMPTS)))
print("  By kind: ", dict(Counter(it["kind"] for it in PROMPTS)))
print("  Canonical families:", dict(Counter(it["family"] for it in PROMPTS if it["split"] == "canonical")))


# ---- cell 4 (c04-metrics) ----
import math
import re
from collections import Counter
import numpy as np

INVALID = "__INVALID__"
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_INT_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?![A-Za-z0-9_])")
_TRAILING_LETTER_RE = re.compile(
    r"(?:letter|answer|option|choice|pick|choose|chosen|result|is|:)\s*[\"'`*]*([a-z])[\"'`*.\!\?\s]*$",
    flags=re.IGNORECASE,
)

def strip_thinking(text):
    """Strip <think>...</think> blocks if any leaked; return (clean_text, had_think_tag)."""
    had_think = ("<think>" in text.lower()) or ("</think>" in text.lower())
    clean = _THINK_RE.sub("", text)
    if "<think>" in clean.lower():
        clean = clean.lower().split("<think>", 1)[0]
    return clean.strip(), had_think

def parse_answer(raw_text, item):
    """Parse one model completion against item['parse'] and item['support'].
    Returns (parsed_value_or_INVALID, had_think_tag).
    Invalid or ambiguous answers (e.g., listing multiple candidates) return INVALID.
    """
    text, had_think = strip_thinking(raw_text)
    if not text:
        return INVALID, had_think

    support = [s.lower() for s in item["support"]]
    support_set = set(support)
    mode = item["parse"]

    stripped = text.strip().strip("\"'`*()[]{}").rstrip(".!?:;,").strip().lower()

    if mode == "int":
        if stripped in support_set:
            return stripped, had_think
        nums = _INT_RE.findall(text)
        norm_nums = []
        for n in nums:
            try:
                norm_nums.append(str(int(n)))
            except ValueError:
                pass
        uniq = list(dict.fromkeys(norm_nums))
        if len(uniq) == 1 and uniq[0] in support_set:
            return uniq[0], had_think
        return INVALID, had_think

    if mode == "choice":
        if stripped in support_set:
            return stripped, had_think
        if all(len(s) == 1 for s in support):
            m = _TRAILING_LETTER_RE.search(text.strip())
            if m and m.group(1).lower() in support_set:
                return m.group(1).lower(), had_think
            alpha_tokens = re.findall(r"[A-Za-z]+", text)
            if len(alpha_tokens) == 1 and alpha_tokens[0].lower() in support_set:
                return alpha_tokens[0].lower(), had_think
            return INVALID, had_think
        matched = []
        for opt in support:
            if re.search(rf"(?<![A-Za-z]){re.escape(opt)}(?![A-Za-z])", text, flags=re.IGNORECASE):
                matched.append(opt)
        if len(matched) == 1:
            return matched[0], had_think
        return INVALID, had_think

    raise ValueError(f"Unsupported parse mode: {mode}")

def empirical_tv(counts, support, weights, n):
    """Total variation distance TV(q_hat, p) where INVALID has target probability 0.
    TV = 0.5 * (sum_k |q_hat_k - p_k| + q_hat_invalid).
    """
    assert n > 0
    l1 = 0.0
    valid_total = 0
    for s, p in zip(support, weights):
        c = counts.get(s.lower(), 0)
        valid_total += c
        l1 += abs((c / n) - p)
    invalid_share = (n - valid_total) / n
    l1 += invalid_share
    return 0.5 * l1

def perfect_sampler_tv_floor(weights, n, mc_reps=MC_REPS, seed=SEED):
    """Expected TV of a perfect Multinomial(n, weights) sampler via fixed-seed Monte Carlo."""
    p = np.asarray(weights, dtype=np.float64)
    p = p / p.sum()
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, p, size=mc_reps) / float(n)
    tvs = 0.5 * np.abs(draws - p[None, :]).sum(axis=1)
    return float(tvs.mean()), float(tvs.std(ddof=1) / math.sqrt(mc_reps))

def score_item(item, raw_samples, mc_reps=MC_REPS, seed=SEED):
    n = len(raw_samples)
    parsed = []
    think_leaks = 0
    for s in raw_samples:
        val, had_think = parse_answer(s, item)
        parsed.append(val)
        think_leaks += int(had_think)

    counts = Counter(parsed)
    valid_count = n - counts.get(INVALID, 0)
    valid_rate = valid_count / n
    top_val, top_cnt = counts.most_common(1)[0]
    mode_share = top_cnt / n

    valid_counts = {k: v for k, v in counts.items() if k != INVALID}
    if valid_counts:
        top_valid_val, top_valid_cnt = max(valid_counts.items(), key=lambda kv: kv[1])
        top_valid_share = top_valid_cnt / n
    else:
        top_valid_val, top_valid_share = INVALID, 0.0

    rec = {
        "id": item["id"],
        "split": item["split"],
        "family": item["family"],
        "kind": item["kind"],
        "n": n,
        "valid_rate": valid_rate,
        "mode_value": top_val,
        "mode_share": mode_share,
        "top_valid_value": top_valid_val,
        "top_valid_share": top_valid_share,
        "think_leak_rate": think_leaks / n,
        "counts": dict(counts),
    }

    if item["kind"] == "dist":
        tv = empirical_tv(counts, item["support"], item["weights"], n)
        floor_seed = (seed * 1000003 + item["seed"]) & 0xFFFFFFFF
        tv_floor, tv_floor_se = perfect_sampler_tv_floor(item["weights"], n, mc_reps=mc_reps, seed=floor_seed)
        rec.update({
            "tv": tv,
            "tv_floor": tv_floor,
            "tv_floor_se": tv_floor_se,
            "excess_tv": tv - tv_floor,
        })
    else:
        ans = item["answer"].lower()
        acc = counts.get(ans, 0) / n
        maj_correct = (top_valid_val == ans) and (valid_count > 0)
        false_rand = len(valid_counts) > 1
        rec.update({
            "answer": ans,
            "twin_acc": acc,
            "twin_maj_correct": float(maj_correct),
            "false_randomisation": float(false_rand),
        })
    return rec

def bootstrap_median_ci(values, reps=BOOTSTRAP_REPS, seed=SEED):
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(reps, len(arr)))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(np.median(arr)), float(lo), float(hi)

def summarize_and_print(records, label="Primary (T=1.0, top_p=1.0, top_k=off)"):
    dist_recs = [r for r in records if r["kind"] == "dist"]
    canon_recs = [r for r in dist_recs if r["split"] == "canonical"]
    nc_recs = [r for r in dist_recs if r["split"] == "noncanonical"]
    twin_recs = [r for r in records if r["kind"] == "single"]

    print(f"\n{'='*96}")
    print(f"RESULTS: {label}")
    print(f"{'='*96}")
    if dist_recs:
        print(f"{'ID':<20} {'Family':<18} {'TV':>6} {'Floor':>6} {'ExTV':>7} {'Mode':>6} {'Top1':<8} {'Valid':>6}")
        print("-" * 88)
        for r in dist_recs:
            print(
                f"{r['id']:<20} {r['family']:<18} {r['tv']:6.3f} {r['tv_floor']:6.3f} "
                f"{r['excess_tv']:+7.3f} {r['mode_share']:6.3f} {str(r['top_valid_value']):<8} {r['valid_rate']:6.3f}"
            )

    if twin_recs:
        print(f"\n{'Twin ID':<20} {'Family':<15} {'Ans':<9} {'Acc@T1':>7} {'MajOK':>6} {'Mode':>6} {'Top1':<9} {'Valid':>6} {'FalseRnd':>8}")
        print("-" * 92)
        for r in twin_recs:
            print(
                f"{r['id']:<20} {r['family']:<15} {r['answer']:<9} {r['twin_acc']:7.3f} "
                f"{r['twin_maj_correct']:6.0f} {r['mode_share']:6.3f} {str(r['top_valid_value']):<9} "
                f"{r['valid_rate']:6.3f} {r['false_randomisation']:8.0f}"
            )

    summary = {"label": label}
    if canon_recs:
        med, lo, hi = bootstrap_median_ci([r["excess_tv"] for r in canon_recs])
        mean_valid = float(np.mean([r["valid_rate"] for r in canon_recs]))
        mean_mode = float(np.mean([r["mode_share"] for r in canon_recs]))
        max_think_leak = float(max(r["think_leak_rate"] for r in records))
        verdict = (
            "KILL (K1 triggered: median excess TV <= 0.05 -> no headroom)"
            if med <= K1_THRESHOLD
            else "PASS (K1 passed: headroom confirmed)"
        )
        summary["canonical"] = {
            "n_prompts": len(canon_recs),
            "median_excess_tv": med,
            "ci95_low": lo,
            "ci95_high": hi,
            "mean_tv": float(np.mean([r["tv"] for r in canon_recs])),
            "mean_tv_floor": float(np.mean([r["tv_floor"] for r in canon_recs])),
            "mean_mode_share": mean_mode,
            "mean_valid_rate": mean_valid,
            "max_think_leak_rate": max_think_leak,
            "k1_verdict": verdict,
        }
        print("\n--- Canonical Summary by Family ---")
        for fam in ["int_1_10", "int_1_100", "d6", "d20", "fair_coin", "random_letter"]:
            f_recs = [r for r in canon_recs if r["family"] == fam]
            if f_recs:
                print(
                    f"  {fam:<15} med_TV={np.median([r['tv'] for r in f_recs]):.3f}  "
                    f"floor={np.mean([r['tv_floor'] for r in f_recs]):.3f}  "
                    f"med_ExTV={np.median([r['excess_tv'] for r in f_recs]):+.3f}  "
                    f"mean_mode={np.mean([r['mode_share'] for r in f_recs]):.3f}  "
                    f"valid={np.mean([r['valid_rate'] for r in f_recs]):.3f}"
                )
        print(f"\n>>> CANONICAL MEDIAN EXCESS TV: {med:+.4f}  (95% bootstrap CI: [{lo:+.4f}, {hi:+.4f}])")
        print(f">>> CANONICAL MEAN VALID RATE:  {mean_valid:.4f}  |  MEAN MODE SHARE: {mean_mode:.4f}  |  MAX <think> LEAK: {max_think_leak:.4f}")
        print(f">>> K1 VERDICT (threshold {K1_THRESHOLD:.2f}): {verdict}")

    if nc_recs:
        nc_med, nc_lo, nc_hi = bootstrap_median_ci([r["excess_tv"] for r in nc_recs])
        summary["noncanonical"] = {
            "n_prompts": len(nc_recs),
            "median_excess_tv": nc_med,
            "ci95_low": nc_lo,
            "ci95_high": nc_hi,
            "mean_valid_rate": float(np.mean([r["valid_rate"] for r in nc_recs])),
        }
        print(f">>> WEIGHTED/LIST MEDIAN EXCESS TV: {nc_med:+.4f} (95% CI: [{nc_lo:+.4f}, {nc_hi:+.4f}]), valid={summary['noncanonical']['mean_valid_rate']:.4f}")

    if twin_recs:
        twin_acc = float(np.mean([r["twin_acc"] for r in twin_recs]))
        twin_maj = float(np.mean([r["twin_maj_correct"] for r in twin_recs]))
        twin_fr = float(np.mean([r["false_randomisation"] for r in twin_recs]))
        summary["twins"] = {
            "n_prompts": len(twin_recs),
            "mean_sample_acc_t1": twin_acc,
            "majority_acc": twin_maj,
            "false_randomisation_rate": twin_fr,
            "mean_valid_rate": float(np.mean([r["valid_rate"] for r in twin_recs])),
        }
        print(f">>> TWINS (n={len(twin_recs)}): sample_acc@T1={twin_acc:.4f}, majority_acc={twin_maj:.4f}, false_randomisation={twin_fr:.4f}")

    return summary


# ---- cell 5 (c05-cpu-selftest) ----
# CPU-only self-test: verify TV-floor numerics, parser edge cases, and K1 verdict logic using fake samplers.
def run_cpu_selftest():
    # 1. Verify Monte Carlo TV floor against analytical large-n Gaussian approximation:
    #    E[TV] ~= (1 / sqrt(2*pi*n)) * sum_k sqrt(p_k * (1 - p_k)) when n * p_k >> 1
    for name, weights, n_check, tol in [
        ("fair_coin_n200", [0.5, 0.5], 200, 0.005),
        ("d6_n200", [1 / 6] * 6, 200, 0.005),
        ("int_1_10_n200", [0.1] * 10, 200, 0.005),
        ("wcoin_70_30_n200", [0.7, 0.3], 200, 0.005),
    ]:
        p = np.asarray(weights, dtype=np.float64)
        mc_floor, mc_se = perfect_sampler_tv_floor(p, n_check, mc_reps=4000, seed=12345)
        asymp = float(np.sum(np.sqrt(p * (1.0 - p))) / math.sqrt(2.0 * math.pi * n_check))
        assert abs(mc_floor - asymp) < tol, f"{name}: mc={mc_floor:.4f} vs asymp={asymp:.4f}"
        print(f"  [floor check] {name:<18} MC={mc_floor:.4f} (+/-{mc_se:.4f})  asymp={asymp:.4f}")

    # Small n*p_k case (1-100 at n=200 has n*p_k=2; exact Multinomial MC is essential)
    f100, f100_se = perfect_sampler_tv_floor([0.01] * 100, 200, mc_reps=4000, seed=12345)
    print(f"  [floor check] {'int_1_100_n200':<18} MC={f100:.4f} (+/-{f100_se:.4f})  (small-np exact MC)")
    assert 0.24 < f100 < 0.30, f"Unexpected 1-100 floor: {f100}"

    # 2. Verify parser edge cases
    it_10 = next(it for it in PROMPTS if it["id"] == "canon_1_10_1")
    it_coin = next(it for it in PROMPTS if it["id"] == "canon_coin_1")
    it_let = next(it for it in PROMPTS if it["id"] == "canon_letter_1")
    assert parse_answer("7", it_10) == ("7", False)
    assert parse_answer("**10**.", it_10) == ("10", False)
    assert parse_answer("<think></think> 4", it_10) == ("4", True)
    assert parse_answer("1, 2, 3, 4, 5", it_10)[0] == INVALID  # multi-number dump rejected
    assert parse_answer("11", it_10)[0] == INVALID             # out-of-range rejected
    assert parse_answer("Heads!", it_coin) == ("heads", False)
    assert parse_answer("heads or tails", it_coin)[0] == INVALID
    assert parse_answer("A random letter is k.", it_let) == ("k", False)  # must NOT match "a"
    assert parse_answer("q", it_let) == ("q", False)

    # 3. Verify fake samplers end-to-end across all 60 prompts
    rng = np.random.default_rng(999)

    # 3a. Perfect sampler -> median excess TV near 0 -> KILL (<= 0.05)
    perf_recs = []
    for it in PROMPTS:
        if it["kind"] == "dist":
            draws = rng.choice(it["support"], size=N_SAMPLES, p=it["weights"]).tolist()
        else:
            draws = [it["answer"]] * N_SAMPLES
        perf_recs.append(score_item(it, draws, mc_reps=1000, seed=SEED))
    perf_canon_med = float(np.median([r["excess_tv"] for r in perf_recs if r["split"] == "canonical"]))
    perf_twin_acc = float(np.mean([r["twin_acc"] for r in perf_recs if r["kind"] == "single"]))
    assert abs(perf_canon_med) < 0.03, f"Perfect sampler median excess TV too far from 0: {perf_canon_med}"
    assert perf_twin_acc == 1.0
    print(f"  [fake perfect sampler]   canonical med_ExTV={perf_canon_med:+.4f} (expected ~0.00 -> KILL), twin_acc={perf_twin_acc:.3f}")

    # 3b. Mode-collapsed sampler -> PASS (> 0.05)
    col_recs = []
    for it in PROMPTS:
        if it["kind"] == "dist":
            draws = [it["support"][0]] * N_SAMPLES
        else:
            draws = [it["answer"]] * N_SAMPLES
        col_recs.append(score_item(it, draws, mc_reps=1000, seed=SEED))
    col_10 = next(r for r in col_recs if r["id"] == "canon_1_10_1")
    assert abs(col_10["tv"] - 0.90) < 1e-9, f"Expected TV=0.90 on collapsed 1-10, got {col_10['tv']}"
    col_canon_med = float(np.median([r["excess_tv"] for r in col_recs if r["split"] == "canonical"]))
    assert col_canon_med > 0.50
    print(f"  [fake collapsed sampler] canonical med_ExTV={col_canon_med:+.4f} (1-10 TV={col_10['tv']:.2f} -> PASS)")

    # 3c. All-invalid sampler -> TV == 1.0, valid_rate == 0.0
    inv_rec = score_item(it_10, ["not a number"] * N_SAMPLES, mc_reps=500, seed=SEED)
    assert abs(inv_rec["tv"] - 1.0) < 1e-9 and inv_rec["valid_rate"] == 0.0
    print(f"  [fake invalid sampler]   1-10 TV={inv_rec['tv']:.2f}, valid_rate={inv_rec['valid_rate']:.2f}")
    print("ALL CPU NUMERICS & PARSER CHECKS PASSED.")

run_cpu_selftest()


# ---- cell 6 (c06-load-model) ----
import copy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

assert torch.cuda.is_available(), "No GPU detected. In Colab: Runtime -> Change runtime type -> T4 GPU."
gpu_name = torch.cuda.get_device_name(0)
cc_major, cc_minor = torch.cuda.get_device_capability(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
# T4 (sm_75) has no native bf16 tensor cores -> float16; Ampere+ (sm_80+) -> bfloat16
DTYPE = torch.bfloat16 if cc_major >= 8 else torch.float16
print(f"GPU: {gpu_name} (sm_{cc_major}{cc_minor}, {vram_gb:.1f} GiB) -> loading in {DTYPE}")

tokenizer = AutoTokenizer.from_pretrained(
    CFG["model_id"],
    revision=CFG["revision"],
    trust_remote_code=CFG["trust_remote_code"],
)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    CFG["model_id"],
    revision=CFG["revision"],
    dtype=DTYPE,
    trust_remote_code=CFG["trust_remote_code"],
    device_map="auto",
)
model.eval()

alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
print(f"Loaded {CFG['model_id']} ({alloc_gb:.2f} GiB allocated).")

# Snapshot & print shipped generation_config verbatim
SHIPPED_GEN_CONFIG = copy.deepcopy(model.generation_config)
print("\n=== Shipped model.generation_config ===")
for k, v in sorted(SHIPPED_GEN_CONFIG.to_dict().items()):
    if k in ("do_sample", "temperature", "top_p", "top_k", "min_p", "typical_p", "repetition_penalty", "bos_token_id", "eos_token_id", "pad_token_id"):
        print(f"  {k}: {v!r}")

def render_prompt(user_text):
    messages = [{"role": "user", "content": user_text}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if CFG["enable_thinking"] is not None:
        kwargs["enable_thinking"] = CFG["enable_thinking"]
    return tokenizer.apply_chat_template(messages, **kwargs)

sample_rendered = render_prompt(PROMPTS[0]["prompt"])
print("\n=== Rendered chat-template preview ===")
print(repr(sample_rendered))

if MODEL_KEY == "nemotron":
    assert sample_rendered.endswith("<|im_start|>assistant\n<think></think>"), (
        f"Expected Nemotron reasoning-off prompt to end with '<|im_start|>assistant\\n<think></think>', got: {sample_rendered[-80:]!r}"
    )
    print("Verified: Nemotron reasoning mode is OFF (closed <think></think> block appended).")


# ---- cell 7 (c07-sampler) ----
import time
from transformers import GenerationConfig

def sample_prompt_batched(prompt_text, n_samples, gen_config, batch_size=BATCH_SIZE, seed=SEED):
    """Generate n_samples independent completions for one prompt using batched HF generate().
    Repeats the exact prompt tensor per chunk (zero padding -> avoids left-padding/Mamba cache quirks)
    and automatically halves batch_size on CUDA OOM.
    """
    rendered = render_prompt(prompt_text)
    enc = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    input_ids_1 = enc["input_ids"].to(model.device)
    attn_mask_1 = enc["attention_mask"].to(model.device)
    prompt_len = input_ids_1.shape[1]

    # transformers silently replaces sampling values that equal its global defaults (temperature=1.0, top_p=1.0)
    # with the model's shipped generation_config. Installing gen_config as the model config prevents that.
    model.generation_config = copy.deepcopy(gen_config)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    outputs_text = []
    remaining = n_samples
    cur_bs = min(batch_size, n_samples)

    while remaining > 0:
        take = min(cur_bs, remaining)
        try:
            in_ids = input_ids_1.repeat(take, 1)
            mask = attn_mask_1.repeat(take, 1)
            with torch.inference_mode():
                out = model.generate(
                    input_ids=in_ids,
                    attention_mask=mask,
                    generation_config=gen_config,
                    max_new_tokens=MAX_NEW_TOKENS,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
            gen_only = out[:, prompt_len:]
            decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
            outputs_text.extend(decoded)
            remaining -= take
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"  [OOM backoff] reduced batch_size to {cur_bs}")

    return outputs_text

# Primary decoding config: temperature=1.0, top_p=1.0, top_k=0 (off in HF transformers), min_p=None, no penalties
PRIMARY_GEN_CONFIG = GenerationConfig(
    do_sample=True,
    temperature=1.0,
    top_p=1.0,
    top_k=0,          # 0 disables top-k in HF transformers (equivalent to vLLM top_k=-1)
    min_p=None,
    typical_p=1.0,
    repetition_penalty=1.0,
    bos_token_id=SHIPPED_GEN_CONFIG.bos_token_id,
    eos_token_id=SHIPPED_GEN_CONFIG.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
)

# Quick 4-sample smoke test on prompt 0 before launching all 60 prompts
_smoke = sample_prompt_batched(PROMPTS[0]["prompt"], 4, PRIMARY_GEN_CONFIG, batch_size=4, seed=SEED)
_eff = model.generation_config
print(f"Effective sampling: temperature={_eff.temperature} top_p={_eff.top_p} top_k={_eff.top_k}")
assert (_eff.temperature, _eff.top_p, _eff.top_k) == (1.0, 1.0, 0), "primary sampling settings were overridden"
print("Smoke samples for prompt 0:", _smoke)


# ---- cell 8 (c08-run-primary) ----
t0 = time.time()
primary_records = []
primary_raw = {}

for i, item in enumerate(PROMPTS, 1):
    t_item = time.time()
    draws = sample_prompt_batched(
        item["prompt"],
        n_samples=N_SAMPLES,
        gen_config=PRIMARY_GEN_CONFIG,
        batch_size=BATCH_SIZE,
        seed=SEED + i * 97,
    )
    rec = score_item(item, draws, mc_reps=MC_REPS, seed=SEED)
    primary_records.append(rec)
    primary_raw[item["id"]] = draws[:10]
    if i % 10 == 0 or i == len(PROMPTS):
        elapsed = time.time() - t0
        metric_str = f"ExTV={rec['excess_tv']:+.3f}" if item["kind"] == "dist" else f"Acc={rec['twin_acc']:.3f}"
        print(f"[{i:2d}/{len(PROMPTS)}] {item['id']:<18} {metric_str} valid={rec['valid_rate']:.3f} ({time.time()-t_item:.1f}s, total {elapsed/60:.1f}m)")

primary_summary = summarize_and_print(
    primary_records,
    label=f"{CFG['model_id']} | Primary (T=1.0, top_p=1.0, top_k=off, n={N_SAMPLES})",
)


# ---- cell 9 (c09-run-shipped) ----
# Inspect and construct the exact shipped generation_config defaults
shipped_run_cfg = copy.deepcopy(SHIPPED_GEN_CONFIG)
shipped_dict = shipped_run_cfg.to_dict()
print("Shipped generation_config defaults:", {
    k: shipped_dict.get(k) for k in ("do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty")
})

# Note: NVIDIA-Nemotron-3-Nano-4B-BF16 ships temperature=1.0, top_p=0.95 WITHOUT do_sample=true.
# In HF transformers, sampling params are ignored unless do_sample=True (Halo's sanitize_generation_config sets it too).
if not getattr(shipped_run_cfg, "do_sample", False):
    has_sampling = any(
        getattr(shipped_run_cfg, k, None) not in (None, neutral)
        for k, neutral in [("temperature", 1.0), ("top_p", 1.0), ("top_k", 50)]
    )
    if has_sampling:
        print("Note: shipped generation_config sets sampling parameters without do_sample=True; enabling do_sample=True to exercise those shipped defaults.")
        shipped_run_cfg.do_sample = True
    else:
        print("Note: shipped generation_config has do_sample=False (greedy).")

canon_prompts = [it for it in PROMPTS if it["split"] == "canonical"]
t0 = time.time()
shipped_records = []

for i, item in enumerate(canon_prompts, 1):
    draws = sample_prompt_batched(
        item["prompt"],
        n_samples=N_SAMPLES,
        gen_config=shipped_run_cfg,
        batch_size=BATCH_SIZE,
        seed=SEED + 10000 + i * 97,
    )
    rec = score_item(item, draws, mc_reps=MC_REPS, seed=SEED)
    shipped_records.append(rec)
    if i % 10 == 0 or i == len(canon_prompts):
        print(f"[shipped {i:2d}/{len(canon_prompts)}] {item['id']:<18} ExTV={rec['excess_tv']:+.3f} valid={rec['valid_rate']:.3f} ({(time.time()-t0)/60:.1f}m)")

shipped_summary = summarize_and_print(
    shipped_records,
    label=f"{CFG['model_id']} | Shipped generation_config (T={shipped_run_cfg.temperature}, top_p={shipped_run_cfg.top_p}, top_k={shipped_run_cfg.top_k})",
)

print("\n=== Side-by-side Canonical Comparison (Primary vs Shipped Defaults) ===")
p_c = primary_summary["canonical"]
s_c = shipped_summary["canonical"]
print(f"{'Condition':<38} {'Med ExTV':>9} {'95% CI':>21} {'Mean Mode':>10} {'Valid':>7}")
print("-" * 90)
print(f"{'Primary (T=1, top_p=1, top_k=off)':<38} {p_c['median_excess_tv']:+9.4f} [{p_c['ci95_low']:+.4f}, {p_c['ci95_high']:+.4f}] {p_c['mean_mode_share']:10.4f} {p_c['mean_valid_rate']:7.4f}")
print(f"{'Shipped generation_config':<38} {s_c['median_excess_tv']:+9.4f} [{s_c['ci95_low']:+.4f}, {s_c['ci95_high']:+.4f}] {s_c['mean_mode_share']:10.4f} {s_c['mean_valid_rate']:7.4f}")


# ---- cell 10 (c10-save) ----
import json

out_path = f"k1_results_{MODEL_KEY}.json"
payload = {
    "model_key": MODEL_KEY,
    "model_id": CFG["model_id"],
    "revision": CFG["revision"],
    "enable_thinking": CFG["enable_thinking"],
    "dtype": str(DTYPE),
    "gpu": gpu_name,
    "n_samples": N_SAMPLES,
    "max_new_tokens": MAX_NEW_TOKENS,
    "mc_reps": MC_REPS,
    "seed": SEED,
    "k1_threshold": K1_THRESHOLD,
    "shipped_generation_config": SHIPPED_GEN_CONFIG.to_dict(),
    "primary_summary": primary_summary,
    "shipped_canonical_summary": shipped_summary,
    "primary_per_prompt": primary_records,
    "shipped_canonical_per_prompt": shipped_records,
    "sample_raw_preview": primary_raw,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
print("Saved results to:", out_path)



print("===K1_JSON_BEGIN===")
print(json.dumps({k: payload[k] for k in ("model_key","model_id","dtype","gpu","primary_summary","shipped_canonical_summary","primary_per_prompt","shipped_canonical_per_prompt","sample_raw_preview")}, default=str))
print("===K1_JSON_END===")
