"""Reload check after merge: load the merged checkpoint in plain transformers and sample a few answers."""
import sys
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = sys.argv[1]
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
for prompt in [
    "Pick a random number from 1 to 10. Reply with only the number.",
    "Flip a fair coin. Reply with heads or tails only.",
    "What is 15 minus 8? Reply with only the number.",
]:
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = model.generate(**ids, do_sample=True, temperature=1.0, top_p=1.0,
                             top_k=0, max_new_tokens=8, num_return_sequences=40,
                             eos_token_id=tok.eos_token_id)  # <|im_end|>; generation_config.json only lists </s>
    answers = tok.batch_decode(out[:, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    print("SMOKE", prompt[:40], Counter(a.strip() for a in answers).most_common(6))
