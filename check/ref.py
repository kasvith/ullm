# Reference outputs from HF transformers for check.html.
#   uv run --with torch --with transformers python check/ref.py models/hf/<org>/<repo>
# Writes check/refs/<org>__<repo>.json: tokenizer cases, chat prompt ids, greedy fp32 continuation.
import json, os, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CASES = [
    "Hello world! It's 2026, isn't it?  Spaces\n\n  and\ttabs",
    "naïve café 東京 😀 x=3.14159; 1234567",
    "don't   you'LL\r\n\tdef f(x):\n        return x**2  # comment",
    "  leading spaces and trailing  ",
]

d = sys.argv[1].rstrip("/")
tok = AutoTokenizer.from_pretrained(d)
msgs = [{"role": "user", "content": "Explain in three sentences why the sky is blue."}]
prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
ids = tok(prompt, add_special_tokens=False).input_ids
res = {"messages": msgs, "prompt": prompt, "prompt_ids": ids, "toks": [[s, tok(s, add_special_tokens=False).input_ids] for s in CASES]}

if os.path.exists(f"{d}/model.safetensors") or os.path.exists(f"{d}/model.safetensors.index.json"):
    m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32)
    g = m.generate(torch.tensor([ids]), max_new_tokens=48, do_sample=False, repetition_penalty=1.0)[0, len(ids):]
    res["gen_ids"] = g.tolist()
    res["text"] = tok.decode(g, skip_special_tokens=True)

repo = "__".join(d.split("/")[-2:])
out = os.path.join(os.path.dirname(__file__), "refs", f"{repo}.json")
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print(out, len(ids), "prompt tokens", repr(res.get("text", ""))[:120])
