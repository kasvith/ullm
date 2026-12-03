# Reference outputs from HF transformers for check.html.
#   uv run --with torch --with transformers python check/ref.py models/hf/<org>/<repo>
# Writes check/refs/<org>__<repo>.json: tokenizer cases, chat prompt ids, greedy fp32 continuation, and the same for
# a long prompt (several of the runtime's 128-token prefill chunks).
import json, os, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CASES = [
    "Hello world! It's 2026, isn't it?  Spaces\n\n  and\ttabs",
    "naïve café 東京 😀 x=3.14159; 1234567",
    "don't   you'LL\r\n\tdef f(x):\n        return x**2  # comment",
    "  leading spaces and trailing  ",
]

LONG = """The lighthouse on the northern point was built in 1871, after three ships were lost on the reef in a single winter.
Its first keeper, a former sailmaker named Elias Brandt, kept a log of every vessel he saw, the weather each morning and evening,
and the price of lamp oil, which rose every year he worked there. The tower is forty-one meters tall and made of granite blocks
cut from a quarry on the mainland and carried across on flat barges during the calm summer months. The original lens came from
a workshop in Paris and was assembled by two engineers who stayed on the island for six weeks, sleeping in a tent beside the
foundations. In 1903 the oil lamp was replaced by a pressurized vapor burner, and in 1958 the station was connected to the
mainland grid by an underwater cable. The last keeper left in 1987, when the light was automated; since then a technician visits
twice a year to check the batteries, clean the lens and repair whatever the storms have broken. The keeper's cottage now holds a
small museum with Brandt's logbooks, a brass foghorn, photographs of the families who lived there, and a model of the barge that
carried the stones. Visitors can climb the one hundred and sixty-two steps to the gallery on clear days between May and September,
when a ferry runs from the harbor twice each morning and returns in the late afternoon."""

d = sys.argv[1].rstrip("/")
tok = AutoTokenizer.from_pretrained(d)
msgs = [{"role": "user", "content": "Explain in three sentences why the sky is blue."}]
# base models (no chat template): the messages as plain text to continue, as the app does
chat = lambda ms: tok.apply_chat_template(ms, add_generation_prompt=True, tokenize=False) if tok.chat_template else "".join(m["content"] for m in ms)
prompt = chat(msgs)
ids = tok(prompt, add_special_tokens=False).input_ids
res = {"messages": msgs, "prompt": prompt, "prompt_ids": ids, "toks": [[s, tok(s, add_special_tokens=False).input_ids] for s in CASES]}

if os.path.exists(f"{d}/model.safetensors") or os.path.exists(f"{d}/model.safetensors.index.json"):
    m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32)
    g = m.generate(torch.tensor([ids]), max_new_tokens=48, do_sample=False, repetition_penalty=1.0)[0, len(ids):]
    res["gen_ids"] = g.tolist()
    res["text"] = tok.decode(g, skip_special_tokens=True)
    lm = [{"role": "user", "content": LONG + "\n\nSummarize the passage above in two sentences."}]
    lp = chat(lm)
    li = tok(lp, add_special_tokens=False).input_ids
    lg = m.generate(torch.tensor([li]), max_new_tokens=16, do_sample=False, repetition_penalty=1.0)[0, len(li):]
    res["long"] = {"prompt": lp, "prompt_ids": li, "gen_ids": lg.tolist(), "text": tok.decode(lg, skip_special_tokens=True)}

repo = "__".join(d.split("/")[-2:])
out = os.path.join(os.path.dirname(__file__), "refs", f"{repo}.json")
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print(out, len(ids), "prompt tokens", repr(res.get("text", ""))[:120], "| long:", len(res.get("long", {}).get("prompt_ids", [])), "prompt tokens")
