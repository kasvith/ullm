# Reference outputs from HF transformers for check.html.
#   uv run --with torch --with transformers python check/ref.py models/hf/<org>/<repo>
# Writes check/refs/<org>__<repo>.json: tokenizer cases, chat prompt ids, greedy fp32 continuation, and the same for
# a long prompt (several of the runtime's 128-token prefill chunks), with each greedy step's margin: its top two
# logits' difference (checks.ts lets a near tie go either way).
# A 4-bit AWQ (GEMM) or GPTQ (v1) repo runs dequantized, in memory: each matrix (q - z) * s in fp32, which is exact,
# as the runtime computes it (no AWQ/GPTQ kernels, which round in fp16, nor their packages needed).
# Whisper (speech to text): the tokenizer cases, and the greedy fp32 transcript of a clip macOS `say` makes (SPEECH; its
# PCM's sha256 is kept, so checks.ts knows it heard the same), each step's margin, and the suppressed tokens -inf.
import glob, hashlib, json, os, subprocess, sys, tempfile, wave

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def dequantized(d):
    cfg = AutoConfig.from_pretrained(d)
    qc = cfg.quantization_config
    awq, gs = qc["quant_method"] == "awq", qc["group_size"]
    assert qc["bits"] == 4 and (qc.get("version") == "gemm" if awq else not qc.get("desc_act")), qc
    sd = {k: v for f in glob.glob(f"{d}/*.safetensors") for k, v in load_file(f).items()}
    nib = lambda u, order=range(8): torch.stack([(u >> (4 * i)) & 15 for i in order], -1)  # u32s -> their nibbles
    for k in [k for k in sd if k.endswith(".qweight")]:
        b = k[: -len(".qweight")]
        qw, qz, s = sd.pop(k), sd.pop(f"{b}.qzeros"), sd.pop(f"{b}.scales").float()
        g = sd.pop(f"{b}.g_idx", torch.arange(s.shape[0] * gs) // gs).long()
        if awq:  # 8 output columns per u32, packed in the order 0 2 4 6 1 3 5 7: column j is nibble o[j]
            o = [0, 4, 1, 5, 2, 6, 3, 7]
            q, z = nib(qw, o).flatten(1), nib(qz, o).flatten(1)  # [in, out], [in / gs, out]
        else:  # 8 input rows per u32; zeros stored minus one
            q, z = nib(qw).permute(0, 2, 1).flatten(0, 1), nib(qz).flatten(1) + 1
        sd[f"{b}.weight"] = ((q - z[g]).float() * s[g]).T.contiguous()
    del cfg.quantization_config
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    missing, extra = m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    assert not extra and all(k == "lm_head.weight" and cfg.tie_word_embeddings for k in missing), (missing, extra)
    m.tie_weights()
    return m.eval()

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

SPEECH = {"voice": "Samantha", "text": "The lighthouse on the northern point was built in eighteen seventy-one, after three ships were lost on the reef in a single winter. Its first keeper kept a log of every vessel he saw."}


def speech(voice, text):  # 16 kHz mono 16-bit PCM, as check/checks.ts makes it too
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["say", "-v", voice, "-o", f"{t}/s.aiff", text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", f"{t}/s.aiff", f"{t}/s.wav"], check=True)
        with wave.open(f"{t}/s.wav") as w:
            return w.readframes(w.getnframes())


def whisper(d, tok):
    import numpy as np
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

    pcm = speech(**SPEECH)
    feats = WhisperFeatureExtractor.from_pretrained(d)(np.frombuffer(pcm, np.int16).astype(np.float32) / 32768, sampling_rate=16000, return_tensors="pt").input_features
    m = WhisperForConditionalGeneration.from_pretrained(d, dtype=torch.float32).eval()
    prompt = "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
    ids = tok(prompt, add_special_tokens=False).input_ids
    out, margin = [], []
    with torch.no_grad():
        enc = m.model.encoder(feats)
        for _ in range(96):
            lg = m(encoder_outputs=enc, decoder_input_ids=torch.tensor([ids + out])).logits[0, -1]
            lg[list(m.generation_config.suppress_tokens or [])] = -float("inf")
            v = lg.topk(2)
            margin.append(round(float(v.values[0] - v.values[1]), 4))
            if int(v.indices[0]) == m.generation_config.eos_token_id:
                break
            out.append(int(v.indices[0]))
    speech_ = {**SPEECH, "sha256": hashlib.sha256(pcm).hexdigest()}
    return {"speech": speech_, "prompt": prompt, "prompt_ids": ids, "gen_ids": out, "text": tok.decode(out, skip_special_tokens=True), "margin": margin}


d = sys.argv[1].rstrip("/")
tok = AutoTokenizer.from_pretrained(d)
if json.load(open(f"{d}/config.json"))["model_type"] == "whisper":
    res = {"toks": [[s, tok(s, add_special_tokens=False).input_ids] for s in CASES], **whisper(d, tok)}
    out = os.path.join(os.path.dirname(__file__), "refs", f"{'__'.join(d.split('/')[-2:])}.json")
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    sys.exit(print(out, repr(res["text"])))
msgs = [{"role": "user", "content": "Explain in three sentences why the sky is blue."}]
# base models (no chat template): the messages as plain text to continue, as the app does
chat = lambda ms: tok.apply_chat_template(ms, add_generation_prompt=True, tokenize=False) if tok.chat_template else "".join(m["content"] for m in ms)
prompt = chat(msgs)
ids = tok(prompt, add_special_tokens=False).input_ids
res = {"messages": msgs, "prompt": prompt, "prompt_ids": ids, "toks": [[s, tok(s, add_special_tokens=False).input_ids] for s in CASES]}

if os.path.exists(f"{d}/model.safetensors") or os.path.exists(f"{d}/model.safetensors.index.json"):
    q = "quantization_config" in json.load(open(f"{d}/config.json"))
    m = dequantized(d) if q else AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32)

    def greedy(ids, n):  # -> new ids, each step's margin
        o = m.generate(torch.tensor([ids]), max_new_tokens=n, do_sample=False, repetition_penalty=1.0, output_scores=True, return_dict_in_generate=True)
        return o.sequences[0, len(ids) :], [round(float(v[0] - v[1]), 4) for v in (s[0].topk(2).values for s in o.scores)]

    g, res["margin"] = greedy(ids, 48)
    res["gen_ids"] = g.tolist()
    res["text"] = tok.decode(g, skip_special_tokens=True)
    lm = [{"role": "user", "content": LONG + "\n\nSummarize the passage above in two sentences."}]
    lp = chat(lm)
    li = tok(lp, add_special_tokens=False).input_ids
    lg, lmg = greedy(li, 16)
    res["long"] = {"prompt": lp, "prompt_ids": li, "gen_ids": lg.tolist(), "text": tok.decode(lg, skip_special_tokens=True), "margin": lmg}

repo = "__".join(d.split("/")[-2:])
out = os.path.join(os.path.dirname(__file__), "refs", f"{repo}.json")
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print(out, len(ids), "prompt tokens", repr(res.get("text", ""))[:120], "| long:", len(res.get("long", {}).get("prompt_ids", [])), "prompt tokens")
