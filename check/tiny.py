# A tiny random-weight copy of a model: its architecture (head_dim, partial rotary, rope scaling, tied embeddings, vocab)
# and tokenizer, with 2 layers of 2 heads. For exact checks of models whose fp32 reference (ref.py) won't fit in memory.
#   uv run --with torch --with transformers python check/tiny.py <dir: config.json + tokenizer files> models/hf/local/<name>
import os, shutil, sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM

src, dst = sys.argv[1].rstrip("/"), sys.argv[2]
cfg = AutoConfig.from_pretrained(src)
hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
gqa = (cfg.num_key_value_heads or cfg.num_attention_heads) < cfg.num_attention_heads
cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads = 2, 2, 1 if gqa else 2
cfg.hidden_size, cfg.intermediate_size = 2 * hd, 4 * hd
cfg.__dict__.pop("auto_map", None)  # the native transformers class, not the repo's code
cfg.initializer_range = 0.2  # weights big enough that attention, and so the positions, steer the output
torch.manual_seed(0)
AutoModelForCausalLM.from_config(cfg, dtype=cfg.dtype or torch.float32).save_pretrained(dst)
for f in os.listdir(src):
    if f != "config.json" and f.endswith((".json", ".txt", ".model")):
        shutil.copy(os.path.join(src, f), dst)
print(dst, os.listdir(dst))
