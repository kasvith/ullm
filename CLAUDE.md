# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

ullm runs LLMs in the browser: a Rust runtime compiled to wasm drives WebGPU directly, loading Hugging Face safetensors.
By Kasun Vithanage (kasvith.me); live at ullm.kasvith.me.

## Commands

```sh
bun install
bun run dev      # http://127.0.0.1:8080 (fixed port): the app
bun run check    # oxfmt --check, oxlint, tsc: must be clean before every commit
bun run fmt      # fix formatting
bun run build    # dist/: the Cloudflare Worker's static assets, ullm.wasm and sw.js
bun run verify   # before every runtime commit: check:models at 16-bit, q8 and q4, then bench; fails on a failed check
bun run check:models [<org>/<repo>] [--quant 8|4] [--vocab <n>]   # the reference checks
bun run bench [model] [0|4|8] [--profile] [--vocab <n>]           # speed, against main's last run
```

The runtime's correctness and speed are checked by scripts, not in a browser: on this Mac's GPU through Dawn (Chrome's
WebGPU engine, the `webgpu` package) under Bun, set up by check/dawn.ts. They need a real GPU, so CI can't run them.
The browser is for UI work. There is no test runner:

- `bun run check:models` (check/models.ts) runs check/checks.ts for each ref's model, each in a process of its own: one
  line per model, exit 1 if any fails. A model's tokenizer, chat template, greedy generation and a long multi-chunk
  prompt are compared token for token with `check/refs/<org>__<repo>.json`. A prompt's KV cache must come out bit for bit the
  same however the prompt was chunked. Then a snapshot is resumed in a fresh runtime and must continue exactly.
  A Whisper ref instead holds a clip macOS `say` makes (and its PCM's sha256, so a changed voice shows), transcribed
  greedily, token for token.
- `--quant 8` or `--quant 4`: weights quantized, checked by teacher-forced agreement (q8 ≥ 0.9, q4 ≥ 0.5). Random-weight
  `-tiny` models and Whisper are skipped there. A repo published in 4 bits (AWQ, GPTQ) keeps its matrices as they are: both just
  store its 16-bit embeddings in 8 bits.
- `bun run bench` (check/bench.ts): load time, prefill tok/s (~350 and 1500 tokens) and decode tok/s (short, and 1500
  tokens deep), best of 3, per model and precision. Each number shows its change against main's last run, kept
  in the shared `.git/ullm-bench-main.json` (a run on main updates it), so a worktree needn't bench main; a model main
  hasn't run: this checkout's last, in bench.json (gitignored). `--base old.json` compares with a saved one instead. `--profile`: per-kernel GPU ms.

References come from HF transformers (needs uv):

```sh
uv run --with torch --with transformers python -I check/ref.py models/hf/<org>/<repo>
uv run --with torch --with transformers python check/tiny.py <dir with config + tokenizer> models/hf/local/<name>
```

`tiny.py` makes a 2-layer random-weight copy of an architecture, for models too big for an fp32 reference. ref.py runs
an AWQ or GPTQ repo dequantized in memory, (q − z)·s in fp32 as the runtime computes it, so it is checked token for
token like a 16-bit one.

Rust changes need no rebuild step: the scripts run cargo first, and so does the dev server when a page requests
`/ullm.wasm` (reload the page).
Model files come through the dev server's Hugging Face mirror (`/hf`), saved in `models/hf/`, where the scripts read
them. A model not there yet downloads on first use in the app, so ask before loading a new (large) one.

## Architecture

**runtime/ (Rust → wasm32-unknown-unknown): all model logic.**
- `lib.rs` imports a small "OS" from the host: named files, GPU buffers, kernels and dispatches, and the JS RegExp
  engine for tokenizer splits.
- It exports `init`, `tokenize`, `prompt`, `forward`, `sample`, `save`/`load`/`state` and others.
- `init()` reads `config.json`, which is where architectures are gated (by `model_type`). It turns the weights into GPU
  buffers, stored as is or quantized to 8 or 4 bits on the GPU as they load (`quant.wgsl`). At 4 bits, q/k/v and the
  first 4 and last 3 layers' down_proj stay at 8 (chosen by measurement: they halve q4's error). A repo published in
  4 bits (`quantization_config`: AWQ GEMM or GPTQ, groups of 128) has its matrices repacked as they load
  (`repack.wgsl`) into Q4Z, our 4-bit layout with a zero point per group; the rest loads as usual.
- It then records two programs, each a list of (bind group, workgroup counts) that the host replays: `prog` decodes one
  token, `pre` prefills a chunk of up to `CHUNK` = 128 prompt tokens.
- Kernels are the WGSL files in `src/wgsl/`, specialized per model by prepending constants and small helper functions
  (`Rt::kernel`): dimensions, weight dtype unpacking, activation, bias or LayerNorm. They are not generic kernels with
  uniforms.
- Greedy decoding reads back only the GPU's argmax.
- `init()`'s `keep` (boot()'s `vocab`, off by default): lm_head scores only ids below it and the special tokens
  past them, so the rest are never picked. Byte-level BPE ids are about frequency order; still, English loses words
  at 32k (6-10% of greedy picks fall outside), and other scripts most of theirs.
- Whisper (`model_type` whisper, speech to text; not quantized yet): its decoder runs as the LLMs do, each layer adding a
  cross-attention over the encoder's K and V (attn, attnpre and attnmerge's `XN`), its positions learned (embed.wgsl's
  `pe`). `init()` also records `enc`, the encoder's program, which `listen()` runs on up to 30 s of 16 kHz audio:
  `mel.wgsl` (the log-mel spectrogram), `im2col.wgsl` and a matmul per conv, then its layers over all 1500 positions at
  once. lm_head's bias is -inf for the tokens its generation config suppresses.
- `tok.rs` implements tokenizer.json (BPE, pre-tokenizers, added tokens). `json.rs` is a minimal JSON parser.

**host/ (TypeScript): the host the wasm runs in.**
- `host.ts`'s `boot()` fetches a repo's files, sets up WebGPU and runs the wasm, then returns the runtime: `generate`,
  `snapshot`, `tokenize`, `reset`, `seed`, `meta`.
- In production, files from huggingface.co are kept in the Cache API (`ullm-hf`).
- At 8 or 4 bits, the first load keeps the weights as the GPU holds them in OPFS (`ullm/`, by model, commit and
  quant), with the small files and the shards' headers. The next load runs init() on those headers and, if it asks for
  the weights as they were made (the recipe: its uploads and conversions, with the conversion kernel's WGSL, and the
  host's `HOST`), reads them instead: no download, no quantizing. So a runtime change that doesn't touch the weights'
  layout keeps them; one that does (quant.wgsl, `init()`'s buffers) replaces them. Bump `HOST` when the upload loop
  changes. The model's files stay in the Cache API, so other weights don't download again.
- Snapshots are the context only: tokens, the sampler's rng, and the KV cache rows in use (a few MB). Resuming loads the
  model as usual, then restores those. A snapshot pins the model's HF commit.
- `chat.ts` renders the model's own Jinja chat template, matching transformers' `apply_chat_template`. Base models have
  no template (null).
- `worker.ts` drives the same runtime by messages.

**app/: the chat UI.**
- React 19 with the React Compiler. There is deliberately no StrictMode: it would boot the runtime twice.
- Tailwind v4, with tokens in `globals.css` as `light-dark()` pairs; amber marks only what is live. shadcn/ui components
  live in `app/components/ui`.
- Replies render through Streamdown, loaded as its own chunk.
- Modes, in the URL: Chat, or Speech to text (`?mode=listen`), where the sidebar's model is Whisper and no chat model
  loads; the picker then lists speech recognizers (each row's badge: what goes in, what comes out).
- `Mic.tsx`: the one Whisper runtime both share (`hear()`, `write()`), a runtime of its own beside the chat model's;
  the mic in Chat's message box, and Speech to text's record button. Which Whisper: the picker's in that mode, or
  Chat's settings (localStorage `ullm-speech`).
- `sw.ts` is a production-only service worker for the app shell.

**vite.plugin.ts**
- Dev endpoints: `/ullm.wasm` (runs cargo first), the `/hf` mirror and `/hf/downloaded.json`.
- On build it emits `ullm.wasm` and `sw.js`, whose precache list and cache name are generated from the bundle.

**Deploy (.github/workflows/ci.yml)**
- Every push runs the wasm build, check and build, then wrangler:
  - main deploys to ullm.kasvith.me;
  - any other pushed branch becomes a public Preview at `https://<branch>-ullm.kasvith.workers.dev`.
- Main also publishes the wasm to GitHub's npm registry as `@kasvith/ullm-wasm@0.0.0-runtime-<runtime/ tree hash>`.
- The Worker is static assets only (`wrangler.jsonc`).

Adding an architecture usually touches `init()` (config keys, weight names, fused tensors to split, norm and activation
variants), sometimes a kernel, `ModelPicker.tsx`'s `TYPES`, and a new ref in `check/refs/`.

## Conventions

- Commits use Conventional Commits (`feat:`, `fix:`, `perf:`, `refactor:`, `docs:`, `ci:`, `chore:`, `test:`; an
  optional scope such as `perf(runtime):`).
- Use Bun, not npm or node. Write TypeScript only, no `.js` files. Lint with oxlint and format with oxfmt
  (120 columns; Markdown, JSON, CSS, HTML and YAML are not formatted).
- Never commit `models/`, `runtime/target/`, `dist/` or snapshot files (`*.ullm`). The repo is public.
- Parallel agents work in Claude Code's own worktrees (the Agent tool's `isolation: "worktree"`), never in git
  worktrees made by hand beside the repo. A new worktree has no `models/` or `node_modules/`: symlink the main
  checkout's `models/` into it and run `bun install`. Give each agent its own dev-server port
  (`bun --bun vite --port <n>`). GPU scripts (`verify`, `check:models`, `bench`) take turns across worktrees through a lock in the
  shared `.git`, so parallel agents' timings don't overlap; a waiting run prints `waiting for the GPU`.
- Each file opens with a plain-English comment on what it is and how it fits. Keep those current when behavior changes.
