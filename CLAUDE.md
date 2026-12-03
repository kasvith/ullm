# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

ullm runs LLMs in the browser: a Rust runtime compiled to wasm drives WebGPU directly, loading Hugging Face safetensors.
By Kasun Vithanage (kasvith.me); live at ullm.kasvith.me.

## Commands

```sh
bun install
bun run dev      # http://127.0.0.1:8080 (fixed port)
bun run check    # oxfmt --check, oxlint, tsc: must be clean before every commit
bun run fmt      # fix formatting
bun run build    # dist/: the Cloudflare Worker's static assets, ullm.wasm and sw.js
bun run check:models [<org>/<repo>] [--quant 8|4]   # every reference check, no browser (Dawn under Bun)
bun run bench    # speed per model and precision on this Mac's GPU, no browser (Dawn under Bun); not in CI
```

`bun run bench [model] [quant] [--profile] [--base old.json]` (check/bench.ts): prefill and decode tok/s, per-kernel ms
with `--profile`; it writes bench.json (gitignored), so save one as a baseline to compare against.

There is no test runner. Correctness is check/checks.ts, which needs WebGPU and a real GPU (CI can't run it). Run it at
16-bit, `--quant 8` and `--quant 4` before every runtime commit:

- Per model: its tokenizer, chat template, greedy generation and a long multi-chunk prompt are compared token for token
  with `check/refs/<org>__<repo>.json`. Then a snapshot is resumed in a fresh runtime and must continue exactly.
- Quantized: checked by teacher-forced agreement (q8 ≥ 0.9, q4 ≥ 0.5). Random-weight `-tiny` models are skipped there.
- `bun run check:models` runs each ref's model in a process of its own, one line each, and exits 1 if any fails.
- `/check/?model=<org>/<repo>[&quant=8|4]` (dev server) runs the same checks for one model in a browser. The JSON
  result lands in `#out`, whose class is `ok` or `bad`.

References come from HF transformers (needs uv):

```sh
uv run --with torch --with transformers python -I check/ref.py models/hf/<org>/<repo>
uv run --with torch --with transformers python check/tiny.py <dir with config + tokenizer> models/hf/local/<name>
```

`tiny.py` makes a 2-layer random-weight copy of an architecture, for models too big for an fp32 reference.

Rust changes need no rebuild step: the dev server runs cargo when the page requests `/ullm.wasm`, so reload the page.
Model files come through the dev server's Hugging Face mirror (`/hf`), saved in `models/hf/`. A model not there yet
downloads on first use, so ask before loading a new (large) one.

## Architecture

**runtime/ (Rust → wasm32-unknown-unknown): all model logic.**
- `lib.rs` imports a small "OS" from the host: named files, GPU buffers, kernels and dispatches, and the JS RegExp
  engine for tokenizer splits.
- It exports `init`, `tokenize`, `prompt`, `forward`, `sample`, `save`/`load`/`state` and others.
- `init()` reads `config.json`, which is where architectures are gated (by `model_type`). It turns the weights into GPU
  buffers, stored as is or quantized to 8 or 4 bits on the GPU as they load (`quant.wgsl`).
- It then records two programs, each a list of (bind group, workgroup counts) that the host replays: `prog` decodes one
  token, `pre` prefills a chunk of up to `CHUNK` = 128 prompt tokens.
- Kernels are the WGSL files in `src/wgsl/`, specialized per model by prepending constants and small helper functions
  (`Rt::kernel`): dimensions, weight dtype unpacking, activation, bias or LayerNorm. They are not generic kernels with
  uniforms.
- Greedy decoding reads back only the GPU's argmax.
- `tok.rs` implements tokenizer.json (BPE, pre-tokenizers, added tokens). `json.rs` is a minimal JSON parser.

**host/ (TypeScript): the host the wasm runs in.**
- `host.ts`'s `boot()` fetches a repo's files, sets up WebGPU and runs the wasm, then returns the runtime: `generate`,
  `snapshot`, `tokenize`, `reset`, `seed`, `meta`.
- In production, files from huggingface.co are kept in the Cache API (`ullm-hf`).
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
- `sw.ts` is a production-only service worker for the app shell.

**vite.plugin.ts**
- Dev endpoints: `/ullm.wasm` (runs cargo first), the `/hf` mirror, `/hf/downloaded.json` and `/check/refs.json`.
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
  (`bun --bun vite --port <n>`).
- Each file opens with a plain-English comment on what it is and how it fits. Keep those current when behavior changes.
