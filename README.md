# ullm

LLM inference in the browser: a Rust runtime compiled to WebAssembly that drives WebGPU directly.
The JavaScript host is a thin syscall layer (files, GPU buffers and kernels, regex); the model code,
tokenizer and sampler live in wasm. Models load straight from Hugging Face safetensors.

A running model can be saved to one file (wasm memory, GPU buffers, conversation) and resumed in
another tab or worker.

## Layout

- `runtime/` — Rust → `wasm32-unknown-unknown`: model, tokenizer, sampler, WGSL kernels
- `host/` — TypeScript host: `host.ts` (WebGPU + wasm glue, snapshots), `chat.ts` (chat templates), `worker.ts`
- `app/` — chat UI: React (with React Compiler), Tailwind, shadcn/ui
- `check/` — correctness page: runtime vs Hugging Face transformers (`ref.py` writes `refs/`)
- `vite.config.ts`, `vite.plugin.ts` — dev server: HF mirror (`/hf`, cached in `models/`), wasm build (`/ullm.wasm`)

## Develop

Needs [Bun](https://bun.sh), Rust with the `wasm32-unknown-unknown` target, and Chrome (WebGPU).

```sh
bun install
bun run dev        # http://127.0.0.1:8080 (chat) and /check (all reference checks)
bun run build      # dist/: the Cloudflare Worker's static assets (wrangler.jsonc)
bun run deploy     # build, then wrangler deploy to ullm.kasvith.me
bun run typecheck
```

Cloudflare Workers Builds (Worker `ullm`): the default `bun run build` and `npx wrangler deploy`; the build installs
Rust there (`WORKERS_CI` set, no `cargo`).

Reference outputs for a model (needs [uv](https://docs.astral.sh/uv/)):

```sh
uv run --with torch --with transformers python -I check/ref.py models/hf/<org>/<repo>
```

Supported architectures: Llama, Mistral, Qwen2, Qwen3 (bf16/f16/f32 safetensors).
