# ullm

By [Kasun Vithanage](https://kasvith.me). Live at [ullm.kasvith.me](https://ullm.kasvith.me).

LLM inference in the browser: a Rust runtime compiled to WebAssembly that drives WebGPU directly.
The JavaScript host is a thin syscall layer (files, GPU buffers and kernels, regex); the model code,
tokenizer and sampler live in wasm. Models load straight from Hugging Face safetensors, once: the
browser keeps them. Weights can be stored as 8-bit or 4-bit integers, quantized on the GPU as they load
(at 4 bits, the few matrices it hurts most stay at 8); the browser then keeps those too (in OPFS), and
later loads skip the quantizing.

Speech to text too, in a mode of its own (no chat model needed: record, or open an audio file) or from the message
box's mic: Whisper (its encoder and decoder in the same runtime, the log-mel spectrogram a kernel of its own) writes it
down on the GPU.

A conversation can be saved to a file of a few MB (its tokens, the KV cache rows in use, the sampler's
state) and resumed in another tab or worker: the model loads as usual, the conversation picks up where it was.

## Layout

- `runtime/` — Rust → `wasm32-unknown-unknown`: model, tokenizer, sampler, WGSL kernels
- `host/` — TypeScript host: `host.ts` (WebGPU + wasm glue, snapshots), `chat.ts` (chat templates), `worker.ts`
- `app/` — chat UI: React (with React Compiler), Tailwind, shadcn/ui
- `check/` — correctness and speed scripts on Dawn under Bun: runtime vs Hugging Face transformers (`ref.py` writes
  `refs/`), and the bench
- `vite.config.ts`, `vite.plugin.ts` — dev server: HF mirror (`/hf`, cached in `models/`), wasm build (`/ullm.wasm`)

## Develop

Needs [Bun](https://bun.sh), Rust with the `wasm32-unknown-unknown` target, and Chrome (WebGPU).

```sh
bun install
bun run dev        # http://127.0.0.1:8080 (chat)
bun run verify     # reference checks at 16-bit, 8- and 4-bit, then the speed bench (needs a GPU; not in CI)
bun run build      # dist/: the Cloudflare Worker's static assets (wrangler.jsonc)
bun run deploy     # build, then wrangler deploy to ullm.kasvith.me
bun run typecheck
```

GitHub Actions ([ci.yml](.github/workflows/ci.yml)) builds every push and deploys it with wrangler: main to
ullm.kasvith.me, other branches as Previews at `https://<branch>-ullm.kasvith.workers.dev`. It needs the repository
secrets `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`.

Reference outputs for a model (needs [uv](https://docs.astral.sh/uv/)):

```sh
uv run --with torch --with transformers python -I check/ref.py models/hf/<org>/<repo>
```

`bun run check:models [<org>/<repo>] [--quant 8|4]` compares the runtime with them. Quantized: agreement with the
reference's greedy tokens, teacher-forced.

Supported architectures: Llama, Mistral, Qwen2, Qwen3, Phi-3/3.5/4-mini and Phi-1/1.5/2 (bf16/f16/f32 safetensors;
stored as is, or 8-/4-bit); for speech to text, Whisper (as stored).
