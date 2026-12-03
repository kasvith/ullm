// dawn: WebGPU without a browser, for the bun scripts here (bench.ts, models.ts): Dawn (the `webgpu` package, Chrome's
// WebGPU engine) under Bun. Import it before host.ts, which reads GPUBufferUsage when it loads. host.ts's fetches of
// absolute paths read from disk (a missing file is a 404), so models load from models/hf. The runtime is built first.
import { resolve } from "node:path";
import { create, globals } from "webgpu";

Object.assign(globalThis, globals);
Object.defineProperty(navigator, "gpu", { value: create([]) });
const fetch0 = fetch;
globalThis.fetch = (async (u: string, init?: RequestInit) => {
  if (!u.startsWith("/")) return fetch0(u, init);
  const f = Bun.file(u);
  return (await f.exists())
    ? new Response(f, { headers: { "content-length": String(f.size) } })
    : new Response(null, { status: 404 });
}) as typeof fetch;
console.debug = () => {}; // generate()'s "prefill n new tokens"

export const root = resolve(import.meta.dir, "..");
const cargo = Bun.spawnSync(["cargo", "build", "--release", "--target", "wasm32-unknown-unknown"], {
  cwd: `${root}/runtime`,
});
if (!cargo.success) throw new Error(cargo.stderr.toString());
export const wasm = `${root}/runtime/target/wasm32-unknown-unknown/release/ullm.wasm`;
/** boot() options for a model in models/hf */
export const local = (id: string) => ({ wasm, model: `${root}/models/hf/${id}` });
