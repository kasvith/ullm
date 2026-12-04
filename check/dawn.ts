// dawn: WebGPU without a browser, for the bun scripts here (bench.ts, models.ts): Dawn (the `webgpu` package, Chrome's
// WebGPU engine) under Bun. Import it before host.ts, which reads GPUBufferUsage when it loads. host.ts's fetches of
// absolute paths read from disk (a missing file is a 404), so models load from models/hf. The runtime is built first.
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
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

// One GPU, several worktrees: runs take turns, so one agent's bench isn't timed while another's checks load the GPU. The
// lock is a directory in the repo's shared .git; one left by a process that died is taken over. Processes a run starts
// (models.ts's, one per model) inherit ULLM_GPU_LOCK and don't wait for it again.
const alive = (pid: number) => {
  try {
    return process.kill(pid, 0);
  } catch {
    return false;
  }
};
/** the repo's .git, which every worktree shares */
export const common = Bun.spawnSync(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd: root })
  .stdout.toString()
  .trim();
if (!process.env.ULLM_GPU_LOCK) {
  const lock = `${common}/ullm-gpu.lock`;
  for (let said = false; ; await Bun.sleep(500)) {
    try {
      mkdirSync(lock);
      break;
    } catch {}
    const pid = +(await Bun.file(`${lock}/pid`)
      .text()
      .catch(() => "0"));
    if (pid && !alive(pid)) rmSync(lock, { recursive: true, force: true });
    else if (!said && (said = true)) console.error(`waiting for the GPU: process ${pid || "?"} has it`);
  }
  writeFileSync(`${lock}/pid`, String(process.pid));
  process.on("exit", () => rmSync(lock, { recursive: true, force: true }));
  process.env.ULLM_GPU_LOCK = String(process.pid);
}
/** boot() options for a model in models/hf */
export const local = (id: string) => ({ wasm, model: `${root}/models/hf/${id}` });
