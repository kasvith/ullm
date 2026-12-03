// bench: the runtime's speed on this machine's GPU, without a browser: host.ts on Dawn (the `webgpu` package, Chrome's
// WebGPU engine) under Bun, with the models already in models/hf. Per model and precision: load time; prefill tok/s
// of the ref's long prompt (~350 tokens) and of ~1500 tokens; decode tok/s after the ref's chat prompt and ~1500 tokens
// deep (64 tokens each). Medians of 3. Prints a table and writes bench.json; --base <a saved bench.json> adds the
// change against it. --profile: per-kernel GPU ms (host.ts's profile()) of decode and of prefill's last chunk.
//   bun run bench [model: a substring of RUNS', or any <org>/<repo> with a check/refs file] [quant: 0|4|8] [--profile]
// Dawn here has no GPU process in between, so it runs a little ahead of Chrome. Needs a GPU: not run in CI.
import { resolve } from "node:path";
import { create, globals } from "webgpu";

Object.assign(globalThis, globals);
Object.defineProperty(navigator, "gpu", { value: create([]) });
// host.ts fetches the wasm and the model's files: absolute paths read from disk here, a missing file is a 404
const fetch0 = fetch;
globalThis.fetch = (async (u: string, init?: RequestInit) => {
  if (!u.startsWith("/")) return fetch0(u, init);
  const f = Bun.file(u);
  return (await f.exists())
    ? new Response(f, { headers: { "content-length": String(f.size) } })
    : new Response(null, { status: 404 });
}) as typeof fetch;
console.debug = () => {}; // generate()'s "prefill n new tokens"
const { boot } = await import("../host/host.ts"); // after the globals: it reads GPUBufferUsage on load

const RUNS: [string, 0 | 4 | 8][] = [
  ["Qwen/Qwen2.5-0.5B-Instruct", 0],
  ["Qwen/Qwen2.5-0.5B-Instruct", 8],
  ["Qwen/Qwen2.5-0.5B-Instruct", 4],
  ["unsloth/Llama-3.2-1B-Instruct", 8],
  ["unsloth/Llama-3.2-1B-Instruct", 4],
  ["HuggingFaceTB/SmolLM2-135M-Instruct", 0],
  ["microsoft/phi-1_5", 4],
];
const DEEP = 1500;

const root = resolve(import.meta.dir, ".."),
  args = process.argv.slice(2),
  profile = args.includes("--profile"),
  bi = args.indexOf("--base"),
  base = bi < 0 ? {} : await Bun.file(args[bi + 1]!).json(),
  [want, q] = args.filter((a, i) => !a.startsWith("--") && (bi < 0 || i !== bi + 1));
let runs = RUNS.filter(([m, b]) => (!want || m.includes(want)) && (q == null || b === +q));
if (!runs.length && want?.includes("/")) runs = [[want, +(q ?? 0) as 0 | 4 | 8]];

const cargo = Bun.spawnSync(["cargo", "build", "--release", "--target", "wasm32-unknown-unknown"], {
  cwd: `${root}/runtime`,
});
if (!cargo.success) throw new Error(cargo.stderr.toString());
const wasm = `${root}/runtime/target/wasm32-unknown-unknown/release/ullm.wasm`;

const now = () => performance.now(),
  med = (a: number[]) => a.toSorted((x, y) => x - y)[a.length >> 1]!,
  r1 = (x: number) => Math.round(x * 10) / 10;
const results: Record<string, Record<string, any>> = {},
  rows: Record<string, string | number>[] = [];
for (const [model, quant] of runs) {
  const key = `${model} ${quant ? `q${quant}` : "16-bit"}`;
  console.error(key);
  const ref = await Bun.file(`${root}/check/refs/${model.replace("/", "__")}.json`).json();
  const long: number[] = ref.long.prompt_ids,
    deep = Array.from({ length: DEEP }, (_, i) => long[i % long.length]!);
  let t = now();
  const llm = await boot({ wasm, model: `${root}/models/hf/${model}`, quant });
  const load = (now() - t) / 1e3;
  // prefill: a fresh context up to its first token; decode: 64 more
  const prefill = async (ids: number[]) => {
    llm.reset();
    t = now();
    for await (const _ of llm.generate(ids, { max: 1 }));
    return ids.length / ((now() - t) / 1e3);
  };
  const decode = async () => {
    const ids: number[] = [];
    t = 0;
    for await (const _ of llm.generate(null, { max: 64, ids })) t ||= now();
    if (ids.length < 16) console.error(`  decode: only ${ids.length} tokens before eos`);
    return (ids.length - 1) / ((now() - t) / 1e3);
  };
  const reps: number[][] = [];
  for (let i = 0; i < 3; i++) {
    await prefill(ref.prompt_ids);
    const short = await decode();
    reps.push([await prefill(long), await prefill(deep), short, await decode()]);
  }
  const [pre, preDeep, dec, decDeep] = reps[0]!.map((_, j) => med(reps.map((r) => r[j]!)));
  const r: Record<string, any> = {
    "load s": load,
    "prefill ~350": pre,
    [`prefill ${DEEP}`]: preDeep,
    "decode short": dec,
    [`decode ${DEEP}`]: decDeep,
  };
  results[key] = r;
  const vs = (k: string, v: number) => {
    const b = base[key]?.[k];
    return b ? `${r1(v)} (${v >= b ? "+" : ""}${Math.round((v / b - 1) * 100)}%)` : r1(v);
  };
  rows.push({ run: key, ...Object.fromEntries(Object.entries(r).map(([k, v]) => [k, vs(k, v)])) });
  if (profile) {
    const p: Record<string, any> = {};
    await prefill(ref.prompt_ids);
    await decode();
    p.decode = await llm.profile();
    await prefill(deep);
    await decode();
    p[`decode ${DEEP}`] = await llm.profile();
    await prefill(deep);
    p[`prefill ${DEEP}, last chunk`] = await llm.profile();
    r.profile = p;
    for (const [k, v] of Object.entries(p))
      console.log(
        `${key} ${k}: ${v.gpu_ms_per_token} ms |`,
        v.kernels.map((c: any) => `${c.kernel} ${c.ms_per_token}`).join(", "),
      );
  }
  llm.device.destroy();
}
console.log("tok/s, but load s");
console.table(rows);
await Bun.write(`${root}/bench.json`, JSON.stringify(results, null, 1));
process.exit(); // Dawn keeps the event loop alive
