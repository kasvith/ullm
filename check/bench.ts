// bench: the runtime's speed on this machine's GPU, without a browser: host.ts on Dawn (dawn.ts), with the models
// already in models/hf. Per model and precision: load time; prefill tok/s of the ref's long prompt (~350 tokens), of
// ~1500 tokens and of 4096 where the context takes it (attention's share grows with length); decode tok/s after the
// ref's chat prompt, ~1500 tokens deep and 4096 deep where the context takes it (64 tokens each); first +n: ms to a
// chat follow-up's first token, n = 1, 16 or 48 new prompt tokens on the long prompt, cached. Best of 3: the GPU is
// shared, and others only ever slow a run down. Prints a table, each number with its change against the last run of
// the same model and precision: main's, kept in the repo's shared .git (ullm-bench-main.json), so a worktree compares
// with main without running it; else this checkout's, in bench.json (gitignored). --base <a saved one>: against that.
// --profile: per-kernel GPU ms (host.ts's profile()) of decode (short, 1500 and 4096 deep), of prefill's last chunk
// (at 1500 and 4096) and of a follow-up's 16 tokens.
// --vocab <n>: boot()'s output vocabulary pruned to n.
//   bun run bench [model: a substring of RUNS', or any <org>/<repo> with a check/refs file] [0|4|8] [--profile] [--vocab <n>]
// Dawn here has no GPU process in between, so it runs a little ahead of Chrome. Needs a GPU: not run in CI.
import { common, local, root } from "./dawn.ts"; // first: before host.ts loads
import { boot } from "../host/host.ts";

const RUNS: [string, 0 | 4 | 8][] = [
  ["Qwen/Qwen2.5-0.5B-Instruct", 0],
  ["Qwen/Qwen2.5-0.5B-Instruct", 8],
  ["Qwen/Qwen2.5-0.5B-Instruct", 4],
  ["Qwen/Qwen2.5-0.5B-Instruct-AWQ", 4], // published in 4 bits: repack.wgsl's Q4Z
  ["unsloth/Llama-3.2-1B-Instruct", 8],
  ["unsloth/Llama-3.2-1B-Instruct", 4],
  ["HuggingFaceTB/SmolLM2-135M-Instruct", 0],
  ["microsoft/phi-1_5", 4],
];
const DEEP = 1500,
  LONG = 4096;

const args = process.argv.slice(2),
  profile = args.includes("--profile"),
  bi = args.indexOf("--base"),
  vocab = args.includes("--vocab") ? +args[args.indexOf("--vocab") + 1]! : 0,
  onMain = Bun.spawnSync(["git", "branch", "--show-current"], { cwd: root }).stdout.toString().trim() === "main",
  shared = `${common}/ullm-bench-main.json`,
  file = onMain ? shared : `${root}/bench.json`,
  last = await Bun.file(file)
    .json()
    .catch(() => ({})),
  main = onMain
    ? last
    : await Bun.file(shared)
        .json()
        .catch(() => ({})),
  base = bi < 0 ? { ...last, ...main } : await Bun.file(args[bi + 1]!).json(),
  pos = args.filter((a, i) => !a.startsWith("--") && !["--base", "--vocab"].includes(args[i - 1]!)),
  q = pos.find((a) => /^[048]$/.test(a)),
  want = pos.find((a) => a !== q);
let runs = RUNS.filter(([m, b]) => (!want || m.includes(want)) && (q == null || b === +q));
if (!runs.length && want?.includes("/")) runs = [[want, +(q ?? 0) as 0 | 4 | 8]];

const now = () => performance.now(),
  r1 = (x: number) => Math.round(x * 10) / 10;
const results: Record<string, Record<string, any>> = {},
  rows: Record<string, string | number>[] = [];
for (const [model, quant] of runs) {
  const key = `${model} ${quant ? `q${quant}` : "16-bit"}${vocab ? ` vocab ${vocab}` : ""}`; // (pruned: never main's plain numbers)
  console.error(key);
  const ref = await Bun.file(`${root}/check/refs/${model.replace("/", "__")}.json`).json();
  const long: number[] = ref.long.prompt_ids,
    rep = (n: number) => Array.from({ length: n }, (_, i) => long[i % long.length]!),
    deep = rep(DEEP);
  let t = now();
  const llm = await boot({ ...local(model), quant, vocab });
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
  // a chat follow-up's first token: n new prompt tokens on the long prompt, cached. ms
  const follow = async (n: number) => {
    await prefill(long);
    t = now();
    for await (const _ of llm.generate(rep(long.length + n), { max: 1 }));
    return now() - t;
  };
  const reps: number[][] = [],
    firsts: number[][] = [],
    far = llm.ctx > LONG ? rep(LONG) : null;
  for (let i = 0; i < 3; i++) {
    await prefill(ref.prompt_ids);
    const short = await decode();
    const a = await prefill(long),
      c = far ? await prefill(far) : 0,
      cd = far ? await decode() : 0;
    reps.push([a, await prefill(deep), c, short, await decode(), cd]);
    firsts.push([await follow(1), await follow(16), await follow(48)]);
  }
  const [pre, preDeep, preLong, dec, decDeep, decLong] = reps[0]!.map((_, j) => Math.max(...reps.map((r) => r[j]!)));
  const [f1, f16, f48] = firsts[0]!.map((_, j) => Math.min(...firsts.map((r) => r[j]!)));
  const r: Record<string, any> = {
    "load s": load,
    "prefill ~350": pre,
    [`prefill ${DEEP}`]: preDeep,
    ...(far && { [`prefill ${LONG}`]: preLong }),
    "decode short": dec,
    [`decode ${DEEP}`]: decDeep,
    ...(far && { [`decode ${LONG}`]: decLong }),
    "first +1": f1,
    "first +16": f16,
    "first +48": f48,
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
    await follow(16);
    p["first +16"] = await llm.profile();
    if (far) {
      await prefill(far);
      p[`prefill ${LONG}, last chunk`] = await llm.profile();
      await prefill(far);
      await decode();
      p[`decode ${LONG}`] = await llm.profile();
    }
    r.profile = p;
    for (const [k, v] of Object.entries(p))
      console.log(
        `${key} ${k}: ${v.gpu_ms_per_token} ms |`,
        v.kernels.map((c: any) => `${c.kernel} ${c.ms_per_token}`).join(", "),
      );
  }
  llm.device.destroy();
}
console.log("tok/s, but load s, and first: ms to a follow-up's first token, n new prompt tokens on ~350 cached");
console.log(
  `changes: against ${bi < 0 ? (onMain ? "main's last run" : "main's last run, else this checkout's") : args[bi + 1]}`,
);
console.table(rows);
await Bun.write(file, JSON.stringify({ ...last, ...results }, null, 1));
process.exit(); // Dawn keeps the event loop alive
