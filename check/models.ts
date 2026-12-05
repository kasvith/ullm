// bun run check:models [<org>/<repo>] [--quant 8|4] [--vocab <n>]: checks.ts for every model in check/refs (or one), without a
// browser: on Dawn (dawn.ts), each model in a process of its own, for a fresh GPU device and memory. -tiny models (random
// weights, check/tiny.py) are skipped when quantized: nothing for 4 or 8 bits to keep. One line per model; exits 1 if
// any fails. A single model also prints its full result when it fails.
import { readdir } from "node:fs/promises";
import { root } from "./dawn.ts"; // first: before host.ts loads
import { check, row } from "./checks.ts";

const args = process.argv.slice(2),
  opt = (k: string) => (args.includes(k) ? +args[args.indexOf(k) + 1]! : 0),
  quant = opt("--quant") as 0 | 4 | 8,
  vocab = opt("--vocab"), // boot()'s: the output vocabulary pruned
  id = args.find((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--"));

if (id) {
  const r = await check(id, quant, vocab);
  console.log(row(r, quant));
  if (!r.pass) console.log(JSON.stringify(r, null, 1));
  process.exit(r.pass ? 0 : 1); // Dawn keeps the event loop alive
}
let pass = true;
for (const f of (await readdir(`${root}/check/refs`)).filter((n) => n.endsWith(".json"))) {
  const m = f.slice(0, -5).replace("__", "/");
  if (quant && (m.endsWith("-tiny") || (await Bun.file(`${root}/check/refs/${f}`).json()).speech)) continue; // (Whisper: not quantized yet)
  const p = Bun.spawn(["bun", import.meta.path, m, ...args], {
    env: process.env, // with dawn.ts's ULLM_GPU_LOCK: Bun.spawn's default env is the one the process started with
    stdout: "pipe",
    stderr: "pipe",
  });
  const [o, e] = [await new Response(p.stdout).text(), await new Response(p.stderr).text()];
  const line = o.split("\n").find((l) => /^(PASS|FAIL) /.test(l));
  pass &&= (await p.exited) === 0 && !!line;
  console.log(line ?? `FAIL ${m}  ${e.trim().split("\n").slice(-3).join(" | ")}`);
}
process.exit(pass ? 0 : 1);
