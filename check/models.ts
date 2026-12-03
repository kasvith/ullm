// bun run check:models [<org>/<repo>] [--quant 8|4]: checks.ts for every model in check/refs (or one), without a
// browser: on Dawn (dawn.ts), each model in a process of its own, for a fresh GPU device and memory. -tiny models (random
// weights, check/tiny.py) are skipped when quantized: nothing for 4 or 8 bits to keep. One line per model; exits 1 if
// any fails. A single model also prints its full result when it fails.
import { readdir } from "node:fs/promises";
import { root } from "./dawn.ts"; // first: before host.ts loads
import { check, row } from "./checks.ts";

const args = process.argv.slice(2),
  qi = args.indexOf("--quant"),
  quant = (qi < 0 ? 0 : +args[qi + 1]!) as 0 | 4 | 8,
  id = args.find((a, i) => !a.startsWith("--") && (qi < 0 || i !== qi + 1));

if (id) {
  const r = await check(id, quant);
  console.log(row(r, quant));
  if (!r.pass) console.log(JSON.stringify(r, null, 1));
  process.exit(r.pass ? 0 : 1); // Dawn keeps the event loop alive
}
let pass = true;
for (const f of (await readdir(`${root}/check/refs`)).filter((n) => n.endsWith(".json"))) {
  const m = f.slice(0, -5).replace("__", "/");
  if (quant && m.endsWith("-tiny")) continue;
  const p = Bun.spawn(["bun", import.meta.path, m, ...(quant ? ["--quant", String(quant)] : [])], {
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
