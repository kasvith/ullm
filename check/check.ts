// /check/?model=<org>/<repo>[&quant=8|4]: one model's checks (checks.ts) in this browser, for a confirmation in a real
// one; the JSON result lands in #out, whose class is ok or bad. bun run check:models runs every model without a browser.
import { check } from "./checks.ts";

const q = new URLSearchParams(location.search),
  model = q.get("model"),
  quant = +(q.get("quant") ?? 0) as 0 | 4 | 8,
  out = document.getElementById("out")!;
if (!model) out.textContent = "/check/?model=<org>/<repo>[&quant=8|4]";
else {
  const res = await check(model, quant, { model, hf: "/hf" }, "/check/refs");
  out.className = res.pass ? "ok" : "bad";
  out.textContent = JSON.stringify(res, null, 1);
}
