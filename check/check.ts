// /check?model=<org>/<repo>: tokenizer + greedy generation vs check/refs/<org>__<repo>.json (from check/ref.py)
// /check: every ref, one model per iframe (each gets a fresh GPU device)
// Also: snapshot mid-generation, resume in a worker, and the tokens must equal one uninterrupted run.
// ?quant=8 or 4: the models quantized. They can't match transformers token for token, so generation is checked by
// teacher-forced agreement instead: how often the greedy pick after each prefix of the reference is the reference's.
import { chatTemplate, type Message } from "../host/chat.ts";
import { boot, type Runtime } from "../host/host.ts";
import type { Request } from "../host/worker.ts";

type Gen = { prompt: string; prompt_ids: number[]; gen_ids: number[]; text: string };
type Ref = {
  messages: Message[];
  prompt: string;
  prompt_ids: number[];
  toks: [string, number[]][];
  gen_ids: number[];
  text: string | null;
  long?: Gen;
};
type Result = Record<string, any> & { model: string; pass: boolean };

const q = new URLSearchParams(location.search),
  model = q.get("model"),
  quant = +(q.get("quant") ?? 0) as 0 | 4 | 8;
// What a working kernel reaches on the reference models (q8: 1.0; q4: 0.9-1.0 from 0.5B up, 0.63 on SmolLM2-135M,
// which 4 bits are too few for; Phi-1.5 0.94). A broken one gets near 0.
const AGREE = { 8: 0.9, 4: 0.5 };
const DEEP = 1500; // decode speed is also measured this deep into a context
const out = document.getElementById("out")!;
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const sec = (t: number) => +((performance.now() - t) / 1e3).toFixed(1);

if (model) {
  const res = await check(model);
  out.className = res.pass ? "ok" : "bad";
  out.textContent = JSON.stringify(res, null, 1);
} else {
  const rows: string[] = [];
  let pass = true;
  for (const f of (await (await fetch("/check/refs.json")).json()) as string[]) {
    const m = f.slice(0, -5).replace("__", "/");
    if (quant && m.endsWith("-tiny")) continue; // random weights (check/tiny.py): nothing for 4 or 8 bits to keep
    out.textContent = rows.concat(`${m} …`).join("\n");
    const frame = document.body.appendChild(document.createElement("iframe"));
    frame.hidden = true;
    frame.src = `/check/?model=${m}${quant ? `&quant=${quant}` : ""}`;
    const r = await new Promise<Result>((done) => {
      const t = setInterval(() => {
        const o = frame.contentDocument?.getElementById("out");
        if (!o?.className) return; // set with the result (its text can be caught half-parsed)
        clearInterval(t);
        done(JSON.parse(o.textContent!));
      }, 250);
    });
    frame.remove();
    pass &&= r.pass;
    rows.push(
      `${r.pass ? "PASS" : "FAIL"} ${m}  tok_fail=${r.tok_fail?.length} prompt=${r.prompt_ok} template=${r.template_ok} gen=${r.gen_match}${quant ? ` agree=${r.agree}` : ` long=${r.long_match}`} snap=${r.snap_ok} ${r.snap_mb}MB save=${r.snap_s}s resume=${r.resume_s}s load=${r.load_s}s prefill=${r.prefill_ms}ms decode=${r.decode_tok_s} tok/s deep: prefill=${r.deep_prefill_ms}ms decode=${r.deep_tok_s} tok/s (${r.deep_n} tokens at ${DEEP}) ${r.error ?? ""}`,
    );
  }
  out.className = pass ? "ok" : "bad";
  out.textContent = rows.join("\n");
}

async function check(id: string): Promise<Result> {
  const res: Result = { model: id, pass: false };
  try {
    const ref: Ref = await (await fetch(`/check/refs/${id.replace("/", "__")}.json`)).json();
    let t = performance.now();
    const llm = await boot({ model: id, hf: "/hf", quant });
    res.load_s = sec(t);
    res.tok_fail = ref.toks
      .filter(([s, ids]) => !same(llm.tokenize(s), ids))
      .map(([s, ids]) => ({ s, got: llm.tokenize(s), want: ids }));
    res.prompt_ok = same(llm.tokenize(ref.prompt), ref.prompt_ids);
    const rendered = chatTemplate(llm.meta)?.(ref.messages) ?? ref.messages.map((m) => m.content).join(""); // base model: plain text
    res.template_ok = rendered === ref.prompt;
    if (!res.template_ok) res.template = { got: rendered, want: ref.prompt };
    if (ref.text != null) {
      const ids: number[] = [];
      let text = "",
        n = 0,
        first = 0;
      t = performance.now();
      for await (const s of llm.generate(ref.prompt, { temp: 0, max: ref.gen_ids.length, ids })) {
        text += s;
        if (!n++) first = performance.now();
      }
      const end = performance.now();
      let k = 0;
      while (k < ids.length && ids[k] === ref.gen_ids[k]) k++;
      res.gen_match = `${k}/${ref.gen_ids.length}`; // eos is never emitted by generate(), so it can be one short
      res.gen_ok = quant ? undefined : k === ref.gen_ids.length || (k === ids.length && k === ref.gen_ids.length - 1);
      res.text = text;
      if (!res.gen_ok) res.want = ref.text;
      res.prefill_ms = Math.round(first - t);
      res.decode_tok_s = +((n - 1) / ((end - first) / 1e3)).toFixed(1);
    }
    if (quant && ref.text != null) {
      // each step adds one reference token, so it's one decode step (KV for the rest is reused); no pick = eos
      const ended = ref.gen_ids.length < 48; // ref.py's max_new_tokens: shorter means it ended with eos
      let agree = 0;
      for (let k = 0; k < ref.gen_ids.length; k++) {
        const got: number[] = [];
        for await (const _ of llm.generate([...ref.prompt_ids, ...ref.gen_ids.slice(0, k)], { max: 1, ids: got }));
        agree += got.length ? +(got[0] === ref.gen_ids[k]) : +(ended && k === ref.gen_ids.length - 1);
      }
      res.agree = +(agree / ref.gen_ids.length).toFixed(2);
      res.agree_ok = res.agree >= AGREE[quant];
      llm.reset();
    }
    if (ref.long && !quant) {
      // several prefill chunks: later chunks attend to the cache earlier ones wrote
      const ids: number[] = [];
      llm.reset();
      for await (const _ of llm.generate(ref.long.prompt, { temp: 0, max: ref.long.gen_ids.length, ids }));
      let k = 0;
      while (k < ids.length && ids[k] === ref.long.gen_ids[k]) k++;
      res.long_match = `${k}/${ref.long.gen_ids.length}`;
      res.long_ok =
        same(llm.tokenize(ref.long.prompt), ref.long.prompt_ids) &&
        (k === ref.long.gen_ids.length || (k === ids.length && k === ref.long.gen_ids.length - 1));
    }
    if (ref.long) Object.assign(res, await deep(llm, ref.long.prompt_ids));
    Object.assign(res, await snapshotRoundTrip(llm, ref.prompt));
    res.pass =
      !res.tok_fail.length &&
      res.prompt_ok &&
      res.template_ok &&
      res.gen_ok !== false &&
      res.long_ok !== false &&
      res.agree_ok !== false &&
      res.snap_ok;
  } catch (e) {
    res.error = String((e as Error).stack ?? e);
  }
  return res;
}

// speed deep into a context: DEEP tokens of the long prompt over and over, then up to 64 greedy ones
async function deep(llm: Runtime, ids: number[]) {
  llm.reset();
  const ctx = Array.from({ length: DEEP }, (_, i) => ids[i % ids.length]!);
  let n = 0,
    first = 0;
  const t = performance.now();
  for await (const _ of llm.generate(ctx, { max: 64 })) if (!n++) first = performance.now();
  const end = performance.now();
  llm.reset();
  return {
    deep_prefill_ms: Math.round(first - t),
    deep_tok_s: +((n - 1) / ((end - first) / 1e3)).toFixed(1),
    deep_n: n,
  };
}

// sampled (so the rng state must carry over too): 8 tokens here, snapshot, the rest in a fresh worker
async function snapshotRoundTrip(llm: Runtime, prompt: string) {
  const run = async (max: number) => {
    const ids: number[] = [];
    for await (const _ of llm.generate(prompt, { temp: 0.8, max, ids }));
    return ids;
  };
  llm.reset();
  llm.seed(7);
  const whole = await run(24);
  llm.reset();
  llm.seed(7);
  const head = await run(8);
  let t = performance.now();
  const snap = await llm.snapshot();
  const r: Record<string, unknown> = { snap_s: sec(t), snap_mb: +(snap.size / 1e6).toFixed(1) };
  const w = new Worker(new URL("../host/worker.ts", import.meta.url), { type: "module" });
  const call = (...msg: Request) =>
    new Promise<any>((ok, bad) => {
      w.onmessage = ({ data: [k, v] }) => (k === "error" ? bad(new Error(v)) : k !== "text" && ok(v));
      w.postMessage(msg);
    });
  t = performance.now();
  await call("boot", { snap, hf: "/hf" });
  r.resume_s = sec(t);
  const tail: number[] = await call("generate", null, { temp: 0.8, max: 16 });
  w.terminate();
  r.snap_ok = same(head.length < 8 ? head : head.concat(tail), whole); // eos inside the first 8: nothing to resume
  if (!r.snap_ok) r.snap = { whole, head, tail };
  return r;
}
