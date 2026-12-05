// checks: one model against its reference, check/refs/<org>__<repo>.json (from check/ref.py): tokenizer cases, the
// prompt's ids, the chat template, greedy generation and a long multi-chunk prompt, token for token (but for a step
// the reference nearly tied on: follow()); a prompt's KV cache must come out the same however it was chunked. Then a
// snapshot mid-generation resumes in a fresh runtime, and its tokens must equal one uninterrupted run.
// quant 8 or 4: the model quantized. It can't match transformers token for token, so generation is checked by
// teacher-forced agreement instead: how often the greedy pick after each prefix of the reference is the reference's.
// vocab: boot()'s, the output vocabulary pruned; generation then matches only while no pick falls outside it.
// Whisper (speech to text): the tokenizer cases, and the transcript of the reference's clip (made by macOS `say`, which
// must still make the same PCM), greedy, token for token.
// The library of bun run check:models (models.ts).
import { tmpdir } from "node:os";
import { local, root } from "./dawn.ts"; // first: before host.ts loads
import { chatTemplate, type Message } from "../host/chat.ts";
import { boot, type BootOptions, type Runtime } from "../host/host.ts";

type Gen = { prompt: string; prompt_ids: number[]; gen_ids: number[]; text: string; margin?: number[] };
type Ref = {
  messages: Message[];
  prompt: string;
  prompt_ids: number[];
  toks: [string, number[]][];
  gen_ids: number[];
  text: string | null;
  margin?: number[];
  long?: Gen;
  speech?: { voice: string; text: string; sha256: string };
};
export type Result = Record<string, any> & { model: string; pass: boolean };

// What a working kernel reaches on the reference models (q8: 1.0; q4: 0.94-1.0 from 0.5B up, 0.83 on SmolLM2-135M,
// which 4 bits are too few for). A broken one gets near 0.
const AGREE = { 8: 0.9, 4: 0.5 };
const DEEP = 1500; // decode speed is also measured this deep into a context
const TIE = 0.01; // a reference step whose top two logits are this close can go either way (follow())
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const sec = (t: number) => +((performance.now() - t) / 1e3).toFixed(1);
const undated = (s: string) => s.replace(/Today Date: \d\d \w{3} \d{4}/, "Today Date: -"); // Llama 3's: strftime_now

export async function check(id: string, quant: 0 | 4 | 8, vocab = 0): Promise<Result> {
  const res: Result = { model: id, pass: false },
    opts = local(id);
  let llm: Runtime | undefined;
  try {
    const ref: Ref = await Bun.file(`${root}/check/refs/${id.replace("/", "__")}.json`).json();
    let t = performance.now();
    llm = await boot({ ...opts, quant, vocab });
    res.load_s = sec(t);
    res.tok_fail = ref.toks
      .filter(([s, ids]) => !same(llm!.tokenize(s), ids))
      .map(([s, ids]) => ({ s, got: llm!.tokenize(s), want: ids }));
    res.prompt_ok = same(llm.tokenize(ref.prompt), ref.prompt_ids);
    if (ref.speech) {
      Object.assign(res, await transcribe(llm, ref, ref.speech));
      res.pass = !res.tok_fail.length && res.prompt_ok && res.speech_ok && res.gen_ok;
      llm.device.destroy();
      return res;
    }
    const rendered = chatTemplate(llm.meta)?.(ref.messages) ?? ref.messages.map((m) => m.content).join(""); // base model: plain text
    res.template_ok = undated(rendered) === undated(ref.prompt);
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
      [res.gen_match, res.gen_ok] = await follow(llm, ref, ids, !quant);
      if (quant) res.gen_ok = undefined;
      res.text = text;
      if (!res.gen_ok) res.want = ref.text;
      res.prefill_ms = Math.round(first - t);
      res.decode_tok_s = +((n - 1) / ((end - first) / 1e3)).toFixed(1);
    }
    res.chunks_ok = await chunked(llm, ref.long?.prompt_ids ?? ref.prompt_ids);
    if (quant && ref.text != null) {
      // each step adds one reference token, so it's one prefill step (KV for the rest is reused); no pick = eos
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
      [res.long_match, res.long_ok] = await follow(llm, ref.long, ids, true);
      res.long_ok &&= same(llm.tokenize(ref.long.prompt), ref.long.prompt_ids);
    }
    if (ref.long) Object.assign(res, await deep(llm, ref.long.prompt_ids));
    Object.assign(res, await snapshotRoundTrip(llm, ref.prompt, opts));
    res.pass =
      !res.tok_fail.length &&
      res.prompt_ok &&
      res.template_ok &&
      res.gen_ok !== false &&
      res.chunks_ok &&
      res.long_ok !== false &&
      res.agree_ok !== false &&
      res.snap_ok;
  } catch (e) {
    res.error = String((e as Error).stack ?? e);
  }
  llm?.device.destroy();
  return res;
}

/** a result as one line */
export const row = (r: Result, quant: number) =>
  r.listen_ms != null
    ? `${r.pass ? "PASS" : "FAIL"} ${r.model}  tok_fail=${r.tok_fail?.length} prompt=${r.prompt_ok} speech=${r.speech_ok} gen=${r.gen_match} load=${r.load_s}s listen=${r.listen_ms}ms decode=${r.decode_tok_s} tok/s ${r.error ?? ""}`
    : `${r.pass ? "PASS" : "FAIL"} ${r.model}  tok_fail=${r.tok_fail?.length} prompt=${r.prompt_ok} template=${r.template_ok} gen=${r.gen_match} chunks=${r.chunks_ok}${quant ? ` agree=${r.agree}` : ` long=${r.long_match}`} snap=${r.snap_ok} ${r.snap_mb}MB save=${r.snap_s}s resume=${r.resume_s}s load=${r.load_s}s prefill=${r.prefill_ms}ms decode=${r.decode_tok_s} tok/s deep: prefill=${r.deep_prefill_ms}ms decode=${r.deep_tok_s} tok/s (${r.deep_n} tokens at ${DEEP}) ${r.error ?? ""}`;

// Whisper: hear the reference's clip, then transcribe it greedily (following its near ties, as LLMs' generation)
async function transcribe(llm: Runtime, ref: Ref, { voice, text, sha256 }: NonNullable<Ref["speech"]>) {
  const t = `${tmpdir()}/ullm-say-${process.pid}`;
  Bun.spawnSync(["say", "-v", voice, "-o", `${t}.aiff`, text]);
  Bun.spawnSync(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", `${t}.aiff`, `${t}.wav`]);
  const b = new Uint8Array(await Bun.file(`${t}.wav`).arrayBuffer()),
    v = new DataView(b.buffer);
  let at = 12; // RIFF chunks: the samples are "data"'s
  while (String.fromCharCode(...b.subarray(at, at + 4)) !== "data") at += 8 + v.getUint32(at + 4, true);
  const pcm = b.slice(at + 8, at + 8 + v.getUint32(at + 4, true)),
    r: Record<string, unknown> = { speech_ok: new Bun.CryptoHasher("sha256").update(pcm).digest("hex") === sha256 };
  let t0 = performance.now();
  llm.listen(Float32Array.from(new Int16Array(pcm.buffer), (x) => x / 32768));
  for await (const _ of llm.generate(ref.prompt, { max: 1 })); // (the encoder's run ends with the first token)
  r.listen_ms = Math.round(performance.now() - t0);
  const ids: number[] = [];
  t0 = performance.now();
  for await (const _ of llm.generate(ref.prompt, { temp: 0, max: ref.gen_ids.length, ids }));
  r.decode_tok_s = +(ids.length / ((performance.now() - t0) / 1e3)).toFixed(1);
  [r.gen_match, r.gen_ok] = await follow(llm, ref, ids, true);
  return r;
}

// Greedy ids, generated after g's prompt, against g's, token for token: ["matched/all", all matched]. A step the
// reference nearly tied on (its two top logits within TIE: fp32 on a CPU and this runtime's f16 KV cache and sum order
// round differently) may go the other way (ties: true); then the reference's pick is forced and generation goes on.
async function follow(
  llm: Runtime,
  g: Omit<Gen, "prompt" | "text">,
  ids: number[],
  ties: boolean,
): Promise<[string, boolean]> {
  const want = g.gen_ids;
  let at = 0,
    forced = 0;
  for (;;) {
    let k = 0;
    while (k < ids.length && ids[k] === want[at + k]) k++;
    at += k;
    const tied = forced ? ` (${forced} tied)` : "";
    // eos is never emitted by generate(), so it can be one short
    if (at === want.length || (k === ids.length && at === want.length - 1))
      return [`${at}/${want.length}${tied}`, true];
    if (!ties || !((g.margin?.[at] ?? TIE) < TIE)) return [`${at}/${want.length}${tied}`, false];
    forced++;
    at++;
    ids = [];
    for await (const _ of llm.generate([...g.prompt_ids, ...want.slice(0, at)], { max: want.length - at, ids }));
  }
}

// A prompt's KV is bit for bit the same however it was chunked: whole, or grown a cut at a time, as a chat grows (the
// last token alone, as a new chat with the same prompt runs it, too). Prefill has a program per chunk size (lib.rs PRE).
async function chunked(llm: Runtime, src: number[]) {
  const ids = Array.from({ length: 420 }, (_, i) => src[i % src.length]!);
  const kv = async (cuts: number[]) => {
    llm.reset();
    for (const at of cuts) for await (const _ of llm.generate(ids.slice(0, at), { max: 1 }));
    return new Uint8Array(await (await llm.snapshot()).arrayBuffer());
  };
  const cuts = [37, 38, 54, 102, 107, 235, 237, 268, 301, 365, 368, 385, 393, 402, 419, 420];
  const ok = Bun.deepEquals(await kv([420]), await kv(cuts));
  llm.reset();
  return ok;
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

// sampled (so the rng state must carry over too): 8 tokens here, snapshot, the rest in a fresh runtime (its own GPU
// device, wasm and weights)
async function snapshotRoundTrip(llm: Runtime, prompt: string, opts: BootOptions) {
  llm.reset();
  llm.seed(7);
  const whole = await run(llm, prompt, 24);
  llm.reset();
  llm.seed(7);
  const head = await run(llm, prompt, 8);
  let t = performance.now();
  const snap = await llm.snapshot();
  const r: Record<string, unknown> = { snap_s: sec(t), snap_mb: +(snap.size / 1e6).toFixed(1) };
  t = performance.now();
  const resumed = await boot({ ...opts, snap });
  r.resume_s = sec(t);
  const tail = await run(resumed, null, 16);
  resumed.device.destroy();
  r.snap_ok = same(head.length < 8 ? head : head.concat(tail), whole); // eos inside the first 8: nothing to resume
  if (!r.snap_ok) r.snap = { whole, head, tail };
  return r;
}

async function run(llm: Runtime, context: string | null, max: number) {
  const ids: number[] = [];
  for await (const _ of llm.generate(context, { temp: 0.8, max, ids }));
  return ids;
}
