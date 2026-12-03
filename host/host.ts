// The whole "OS" the wasm runtime sees: named files, WebGPU, and the JS RegExp engine.
// No model logic here beyond knowing which files a HF model repo is made of.
// Snapshots: between export calls the wasm instance is just its linear memory (its one mutable global, the stack
// pointer, is back at its start value). Memory + every GPU buffer + the sources of the GPU objects is the whole
// runtime: snapshot() packs it into one file, boot({ snap }) resumes it in any worker or page, no model files needed.
const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
const SMALL = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json"];
const CHUNK = 1 << 26; // weights stream to the GPU in 64 MB pieces
const enc = new TextEncoder(), dec = new TextDecoder();

/** configs + chat template: what a frontend needs to build prompts */
export type Meta = { chat_template?: string } & Record<string, any>;
export type BootOptions = {
  /** URL of ullm.wasm */
  wasm?: string;
  /** HF repo id ("Qwen/Qwen3-0.6B") or a base URL/path ending in the repo's files */
  model?: string;
  hf?: string;
  ctx?: number;
  onProgress?: (what: "weights" | "restore", done: number, total: number) => void;
  /** a Blob from snapshot(): resumes that runtime instead (wasm, model, ctx are then ignored) */
  snap?: Blob;
};
export type GenerateOptions = { temp?: number; topK?: number; max?: number; ids?: number[] };
export type Runtime = Awaited<ReturnType<typeof boot>>;

type Exports = {
  memory: WebAssembly.Memory;
  init(ctx: number): void;
  inbuf(n: number): number;
  tokenize(): number;
  prompt(): number;
  reset(): void;
  forward(logits: number): number;
  sample(temp: number, topK: number): number;
  seed(s: number): void;
  out_ptr(): number;
  out_len(): number;
};
type Upload = { b: number; off: number; n: number; dst: number };
type File = { name: string; bytes: Uint8Array; s?: Stream; uploads?: Upload[]; size?: number };
type SnapHead = { ullm: 1; meta: Meta; app: unknown; mem: number; bufs: number[]; kernels: string[]; binds: [number, number[]][]; parts: number[] };
type Bind = [GPUComputePipeline, GPUBindGroup, number, number[]]; // pipeline, group, kernel handle, buffer handles

export async function boot({ wasm = "/ullm.wasm", model = "", hf = "https://huggingface.co", ctx = 2048, onProgress = () => {}, snap }: BootOptions) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("WebGPU not available");
  const L = adapter.limits;
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxBufferSize: L.maxBufferSize,
      maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    },
  });
  device.onuncapturederror = (e) => console.error("gpu:", e.error.message);

  const S = snap && (await unpack(snap));
  const files = S ? [] : await fetchModel(/^(https?:|\/|\.)/.test(model) ? model : `${hf}/${model}/resolve/main`);
  const named = (n: string) => files.find((f) => f.name === n);

  let mem: WebAssembly.Memory, staging: GPUBuffer | undefined, pending: Promise<void> | undefined, panic: string | undefined;
  let lastRun: Uint32Array | undefined; // the last program run, for profile()
  const ahead = new Map<string, { prog: Uint32Array; cb: GPUCommandBuffer }>(); // per program: its next run's commands
  const bufs: GPUBuffer[] = [], kernels: GPUComputePipeline[] = [], codes: string[] = [], binds: Bind[] = [], regex: Record<string, RegExp> = {};
  const u8 = (p: number, n: number) => new Uint8Array(mem.buffer, p, n);
  const u32 = (p: number, n: number) => new Uint32Array(mem.buffer, p, n);
  const str = (p: number, n: number) => dec.decode(u8(p, n));

  // GPU objects, by handle. Sources are kept so a snapshot can rebuild them under the same handles.
  const mk = {
    buf: (size: number) => bufs.push(device.createBuffer({ size, usage: STORAGE })) - 1,
    kernel: (code: string) => {
      const module = device.createShaderModule({ code });
      module.getCompilationInfo().then((i) => i.messages.forEach((m) => console.error(`wgsl ${m.lineNum}:${m.linePos} ${m.message}\n${code}`)));
      codes.push(code);
      return kernels.push(device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } })) - 1;
    },
    bind: (k: number, ids: number[]) => {
      const pipe = kernels[k]!, entries = ids.map((b, i) => ({ binding: i, resource: { buffer: bufs[b]! } }));
      return binds.push([pipe, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }), k, ids]) - 1;
    },
  };

  const host = {
    host_log: (p: number, n: number) => {
      const s = str(p, n);
      if (!s.startsWith("panic: ")) return console.log(s);
      console.error(s);
      panic = s.split("\n").slice(1).join("\n") || s; // drop "panicked at file:line:" when there is a message
    },
    host_split: (rp: number, rn: number, sp: number, sn: number, out: number) => {
      const re = (regex[rp + ":" + rn] ??= new RegExp(str(rp, rn), "gu"));
      const s = str(sp, sn), ends: number[] = [];
      let at = 0, b = 0;
      const cut = (to: number) => {
        if (to > at) ends.push((b += enc.encode(s.slice(at, to)).length)), (at = to);
      };
      for (const m of s.matchAll(re)) cut(m.index), cut(m.index + m[0].length);
      cut(s.length);
      u32(out, ends.length).set(ends);
      return ends.length;
    },
    file_find: (p: number, n: number) => files.findIndex((f) => f.name === str(p, n)),
    file_len: (f: number) => files[f]!.bytes.length,
    file_read: (f: number, off: number, p: number, n: number) => {
      const file = files[f]!;
      if (off + n > file.bytes.length) throw new Error(`read past ${file.name} header`);
      u8(p, n).set(file.bytes.subarray(off, off + n));
    },
    gpu_buf: (size: number) => mk.buf(Math.ceil(size / 16) * 16 || 16),
    gpu_write: (b: number, off: number, p: number, n: number) => device.queue.writeBuffer(bufs[b]!, off, u8(p, n)),
    gpu_upload: (b: number, f: number, off: number, n: number, dst = 0) => files[f]!.uploads!.push({ b, off, n, dst }), // runs after init(): see below
    gpu_kernel: (p: number, n: number) => mk.kernel(str(p, n)),
    gpu_bind: (k: number, p: number, n: number) => mk.bind(k, [...u32(p, n)]),
    gpu_run: (p: number, n: number) => {
      // A program (decode: a token; prefill: a chunk of prompt tokens) runs the same dispatches every time (tokens and
      // positions are in a buffer), so its next run's commands are encoded right after this submit, while the GPU is busy.
      const prog = u32(p, n * 4), key = `${p}:${n}`, a = ahead.get(key), same = a?.prog.every((v, i) => v === prog[i]);
      device.queue.submit([same ? a!.cb : encode(prog)]);
      lastRun = same ? a!.prog : prog.slice();
      ahead.set(key, { prog: lastRun, cb: encode(lastRun) });
    },
    gpu_read: (b: number, p: number, n: number) => {
      if (!staging || staging.size < n) staging = device.createBuffer({ size: n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const st = staging, enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(bufs[b]!, 0, st, 0, n);
      device.queue.submit([enc.finish()]);
      pending = st.mapAsync(GPUMapMode.READ, 0, n).then(() => {
        u8(p, n).set(new Uint8Array(st.getMappedRange(0, n)));
        st.unmap();
      });
    },
  };

  function encode(prog: Uint32Array) {
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    let last: GPUComputePipeline | undefined;
    for (let i = 0; i < prog.length; i += 4) {
      const [pipe, bg] = binds[prog[i]!]!;
      if (pipe !== last) pass.setPipeline((last = pipe));
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(prog[i + 1]!, prog[i + 2], prog[i + 3]);
    }
    pass.end();
    return enc.finish();
  }

  const wasmBytes = S ? await S.parts[0]!.arrayBuffer() : await (await fetch(wasm)).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(wasmBytes, { host });
  const ex = instance.exports as unknown as Exports;
  mem = ex.memory;
  let meta: Meta, done = 0;
  if (S) {
    const m = new Uint8Array(await S.parts[1]!.arrayBuffer());
    mem.grow((S.mem - mem.buffer.byteLength) / 65536);
    new Uint8Array(mem.buffer).fill(0, m.length).set(m);
    const total = S.parts.slice(2).reduce((a, p) => a + p.size, 0);
    for (const [i, size] of S.bufs.entries()) {
      const b = bufs[mk.buf(size)]!, part = S.parts[2 + i]!;
      for (let at = 0; at < part.size; at += CHUNK) {
        const c = new Uint8Array(await part.slice(at, at + CHUNK).arrayBuffer());
        device.queue.writeBuffer(b, at, c);
        onProgress("restore", (done += c.length), total);
      }
    }
    S.kernels.forEach((code) => mk.kernel(code));
    S.binds.forEach(([k, ids]) => mk.bind(k, ids));
    meta = S.meta;
  } else {
    try {
      ex.init(ctx);
    } catch (e) {
      throw new Error(panic ?? (e as Error).message); // e.g. "model_type gemma2 not supported yet"
    }
    const total = files.reduce((a, f) => a + (f.size ?? 0), 0);
    // init() queued every tensor upload; now stream each shard once, front to back, straight into GPU buffers
    await Promise.all(files.filter((f) => f.s).map(async ({ s, uploads }) => {
      uploads!.sort((a, b) => a.off - b.off);
      for (const u of uploads!) {
        await s!.take(u.off - s!.pos, false); // skip tensors the model doesn't use
        for (let at = 0; at < u.n; ) {
          const n = Math.min(u.n - at, CHUNK), chunk = (await s!.take(n))!;
          device.queue.writeBuffer(bufs[u.b]!, u.dst + at, n % 4 ? pad4(chunk) : chunk);
          at += n;
          onProgress("weights", (done += n), total);
        }
      }
      s!.cancel();
    }));
    const text = (n: string) => named(n) && dec.decode(named(n)!.bytes);
    meta = { chat_template: text("chat_template.jinja") || undefined };
    for (const n of ["config.json", "generation_config.json", "tokenizer_config.json"]) meta[n] = named(n) && JSON.parse(text(n) as string);
  }
  await device.queue.onSubmittedWorkDone();

  const out = () => u8(ex.out_ptr(), ex.out_len()).slice();
  const put = (text: string) => {
    const b = enc.encode(text);
    u8(ex.inbuf(b.length), b.length).set(b);
  };

  // Stream decoded text continuing `context` (the full conversation, special tokens allowed).
  // KV for the part of `context` already processed is reused. Pass `ids: []` to collect token ids.
  // context null: keep generating from where the runtime is (e.g. right after boot({ snap })).
  async function* generate(context: string | null, { temp = 0, topK = 40, max = 256, ids }: GenerateOptions = {}) {
    if (context != null) {
      put(context);
      const todo = ex.prompt();
      if (todo < 0) throw new Error("context empty or longer than ctx");
      console.debug(`ullm: prefill ${todo} new tokens`);
    }
    const d = new TextDecoder();
    for (let i = 0; i < max; i++) {
      while (!ex.forward(+(temp > 0))); // greedy reads back only the GPU's argmax
      await pending;
      const id = ex.sample(temp, topK);
      if (id < 0) break;
      ids?.push(id);
      yield d.decode(out(), { stream: true });
    }
    const tail = d.decode();
    if (tail) yield tail;
  }
  const tokenize = (text: string) => {
    put(text);
    const n = ex.tokenize();
    return [...new Uint32Array(out().buffer, 0, n)];
  };

  // One file: u64 header length, JSON header, then the parts it sizes (wasm, memory, each GPU buffer) back to back.
  // Call between generate() steps. `app`: any JSON the frontend wants back on resume (e.g. its messages).
  async function snapshot(app: unknown = null) {
    await pending;
    const parts = [new Blob([wasmBytes]), new Blob([trim(new Uint8Array(mem.buffer))])];
    for (const b of bufs) parts.push(await readBuf(b));
    const head: SnapHead = { ullm: 1, meta, app, mem: mem.buffer.byteLength, bufs: bufs.map((b) => b.size), kernels: codes, binds: binds.map((b) => [b[2], b[3]]), parts: parts.map((p) => p.size) };
    const h = enc.encode(JSON.stringify(head)), n = new DataView(new ArrayBuffer(8));
    n.setBigUint64(0, BigInt(h.length), true);
    return new Blob([n, h, ...parts]);
  }
  async function readBuf(b: GPUBuffer) {
    const st = device.createBuffer({ size: Math.min(b.size, CHUNK), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const chunks: Uint8Array<ArrayBuffer>[] = [];
    for (let at = 0; at < b.size; at += st.size) {
      const n = Math.min(st.size, b.size - at), e = device.createCommandEncoder();
      e.copyBufferToBuffer(b, at, st, 0, n);
      device.queue.submit([e.finish()]);
      await st.mapAsync(GPUMapMode.READ, 0, n);
      chunks.push(new Uint8Array(st.getMappedRange(0, n)).slice());
      st.unmap();
    }
    st.destroy();
    chunks.push(trim(chunks.pop()!)); // ponytail: only the last 64 MB trimmed; it is what holds unused KV rows
    return new Blob(chunks);
  }

  // Dev tool: GPU time of one token, and what each kernel costs in it (the token re-timed without that kernel's
  // dispatches). Replays the last token's dispatches, which scribbles over activations and that token's KV row:
  // the context is reset afterwards.
  async function profile(reps = 20) {
    if (!lastRun) throw new Error("generate a token first");
    const prog = Array.from({ length: lastRun.length / 4 }, (_, i) => [...lastRun!.subarray(i * 4, i * 4 + 4)] as [number, number, number, number]);
    const label = ([bg]: (typeof prog)[number]) => {
      const code = codes[binds[bg]![2]]!, c = (n: string) => code.match(new RegExp(`const ${n} = (\\w+)`))?.[1]?.replace(/u$/, "");
      const name = code.match(/^\/\/ (\w+):/m)?.[1] ?? "?";
      return name === "matvec" || name === "matmul" ? `${name} ${c("ROWS")}x${c("COLS")}${c("GLU") === "true" ? " gate/up" : ""}` : name;
    };
    const time = async (ds: typeof prog) => {
      const t = performance.now(), e = device.createCommandEncoder(), pass = e.beginComputePass();
      for (let i = 0; i < reps; i++)
        for (const [bg, x, y, z] of ds) pass.setPipeline(binds[bg]![0]), pass.setBindGroup(0, binds[bg]![1]), pass.dispatchWorkgroups(x, y, z);
      pass.end();
      device.queue.submit([e.finish()]);
      await device.queue.onSubmittedWorkDone();
      return (performance.now() - t) / reps;
    };
    await time(prog); // clocks up
    const all = await time(prog), labels = prog.map(label), r2 = (x: number) => Math.round(x * 100) / 100;
    const kernels = [];
    for (const l of new Set(labels)) {
      const without = await time(prog.filter((_, i) => labels[i] !== l));
      kernels.push({ kernel: l, count: labels.filter((x) => x === l).length, ms_per_token: r2(all - without) });
    }
    ex.reset();
    return { dispatches: prog.length, gpu_ms_per_token: r2(all), kernels: kernels.sort((a, b) => b.ms_per_token - a.ms_per_token) };
  }

  // The first GPU run after a load is slow (~0.5 s for a 1B model, once: the weights' first touch?), so pay it here,
  // while "loading", instead of on the first message: a prefill and a decode step, then forget them. A restored
  // snapshot keeps its context, so it skips this.
  if (!S) {
    for await (const _ of generate("Hello, world", { max: 2 }));
    ex.reset();
  }

  return { generate, tokenize, reset: () => ex.reset(), seed: (s: number) => ex.seed(s), snapshot, profile, app: S?.app as any, meta, device };
}

// model repo -> file table: { name, bytes } (bytes = a whole small file, or just a shard's safetensors header;
// shards also carry s, the stream positioned after the header, and size)
async function fetchModel(base: string) {
  const get = (f: string) => fetch(`${base}/${f}`);
  const files: File[] = [];
  await Promise.all(SMALL.map(async (name) => {
    const r = await get(name);
    if (r.ok) files.push({ name, bytes: new Uint8Array(await r.arrayBuffer()) });
  }));
  const named = (n: string) => files.find((f) => f.name === n);
  if (!named("config.json")) throw new Error(`no config.json at ${base} (wrong repo id, or gated?)`);

  const index = named("model.safetensors.index.json");
  const shards: string[] = index ? [...new Set(Object.values(JSON.parse(dec.decode(index.bytes)).weight_map as Record<string, string>))] : ["model.safetensors"];
  await Promise.all(shards.map(async (name) => {
    const r = await get(name);
    if (!r.ok || !r.body) throw new Error(`${name}: ${r.status}`);
    const s = stream(r.body);
    const n8 = (await s.take(8))!;
    const head = (await s.take(Number(new DataView(n8.buffer).getBigUint64(0, true))))!;
    const bytes = new Uint8Array(8 + head.length);
    bytes.set(n8);
    bytes.set(head, 8);
    files.push({ name, bytes, s, uploads: [], size: +(r.headers.get("content-length") ?? 0) });
  }));
  return files;
}

// a snapshot Blob -> its header, with parts[] as lazy Blob slices
async function unpack(blob: Blob) {
  let S: (Omit<SnapHead, "parts"> & { parts: Blob[] }) | undefined;
  try {
    const n = Number(new DataView(await blob.slice(0, 8).arrayBuffer()).getBigUint64(0, true));
    const head: SnapHead = JSON.parse(dec.decode(await blob.slice(8, 8 + n).arrayBuffer()));
    let at = 8 + n;
    S = { ...head, parts: head.parts.map((len) => blob.slice(at, (at += len))) };
  } catch {}
  if (S?.ullm !== 1) throw new Error("not an ullm snapshot");
  return S;
}

// drop trailing zero bytes (whole u32s): a fresh buffer is zero there anyway
function trim(a: Uint8Array<ArrayBuffer>) {
  let n = a.length;
  while (n && !a[n - 1]) n--;
  return a.subarray(0, Math.ceil(n / 4) * 4);
}

function pad4(a: Uint8Array<ArrayBuffer>) {
  const p = new Uint8Array(Math.ceil(a.length / 4) * 4);
  p.set(a);
  return p;
}

// sequential reader over a fetch body: take(n) returns exactly n bytes (or skips them when keep = false)
type Stream = ReturnType<typeof stream>;
function stream(body: ReadableStream<Uint8Array>) {
  const r = body.getReader();
  let cur: Uint8Array = new Uint8Array(0), at = 0;
  const s = {
    pos: 0,
    async take(n: number, keep = true) {
      const out = keep ? new Uint8Array(n) : null;
      for (let got = 0; got < n; ) {
        if (at === cur.length) {
          const { done, value } = await r.read();
          if (done) throw new Error("weights: unexpected end of file");
          (cur = value), (at = 0);
        }
        const k = Math.min(n - got, cur.length - at);
        out?.set(cur.subarray(at, at + k), got);
        (at += k), (got += k);
      }
      s.pos += n;
      return out;
    },
    cancel: () => r.cancel(),
  };
  return s;
}
