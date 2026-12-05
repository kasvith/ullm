// The whole "OS" the wasm runtime sees: named files, WebGPU, and the JS RegExp engine.
// No model logic here beyond knowing which files a HF model repo is made of.
// Snapshots: what init() makes of a model is the same every time, so a snapshot is just the context on top of it: the
// tokens, the sampler's rng, and the KV cache rows in use (MBs, not the GBs of weights). boot({ snap }) loads the
// model as usual, then puts those back.
// That sameness also lets a model quantized once load as the GPU held it: its weight buffers kept in OPFS (keep()).
const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
const SMALL = [
  "config.json",
  "generation_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "chat_template.jinja",
  "model.safetensors.index.json",
];
const CHUNK = 1 << 26; // weights stream to the GPU in 64 MB pieces
const enc = new TextEncoder(),
  dec = new TextDecoder();

/** configs + chat template: what a frontend needs to build prompts */
export type Meta = { chat_template?: string } & Record<string, any>;
// No WebGPU to run on. api: the browser has WebGPU but offered no GPU (acceleration off, a blocked driver); without it
// the browser lacks WebGPU altogether. Thrown before anything downloads.
export class NoWebGPU extends Error {
  readonly api = !!navigator.gpu;
  constructor() {
    super(navigator.gpu ? "WebGPU found no GPU to use" : "This browser has no WebGPU");
  }
}
export type BootOptions = {
  /** URL of ullm.wasm */
  wasm?: string;
  /** HF repo id ("Qwen/Qwen3-0.6B") or a base URL/path ending in the repo's files */
  model?: string;
  hf?: string;
  /** context length in tokens; default: as long as the model takes, within a GPU memory budget for the KV cache */
  ctx?: number;
  /** store matrices as 8-bit or 4-bit integers (quantized on the GPU while loading); default: as the files have them */
  quant?: 0 | 4 | 8;
  /** output only token ids below this, and the special tokens past them: decode skips scoring the rest (in byte-level
   * BPE vocabs, the rarer tokens: most of other scripts'); a reply that wanted one gets the likeliest kept token
   * instead. Default 0: all */
  vocab?: number;
  onProgress?: (what: "weights", done: number, total: number) => void;
  /** a Blob from snapshot(): resumes that runtime (its wasm, model, ctx, quant and vocab; those options are then ignored) */
  snap?: Blob;
};
export type GenerateOptions = { temp?: number; topK?: number; max?: number; ids?: number[] };
export type Runtime = Awaited<ReturnType<typeof boot>>;

type Exports = {
  memory: WebAssembly.Memory;
  init(ctx: number, bits: number, sg: number, budget: number, vocab: number): number;
  inbuf(n: number): number;
  tokenize(): number;
  prompt(): number;
  prompt_ids(): number;
  listen(): number;
  state(): number;
  save(): number;
  load(): number;
  reset(): void;
  forward(logits: number): number;
  run_ahead(): number;
  sample(temp: number, topK: number): number;
  seed(s: number): void;
  out_ptr(): number;
  out_len(): number;
};
// file bytes [off, off + n) -> buffer b at dst; with k: through kernel k instead, a 64 MB piece at a time (quant.wgsl:
// dst is then the first group, gb file bytes per group, qoff where the scales start)
type Upload = { b: number; off: number; n: number; dst: number; k?: number; gb?: number; qoff?: number };
type File = {
  name: string;
  bytes: Uint8Array<ArrayBuffer>;
  s?: Stream;
  uploads?: Upload[];
  size?: number;
  rev?: string;
};
type SnapHead = {
  ullm: 2;
  model: string;
  rev?: string; // the commit the weights came from (HF's x-repo-commit); none for a model from elsewhere
  ctx: number;
  quant: number;
  vocab?: number;
  kv?: "f16"; // the KV rows' type; none: f32 (before f16)
  app: unknown;
  context: number[];
  parts: number[];
};
type Bind = [GPUComputePipeline, GPUBindGroup, number, number[]]; // pipeline, group, kernel handle, buffer handles

export async function boot({
  wasm = "/ullm.wasm",
  model = "",
  hf = "https://huggingface.co",
  ctx = 0,
  quant = 0,
  vocab = 0,
  onProgress = () => {},
  snap,
}: BootOptions) {
  // Full WebGPU, else compatibility mode: what Chrome offers on GPUs it doesn't enable WebGPU for (on Linux, Intel
  // before Gen12; NVIDIA on Mesa), over OpenGL ES. Same kernels and results, slower. A compat device starts with lower
  // limits (4 storage buffers, 128 invocations), so ask for what the kernels use, up to what the adapter has.
  let compat = false;
  const adapter =
    (await navigator.gpu?.requestAdapter()) ??
    ((compat = true), await navigator.gpu?.requestAdapter({ featureLevel: "compatibility" }));
  if (!adapter) throw new NoWebGPU();
  const L = adapter.limits;
  const device = await adapter.requestDevice({
    requiredFeatures: (["subgroups"] as GPUFeatureName[]).filter((f) => adapter.features.has(f)),
    requiredLimits: {
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxBufferSize: L.maxBufferSize,
      maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
      maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage,
      maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupSizeX: L.maxComputeWorkgroupSizeX,
    },
  });
  device.onuncapturederror = (e) => console.error("gpu:", e.error.message);

  const S = snap && (await unpack(snap));
  if (S) ({ model, ctx, quant, vocab = 0 } = S as { model: string; ctx: number; quant: 0 | 4 | 8; vocab?: number });
  let base = /^(https?:|\/|\.)/.test(model) ? model : `${hf}/${model}/resolve/main`;
  const main = async () => (await cached(`${base}/config.json`)).headers.get("x-repo-commit") ?? undefined;
  // Weights quantized before, at this commit (a resume's own, else main's, as the cache says), are kept in OPFS: their
  // file table runs init(), and if it asks for them as they were made (recipe, below), they load from there. Not at
  // 16 bits: there the files are what the GPU holds, and the cache keeps them. Without OPFS (or off https): neither.
  const pin = quant && navigator.storage && crypto.subtle ? (S ? S.rev : await main()) : undefined;
  const entry = pin && [encodeURIComponent(model), pin, quant].join(" ");
  // progress: weights bytes as they arrive, so a download shows from its first MB (total: once every shard has answered)
  let done = 0,
    total = 0;
  const tick = (n: number) => onProgress("weights", (done += n), total);
  const store = entry ? await kept(entry, tick) : undefined;
  // a resume loads the weights it was saved with: from main while main is still that commit (so, usually, from the
  // cache), else from that commit
  if (!store && S?.rev && (await main()) !== S.rev) base = base.replace(/main$/, S.rev);
  const files = store?.files ?? (await fetchModel(base, tick));
  const rev = files.find((f) => f.name === "config.json")!.rev;
  const named = (n: string) => files.find((f) => f.name === n);

  let mem: WebAssembly.Memory, panic: string | undefined;
  const reads: Promise<void>[] = [], // readbacks in flight, oldest first
    staged: GPUBuffer[] = []; // their staging buffers, once free
  let lastRun: Uint32Array | undefined; // the last program run, for profile()
  const ahead = new Map<string, { prog: Uint32Array; cb: GPUCommandBuffer }>(); // per program: its next run's commands
  const bufs: GPUBuffer[] = [],
    kernels: GPUComputePipeline[] = [],
    codes: string[] = [],
    binds: Bind[] = [],
    regex: Record<string, RegExp> = {};
  let writes: [number, number, Uint8Array<ArrayBuffer>][] | undefined = entry ? [] : undefined; // init()'s, for the recipe
  const u8 = (p: number, n: number) => new Uint8Array(mem.buffer, p, n);
  const u32 = (p: number, n: number) => new Uint32Array(mem.buffer, p, n);
  const str = (p: number, n: number) => dec.decode(u8(p, n));

  // GPU objects, by handle (kernel sources kept for profile()'s labels)
  const mk = {
    buf: (size: number) => bufs.push(device.createBuffer({ size, usage: STORAGE })) - 1,
    kernel: (code: string) => {
      const module = device.createShaderModule({ code });
      module
        .getCompilationInfo()
        .then((i) => i.messages.forEach((m) => console.error(`wgsl ${m.lineNum}:${m.linePos} ${m.message}\n${code}`)));
      codes.push(code);
      return (
        kernels.push(device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } })) - 1
      );
    },
    bind: (k: number, ids: number[]) => {
      const pipe = kernels[k]!,
        entries = ids.map((b, i) => ({ binding: i, resource: { buffer: bufs[b]! } }));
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
      const s = str(sp, sn),
        ends: number[] = [];
      let at = 0,
        b = 0;
      const cut = (to: number) => {
        if (to <= at) return;
        ends.push((b += enc.encode(s.slice(at, to)).length));
        at = to;
      };
      for (const m of s.matchAll(re)) {
        cut(m.index);
        cut(m.index + m[0].length);
      }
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
    gpu_buf: (size: number) => {
      // a tensor past the GPU's largest buffer (4 GB on an M1, less on many phones) can't load; init() fails with this
      const max = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
      if (size > max)
        throw new Error(
          `A ${gbs(size)} tensor: this GPU's buffers hold at most ${gbs(max)}${quant ? "" : ". Try 8 or 4 bits"}`,
        );
      return mk.buf(Math.ceil(size / 16) * 16 || 16);
    },
    gpu_write: (b: number, off: number, p: number, n: number) => {
      writes?.push([b, off, u8(p, n).slice()]);
      device.queue.writeBuffer(bufs[b]!, off, u8(p, n));
    },
    gpu_upload: (b: number, f: number, off: number, n: number, dst = 0) => files[f]!.uploads!.push({ b, off, n, dst }), // runs after init(): see below
    gpu_convert: (k: number, b: number, f: number, off: number, n: number, dst: number, gb: number, qoff: number) =>
      files[f]!.uploads!.push({ b, off, n, dst, k, gb, qoff }),
    gpu_kernel: (p: number, n: number) => mk.kernel(str(p, n)),
    gpu_bind: (k: number, p: number, n: number) => mk.bind(k, [...u32(p, n)]),
    gpu_run: (p: number, n: number) => {
      // A program (decode: a token; prefill: a chunk of prompt tokens) runs the same dispatches every time (tokens and
      // positions are in a buffer), so its next run's commands are encoded right after this submit, while the GPU is busy.
      const prog = u32(p, n * 4),
        key = `${p}:${n}`,
        a = ahead.get(key),
        same = a?.prog.every((v, i) => v === prog[i]);
      device.queue.submit([same ? a!.cb : encode(prog)]);
      lastRun = same ? a!.prog : prog.slice();
      ahead.set(key, { prog: lastRun, cb: encode(lastRun) });
    },
    gpu_read: (b: number, p: number, n: number) => {
      const i = staged.findIndex((s) => s.size >= n),
        st =
          i < 0
            ? device.createBuffer({ size: n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
            : staged.splice(i, 1)[0]!,
        e = device.createCommandEncoder();
      e.copyBufferToBuffer(bufs[b]!, 0, st, 0, n);
      device.queue.submit([e.finish()]);
      reads.push(
        st.mapAsync(GPUMapMode.READ, 0, n).then(() => {
          u8(p, n).set(new Uint8Array(st.getMappedRange(0, n)));
          st.unmap();
          staged.push(st);
        }),
      );
    },
  };

  function encode(prog: Uint32Array) {
    const e = device.createCommandEncoder(),
      pass = e.beginComputePass();
    let last: GPUComputePipeline | undefined;
    for (let i = 0; i < prog.length; i += 4) {
      const [pipe, bg] = binds[prog[i]!]!;
      if (pipe !== last) pass.setPipeline((last = pipe));
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(prog[i + 1]!, prog[i + 2], prog[i + 3]);
    }
    pass.end();
    return e.finish();
  }

  const { instance } = await WebAssembly.instantiate(await (await fetch(wasm)).arrayBuffer(), { host });
  const ex = instance.exports as unknown as Exports;
  mem = ex.memory;
  // A GPU that runs out of memory says so here (a discrete one; a Mac's swaps instead), not as wrong tokens later
  device.pushErrorScope("out-of-memory");
  try {
    // ponytail: WebGPU tells nothing of GPU memory, so the KV cache gets a quarter of the largest buffer allowed (1 GB
    // on an M1); a real figure if browsers ever give one
    const sg = device.features.has("subgroups") ? (adapter.info.subgroupMinSize ?? 0) : 0;
    ctx = ex.init(ctx, quant, sg, device.limits.maxBufferSize / 4, vocab);
  } catch (e) {
    device.destroy();
    throw new Error(panic ?? (e as Error).message, { cause: e }); // e.g. "model_type gemma2 not supported yet"
  }
  // The weights' recipe: how init() asked for their bytes. Each upload and conversion (with the conversion kernel's
  // WGSL, its constants included), the sizes of the buffers they fill (not all of init()'s: the KV cache's follow ctx),
  // any other write into those, and the host's part (HOST). Kept weights load only for the same recipe, so a runtime
  // that lays them out the same keeps them; another loads the shards (from the commit the table came from) and replaces
  // them.
  const ws = [...new Set(files.flatMap((f) => f.uploads ?? []).map((u) => u.b))].toSorted((a, b) => a - b);
  const ups = files
    .filter((f) => f.uploads?.length)
    .toSorted((a, b) => (a.name < b.name ? -1 : 1))
    .map((f) => [
      f.name,
      f.uploads!.map((u) => [u.b, u.off, u.n, u.dst, u.k == null ? null : codes[u.k], u.gb, u.qoff]),
    ]);
  const recipe =
    entry &&
    hex(
      await crypto.subtle.digest(
        "SHA-256",
        await new Blob([
          JSON.stringify([HOST, ws.map((b) => [b, bufs[b]!.size]), ups]),
          ...writes!.filter(([b]) => ws.includes(b)).flatMap(([b, off, d]) => [`${b} ${off}`, d]),
        ]).arrayBuffer(),
      ),
    );
  writes = undefined;
  const hit = !!store && store.recipe === recipe;
  if (hit) files.push(store.weights);
  else if (store) {
    base = base.replace(/main$/, pin!);
    for (const f of files) if (f.name.endsWith(".safetensors")) Object.assign(f, await open(`${base}/${f.name}`, tick));
  }
  total = files.reduce((a, f) => a + (f.size ?? 0), 0);
  // init() queued every tensor upload; now stream each shard once, front to back, straight into GPU buffers (kept
  // weights: the one file that streams, its uploads the buffers back to back)
  await Promise.all(
    files
      .filter((f) => f.s)
      .map(async ({ s, uploads }) => {
        let piece: GPUBuffer | undefined, prm: GPUBuffer | undefined; // conversions: the file bytes, and [g, n, qoff]
        const groups = new Map<string, GPUBindGroup>();
        uploads!.sort((a, b) => a.off - b.off);
        for (const u of uploads!) {
          await s!.take(u.off - s!.pos, false); // skip tensors the model doesn't use
          for (let at = 0; at < u.n;) {
            const n = Math.min(u.n - at, CHUNK),
              chunk = (await s!.take(n))!;
            if (u.k == null) device.queue.writeBuffer(bufs[u.b]!, u.dst + at, n % 4 ? pad4(chunk) : chunk);
            else {
              piece ??= device.createBuffer({ size: CHUNK, usage: STORAGE });
              prm ??= device.createBuffer({ size: 16, usage: STORAGE });
              device.queue.writeBuffer(piece, 0, chunk);
              device.queue.writeBuffer(prm, 0, new Uint32Array([u.dst + at / u.gb!, n / u.gb!, u.qoff!]));
              const pipe = kernels[u.k]!,
                key = `${u.k}:${u.b}`;
              if (!groups.has(key))
                groups.set(
                  key,
                  device.createBindGroup({
                    layout: pipe.getBindGroupLayout(0),
                    entries: [prm, piece, bufs[u.b]!].map((buffer, binding) => ({ binding, resource: { buffer } })),
                  }),
                );
              const e = device.createCommandEncoder(),
                pass = e.beginComputePass();
              pass.setPipeline(pipe);
              pass.setBindGroup(0, groups.get(key)!);
              pass.dispatchWorkgroups(Math.ceil(n / u.gb! / 128)); // a thread per pair of groups
              pass.end();
              device.queue.submit([e.finish()]);
            }
            at += n;
          }
        }
        s!.cancel();
        await device.queue.onSubmittedWorkDone();
        piece?.destroy();
        prm?.destroy();
      }),
  );
  const textOf = (n: string) => named(n) && dec.decode(named(n)!.bytes);
  const meta: Meta = { chat_template: textOf("chat_template.jinja") || undefined };
  for (const n of ["config.json", "generation_config.json", "tokenizer_config.json"])
    meta[n] = named(n) && JSON.parse(textOf(n) as string);
  await device.queue.onSubmittedWorkDone();
  if (await device.popErrorScope()) {
    device.destroy();
    throw new Error(`Not enough GPU memory for ${model}${quant ? ` at ${quant}-bit` : ""}`);
  }

  const out = () => u8(ex.out_ptr(), ex.out_len()).slice();
  const put = (text: string) => {
    const b = enc.encode(text);
    u8(ex.inbuf(b.length), b.length).set(b);
  };

  // Stream decoded text continuing `context` (the full conversation, special tokens allowed; or its token ids).
  // KV for the part of `context` already processed is reused. Pass `ids: []` to collect token ids.
  // context null: keep generating from where the runtime is (e.g. right after boot({ snap })).
  async function* generate(
    context: string | number[] | null,
    { temp = 0, topK = 40, max = 256, ids }: GenerateOptions = {},
  ) {
    if (context != null) {
      if (typeof context === "string") put(context);
      else u8(ex.inbuf(context.length * 4), context.length * 4).set(new Uint8Array(Uint32Array.from(context).buffer));
      const todo = typeof context === "string" ? ex.prompt() : ex.prompt_ids();
      if (todo < 0) throw new Error("context empty or longer than ctx");
      console.debug(`ullm: prefill ${todo} new tokens`);
    }
    const d = new TextDecoder();
    try {
      for (let i = 0; i < max; i++) {
        while (!ex.forward(+(temp > 0))); // greedy reads back only the GPU's argmax
        // greedy: the GPU starts the next step on its own argmax right away, while this one's is read back
        if (temp <= 0 && i + 1 < max) ex.run_ahead();
        await reads.shift();
        const id = ex.sample(temp, topK);
        if (id < 0) break;
        ids?.push(id);
        yield d.decode(out(), { stream: true });
      }
    } finally {
      // a step run ahead past the end (an eos, or the caller stopped): its readback lands before this returns. After
      // a stop it is the next token's argmax; after an eos the runtime has already dropped the step.
      await Promise.all(reads.splice(0));
    }
    const tail = d.decode();
    if (tail) yield tail;
  }
  // Whisper: hear 16 kHz mono audio (up to 30 s); then generate() continues "<|startoftranscript|><|en|>..." with its
  // transcript. Clears the context.
  const listen = (pcm: Float32Array) => {
    u8(ex.inbuf(pcm.byteLength), pcm.byteLength).set(new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength));
    if (ex.listen() < 0)
      throw new Error(`${model} hears no audio, or not ${pcm.length / 16000} s of it (30 s at most)`);
  };
  const tokenize = (text: string) => {
    put(text);
    const n = ex.tokenize();
    return [...new Uint32Array(out().buffer, 0, n)];
  };

  // the runtime's u32s from one of its exports (save, state)
  const words = (n: number) => [...new Uint32Array(u8(ex.out_ptr(), n * 4).slice().buffer)];
  const kv = () => {
    const w = words(ex.state() * 2);
    return w.filter((_, i) => i % 2 === 0).map((b, i) => [b, w[2 * i + 1]!] as const); // (buffer, bytes in use)
  };

  // One file: u64 header length, JSON header, then the parts it sizes (the KV rows in use, a buffer each) back to back.
  // Call between generate() steps. `app`: any JSON the frontend wants back on resume (e.g. its messages).
  async function snapshot(app: unknown = null) {
    await Promise.all(reads);
    const parts: Blob[] = [];
    for (const [b, n] of kv()) {
      const rows: Uint8Array<ArrayBuffer>[] = [];
      await readBuf(bufs[b]!, n, (p) => rows.push(p));
      parts.push(new Blob(rows));
    }
    const head: SnapHead = {
      ullm: 2,
      model,
      rev,
      ctx,
      quant,
      vocab,
      kv: "f16",
      app,
      context: words(ex.save()),
      parts: parts.map((p) => p.size),
    };
    const h = enc.encode(JSON.stringify(head)),
      n = new DataView(new ArrayBuffer(8));
    n.setBigUint64(0, BigInt(h.length), true);
    return new Blob([n, h, ...parts]);
  }
  // a GPU buffer's first `size` bytes, a 64 MB piece at a time, each to() before the next is read
  async function readBuf(b: GPUBuffer, size: number, to: (piece: Uint8Array<ArrayBuffer>) => unknown) {
    if (!size) return;
    const st = device.createBuffer({
      size: Math.min(size, CHUNK),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    for (let i = 0; i < size; i += st.size) {
      const n = Math.min(st.size, size - i),
        e = device.createCommandEncoder();
      e.copyBufferToBuffer(b, i, st, 0, n);
      device.queue.submit([e.finish()]);
      await st.mapAsync(GPUMapMode.READ, 0, n);
      const piece = new Uint8Array(st.getMappedRange(0, n)).slice();
      st.unmap();
      await to(piece);
    }
    st.destroy();
  }

  // A first load at 8 or 4 bits (for this recipe): the weights, as the GPU now holds them, go to OPFS for the next load
  // (data, then head.json: a store without its head is never read). Then the store of another recipe it replaces goes,
  // and so do the files they came from, from the cache, all but config.json (which commit main is). The model runs
  // meanwhile. A store that fails (quota, the device destroyed) is removed; the files, and any older store, stay.
  // ponytail: two open tabs whose runtimes' recipes differ replace each other's store on every load
  async function keep() {
    const k = `${entry} ${recipe}`;
    const head: Head = {
      rev: rev!,
      size: total,
      config: meta["config.json"],
      files: files.map((f) => [f.name, f.bytes.length]),
      bufs: ws.map((b) => [b, bufs[b]!.size]),
    };
    let w: FileSystemWritableFileStream | undefined; // the file being written
    try {
      const d = await (await opfs()).getDirectoryHandle(k, { create: true }),
        create = async (f: string) => (w = await (await d.getFileHandle(f, { create: true })).createWritable());
      const data = await create("data");
      for (const f of files) await data.write(f.bytes);
      for (const b of ws) await readBuf(bufs[b]!, bufs[b]!.size, (p) => data.write(p));
      await data.close();
      const h = await create("head.json");
      await h.write(JSON.stringify(head));
      await h.close();
    } catch (e) {
      await w?.abort().catch(() => {});
      await opfs()
        .then((d) => d.removeEntry(k, { recursive: true }))
        .catch(() => {});
      return console.warn(`ullm: weights not kept: ${(e as Error).message}`);
    }
    console.log(`ullm: kept ${model} at ${quant} bits (${gbs(head.bufs.reduce((a, [, n]) => a + n, 0))})`);
    for (const e of await stored()) if (e.name.startsWith(`${entry} `) && e.name !== k) await e.drop();
  }

  // Dev tool: GPU time of one token, and what each kernel costs in it (the token re-timed without that kernel's
  // dispatches; alone: just them). Replays the last token's dispatches, which scribbles over activations and that
  // token's KV row: the context is reset afterwards.
  async function profile(reps = 20) {
    if (!lastRun) throw new Error("generate a token first");
    const prog = Array.from(
      { length: lastRun.length / 4 },
      (_, i) => [...lastRun!.subarray(i * 4, i * 4 + 4)] as [number, number, number, number],
    );
    const label = ([bg]: (typeof prog)[number]) => {
      const code = codes[binds[bg]![2]]!,
        c = (n: string) => code.match(new RegExp(`const ${n} = (\\w+)`))?.[1]?.replace(/u$/, "");
      const name = code.match(/^\/\/ (\w+):/m)?.[1] ?? "?";
      return name.startsWith("mat")
        ? `${name} ${c("ROWS")}x${c("COLS")}${c("GLU") === "true" ? " gate/up" : ""}`
        : name;
    };
    const time = async (ds: typeof prog) => {
      const t = performance.now(),
        e = device.createCommandEncoder(),
        pass = e.beginComputePass();
      for (let i = 0; i < reps; i++)
        for (const [bg, x, y, z] of ds) {
          pass.setPipeline(binds[bg]![0]);
          pass.setBindGroup(0, binds[bg]![1]);
          pass.dispatchWorkgroups(x, y, z);
        }
      pass.end();
      device.queue.submit([e.finish()]);
      await device.queue.onSubmittedWorkDone();
      return (performance.now() - t) / reps;
    };
    await time(prog); // clocks up
    const all = await time(prog),
      labels = prog.map(label);
    const costs = [];
    for (const l of new Set(labels)) {
      const without = await time(prog.filter((_, i) => labels[i] !== l)),
        alone = await time(prog.filter((_, i) => labels[i] === l));
      costs.push({
        kernel: l,
        count: labels.filter((x) => x === l).length,
        ms_per_token: r2(all - without),
        alone: r2(alone),
      });
    }
    ex.reset();
    return {
      dispatches: prog.length,
      gpu_ms_per_token: r2(all),
      kernels: costs.toSorted((a, b) => b.ms_per_token - a.ms_per_token),
    };
  }

  // The first GPU run after a load is slow (~0.5 s for a 1B model, once: the weights' first touch?), so pay it here,
  // while "loading", instead of on the first message: a prefill and a decode step, then forget them.
  for await (const _ of generate("Hello, world", { max: 2 }));
  ex.reset();

  // Resume: the snapshot's context, and its KV rows (rows past them hold the warm-up's leftovers, never read; f32
  // rows, from snapshots older than the f16 cache, go in as f16)
  if (S) {
    const c = new Uint8Array(Uint32Array.from(S.context).buffer);
    u8(ex.inbuf(c.length), c.length).set(c);
    if (ex.load() < 0) throw new Error("snapshot: its context is longer than this runtime's");
    for (const [i, [b]] of kv().entries()) {
      const rows = await S.parts[i]!.arrayBuffer();
      device.queue.writeBuffer(bufs[b]!, 0, S.kv ? rows : new Float16Array(new Float32Array(rows)));
    }
    await device.queue.onSubmittedWorkDone();
  }

  // what the page shows of the model: its parameters (from the safetensors headers), and the GPU memory it holds.
  // A 4-bit AWQ/GPTQ qweight packs 8 weights in each I32; its scales, zeros and g_idx are not parameters. Nor is a
  // copy of tied embeddings saved as lm_head.weight.
  const cfg = meta["config.json"] ?? {},
    weights = (k: string, n: number) =>
      cfg.quantization_config && k.endsWith(".qweight")
        ? 8 * n
        : (cfg.quantization_config && /\.(qzeros|scales|g_idx)$/.test(k)) ||
            (cfg.tie_word_embeddings && k === "lm_head.weight")
          ? 0
          : n;
  const params = files.reduce((a, f) => {
    if (!f.name.endsWith(".safetensors")) return a;
    const head = JSON.parse(dec.decode(f.bytes.subarray(8))) as Record<string, { shape?: number[] }>;
    return a + Object.entries(head).reduce((n, [k, t]) => n + weights(k, t.shape?.reduce((x, y) => x * y, 1) ?? 0), 0);
  }, 0);
  const gpuBytes = bufs.reduce((a, b) => a + b.size, 0); // weights, KV cache and scratch
  if (recipe && !hit) void keep();

  return {
    generate,
    listen,
    tokenize,
    reset: () => ex.reset(),
    seed: (s: number) => ex.seed(s),
    snapshot,
    profile,
    app: S?.app as any,
    meta,
    device,
    model,
    quant,
    vocab,
    ctx, // context length, in tokens
    params,
    gpuBytes,
    compat, // WebGPU in compatibility mode
  };
}

// Files from huggingface.co stay in the browser's Cache API: a model downloads once. (A dev server's mirror caches
// on disk itself.) A download that doesn't finish caches nothing; one the quota can't hold is just not cached.
// Quantized weights stay in OPFS too (keep(), in boot): the files stay, so other weights don't download again.
const CACHE = "ullm-hf";
async function cached(url: string) {
  if (!url.startsWith("https://huggingface.co/") || !self.caches) return fetch(url);
  const c = await caches.open(CACHE),
    hit = await c.match(url);
  if (hit) return hit;
  const r = await fetch(url);
  if (!r.ok || !r.body) return r;
  const [a, b] = r.body.tee();
  c.put(url, new Response(b, { headers: r.headers })).catch(() => {});
  return new Response(a, { headers: r.headers });
}

// OPFS: ullm/<model id, %-encoded> <commit> <quant> <recipe>/{data, head.json}. data: each file of the model's table
// (the small files, the shards' headers), then each weight buffer, back to back, as head.json lists them.
const HOST = 1; // the host's part of a recipe: how it streams and converts (the upload loop in boot); bump on a change
const hex = (b: ArrayBuffer) => [...new Uint8Array(b, 0, 8)].map((x) => x.toString(16).padStart(2, "0")).join("");
type Head = {
  rev: string;
  size: number; // the shards' bytes, as downloaded
  config: Record<string, any>;
  files: [string, number][]; // name, bytes
  bufs: [number, number][]; // buffer handle, bytes
};
const opfs = async () => (await navigator.storage.getDirectory()).getDirectoryHandle("ullm", { create: true });
const headOf = (d: FileSystemDirectoryHandle): Promise<Head | undefined> =>
  d.getFileHandle("head.json").then(
    async (h) => JSON.parse(await (await h.getFile()).text()),
    () => undefined,
  );
// the kept weights: complete (head) or not
async function stored() {
  try {
    const dir = await opfs(),
      out = [];
    for await (const [name, d] of dir.entries()) {
      const [id, , quant, recipe] = name.split(" ");
      out.push({
        name,
        id: decodeURIComponent(id!),
        quant: +quant!,
        recipe,
        d: d as FileSystemDirectoryHandle,
        drop: () => dir.removeEntry(name, { recursive: true }).catch(() => {}),
      });
    }
    return out;
  } catch {
    return []; // no OPFS
  }
}
// a model kept at a commit and quant (`at`): its recipe, fetchModel's file table (shards: their headers), and the
// weights as a file of their own ("") whose uploads put each buffer back. None if not kept (completely).
async function kept(at: string, tick: (bytes: number) => void) {
  for (const e of await stored()) {
    const head = e.name.startsWith(`${at} `) && (await headOf(e.d));
    if (!head) continue;
    try {
      const data = await (await e.d.getFileHandle("data")).getFile(),
        n = head.files.reduce((a, [, k]) => a + k, 0),
        table = new Uint8Array(await data.slice(0, n).arrayBuffer());
      let i = 0;
      const files: File[] = head.files.map(([f, k]) => ({
        name: f,
        bytes: table.subarray(i, (i += k)),
        uploads: [],
        rev: head.rev,
      }));
      i = 0;
      const uploads = head.bufs.map(([b, k]) => ({ b, off: (i += k) - k, n: k, dst: 0 }));
      const s = stream(data.slice(n).stream(), tick),
        weights: File = { name: "", bytes: table.subarray(0, 0), s, uploads, size: i };
      return { recipe: e.recipe, files, weights };
    } catch {}
  }
}

/** Models that load without a download: all their files in the browser's cache, at some commit (at: any quant), or
 * their weights kept quantized (at: those quants). */
export async function cachedModels() {
  const out: { id: string; gb: number; config: Record<string, any>; at: number[] }[] = [];
  const c = self.caches && (await caches.open(CACHE));
  for (const { url } of c ? await c.keys() : []) {
    const m = url.match(/^https:\/\/huggingface\.co\/(.+)\/resolve\/[^/]+\/config\.json$/);
    if (!m || out.some((o) => o.id === m[1])) continue;
    const base = url.slice(0, -"/config.json".length),
      index = await c.match(`${base}/model.safetensors.index.json`);
    const shards = index
      ? [...new Set(Object.values((await index.json()).weight_map as Record<string, string>))]
      : ["model.safetensors"];
    const rs = await Promise.all(shards.map((f) => c.match(`${base}/${f}`)));
    if (rs.every(Boolean))
      out.push({
        id: m[1]!,
        gb: rs.reduce((a, r) => a + +(r!.headers.get("content-length") ?? 0), 0) / 1e9,
        config: await (await c.match(url))!.json(),
        at: [0, 4, 8],
      });
  }
  for (const e of await stored()) {
    const head = await headOf(e.d),
      o = out.find((m) => m.id === e.id);
    if (head && o) o.at.push(e.quant);
    else if (head) out.push({ id: e.id, gb: head.size / 1e9, config: head.config, at: [e.quant] });
  }
  return out;
}

// a cache key's model: https://huggingface.co/<id>/resolve/<commit>/<file>
const repoOf = (url: string) => url.match(/^https:\/\/huggingface\.co\/(.+?)\/resolve\//)?.[1];

/** What the browser keeps per model, in bytes: every file of every commit in the cache, finished downloads or not, and
 * its kept weights, finished or not. */
export async function cachedBytes() {
  const bytes: Record<string, number> = {},
    add = (id: string, n: number) => (bytes[id] = (bytes[id] ?? 0) + n);
  for (const e of await stored())
    for await (const f of e.d.values()) if (f.kind === "file") add(e.id, (await f.getFile()).size);
  const c = self.caches && (await caches.has(CACHE)) ? await caches.open(CACHE) : undefined; // (open() would make it)
  for (const k of c ? await c.keys() : []) {
    const id = repoOf(k.url),
      r = id && (await c!.match(k));
    if (r) add(id!, +(r.headers.get("content-length") ?? 0));
  }
  return Object.entries(bytes).map(([id, n]) => ({ id, bytes: n }));
}

/** Drop a model's files from the browser's cache, and its kept weights. No id: every model, and any other cache of
 * ullm's but the app's own (the service worker's ullm-app-*, which lets the app open offline). A model already on a
 * GPU keeps working. */
export async function uncache(id?: string) {
  for (const e of await stored()) if (!id || e.id === id) await e.drop();
  if (!self.caches) return;
  if (!id) {
    for (const k of await caches.keys())
      if (k.startsWith("ullm-") && !k.startsWith("ullm-app-")) await caches.delete(k);
    return;
  }
  const c = await caches.open(CACHE);
  for (const k of await c.keys()) if (repoOf(k.url) === id) await c.delete(k);
}

// model repo -> file table: { name, bytes } (bytes = a whole small file, or just a shard's safetensors header;
// shards also carry s, the stream positioned after the header, and size)
async function fetchModel(base: string, tick: (bytes: number) => void) {
  const get = (f: string) => cached(`${base}/${f}`);
  const files: File[] = [];
  await Promise.all(
    SMALL.map(async (name) => {
      const r = await get(name);
      const rev = r.headers.get("x-repo-commit") ?? undefined;
      if (r.ok) files.push({ name, bytes: new Uint8Array(await r.arrayBuffer()), rev });
    }),
  );
  const named = (n: string) => files.find((f) => f.name === n);
  if (!named("config.json")) throw new Error(`no config.json at ${base} (wrong repo id, or gated?)`);

  const index = named("model.safetensors.index.json");
  const shards: string[] = index
    ? [...new Set(Object.values(JSON.parse(dec.decode(index.bytes)).weight_map as Record<string, string>))]
    : ["model.safetensors"];
  await Promise.all(
    shards.map(async (name) => {
      const { s, size } = await open(`${base}/${name}`, tick);
      const n8 = (await s.take(8))!;
      const head = (await s.take(Number(new DataView(n8.buffer).getBigUint64(0, true))))!;
      const bytes = new Uint8Array(8 + head.length);
      bytes.set(n8);
      bytes.set(head, 8);
      files.push({ name, bytes, s, uploads: [], size });
    }),
  );
  return files;
}
// a shard as a stream from its start, and its size
async function open(url: string, tick: (bytes: number) => void) {
  const r = await cached(url);
  if (!r.ok || !r.body) throw new Error(`${url.split("/").pop()}: ${r.status}`);
  return { s: stream(r.body, tick), size: +(r.headers.get("content-length") ?? 0) };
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
  if (S?.ullm !== 2) throw new Error(S ? "a snapshot from an older ullm" : "not an ullm snapshot");
  return S;
}

const r2 = (x: number) => Math.round(x * 100) / 100;
const gbs = (n: number) => `${r2(n / 1e9)} GB`;

function pad4(a: Uint8Array<ArrayBuffer>) {
  const p = new Uint8Array(Math.ceil(a.length / 4) * 4);
  p.set(a);
  return p;
}

// sequential reader over a fetch body: take(n) returns exactly n bytes (or skips them when keep = false); tick: bytes read
type Stream = ReturnType<typeof stream>;
function stream(body: ReadableStream<Uint8Array>, tick: (bytes: number) => void) {
  const r = body.getReader();
  let cur: Uint8Array = new Uint8Array(0),
    at = 0;
  const s = {
    pos: 0,
    async take(n: number, keep = true) {
      const out = keep ? new Uint8Array(n) : null;
      for (let got = 0; got < n;) {
        if (at === cur.length) {
          const { done, value } = await r.read();
          if (done) throw new Error("weights: unexpected end of file");
          tick(value.length);
          cur = value;
          at = 0;
        }
        const k = Math.min(n - got, cur.length - at);
        out?.set(cur.subarray(at, at + k), got);
        at += k;
        got += k;
      }
      s.pos += n;
      return out;
    },
    cancel: () => r.cancel(),
  };
  return s;
}
