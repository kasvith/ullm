// A ullm runtime in a worker, driven by messages:
//   ["boot", opts]               -> ["ready", meta]       opts as host.ts boot(), e.g. { snap: blob } to resume
//   ["generate", context, opts]  -> ["text", s]... ["done", ids]
//   ["snapshot", app]            -> ["snapshot", blob]
// Any failure -> ["error", message]
import { boot, type BootOptions, type GenerateOptions, type Runtime } from "./host.ts";

export type Request = ["boot", BootOptions] | ["generate", string | null, GenerateOptions?] | ["snapshot", unknown];

let llm: Runtime;
onmessage = async ({ data: [op, a, b] }: MessageEvent<Request>) => {
  try {
    if (op === "boot") {
      llm = await boot(a as BootOptions);
      postMessage(["ready", llm.meta]);
    }
    if (op === "generate") {
      const ids: number[] = [];
      for await (const s of llm.generate(a as string | null, { ...(b as GenerateOptions), ids }))
        postMessage(["text", s]);
      postMessage(["done", ids]);
    }
    if (op === "snapshot") postMessage(["snapshot", await llm.snapshot(a)]);
  } catch (e) {
    postMessage(["error", String((e as Error).message ?? e)]);
  }
};
