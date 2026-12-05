import { ArrowRight, AudioLines, Check, ChevronsUpDown, HardDrive, Type } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { cachedModels } from "../host/host.ts";
import { Button } from "@/components/ui/button";
import { Command, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command";
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Kbd } from "@/components/ui/kbd";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { hear, setSpeechModel } from "./Mic.tsx";
import { Storage } from "./Storage.tsx";
import { cn } from "cn";

// Hugging Face search. Lists first the repos this runtime can load: a model_type runtime/src/lib.rs init() accepts,
// a causal LM, not gated (the /hf mirror has no token), float safetensors or 4-bit AWQ / GPTQ ones. Searches also
// list the rest, with why. In Speech to text mode (speech) it lists speech recognizers the same way: picking one sets
// the Whisper the mode and the mic use, each row with a badge of what goes in and what comes out.
const TYPES = ["llama", "mistral", "qwen2", "qwen3", "phi3", "phi"];
const BYTES: Record<string, number> = { BF16: 2, F16: 2, F32: 4 };
const ON_GPU: Record<number, number> = { 0: 1, 8: 0.56, 4: 0.4 }; // GPU bytes per file byte, for 16-bit files
// Published in 4 bits (AWQ, GPTQ; init() refuses their rarer variants): these load at 4-bit, as they are (their 16-bit
// embeddings in 8 bits, as at 4-bit), so that is the size shown: 17/32 of a byte per 4-bit weight (with its group's
// scale and zero point), and per byte of a downloaded repo's file about 0.75.
const pre = (c: Config) =>
  ["awq", "gptq"].includes(c.quantization_config?.quant_method ?? "") && c.quantization_config?.bits === 4;

// at: the quants it's kept at (none: all); gb: pre, at 4-bit; else at 16; info: what Hugging Face says of it;
// speech: speech to text (a Whisper), else text to text
type Row = { id: string; gb: number; why: string; at?: number[]; pre?: boolean; info?: string[]; speech?: boolean };
type Config = {
  model_type?: string;
  architectures?: string[];
  quantization_config?: { quant_method?: string; bits?: number };
};
type HfModel = {
  id: string;
  gated?: unknown;
  config?: Config;
  safetensors?: { parameters?: Record<string, number> };
  createdAt?: string;
  downloads?: number;
  likes?: number;
  cardData?: { license?: string };
};
const compact = new Intl.NumberFormat("en", { notation: "compact" });
// a repo's line under its name: parameters, when it was published, downloads (last 30 days), likes, license
const about = (m: HfModel, params: number) =>
  [
    params && `${compact.format(params)} parameters`,
    m.createdAt && `Released ${new Date(m.createdAt).toLocaleDateString("en", { month: "short", year: "numeric" })}`,
    m.downloads != null && `${compact.format(m.downloads)} downloads`,
    m.likes != null && `${compact.format(m.likes)} likes`,
    m.cardData?.license,
  ].filter((t): t is string => !!t);
const found = new Map<string, Promise<Row[] | string>>(); // query -> rows, or an error message

// why a repo can't load here, or ""
// (no size limit: WebGPU tells nothing of GPU memory, and other machines have more than this one. One that doesn't fit
// fails to load, says why, or on a Mac swaps.)
const reason = (c: Config, gated?: unknown, packed?: string) =>
  gated
    ? "needs a Hugging Face login"
    : !c.model_type
      ? "no config.json"
      : c.model_type === "whisper"
        ? ""
        : !TYPES.includes(c.model_type)
          ? `${c.model_type} not supported yet`
          : !c.architectures?.some((a) => a.endsWith("ForCausalLM"))
            ? "not a text generator"
            : c.quantization_config && !pre(c)
              ? `quantized (${c.quantization_config.quant_method}${c.quantization_config.bits ? ` ${c.quantization_config.bits}-bit` : ""})`
              : packed && !pre(c)
                ? `quantized (${packed})`
                : "";

// Models that load without a download: in the dev server's HF mirror, or (a build) in this browser (its files, or
// weights kept at some quants)
let local: Promise<Row[]> | undefined; // once per page
export const downloaded = (): Promise<Row[]> =>
  (local ??= (import.meta.env.DEV ? fetch("/hf/downloaded.json").then((r) => r.json()) : cachedModels())
    .then((ms: { id: string; gb: number; config: Config; at?: number[] }[]) =>
      ms
        .map((m) => ({
          id: m.id,
          gb: pre(m.config) ? m.gb * 0.75 : m.gb,
          why: reason(m.config),
          at: m.at,
          pre: pre(m.config),
          speech: m.config.model_type === "whisper",
        }))
        .toSorted((a, b) => +!!a.why - +!!b.why || a.id.localeCompare(b.id)),
    )
    .catch(() => []));

async function catalog(q: string, speech: boolean): Promise<Row[] | string> {
  const api =
    `https://huggingface.co/api/models?search=${encodeURIComponent(q)}&pipeline_tag=${speech ? "automatic-speech-recognition" : "text-generation"}&filter=safetensors&sort=downloads&limit=100` +
    ["config", "safetensors", "gated", "createdAt", "downloads", "likes", "cardData"]
      .map((f) => `&expand[]=${f}`)
      .join("");
  try {
    const res = await fetch(api);
    if (!res.ok) throw res.status;
    const rows = ((await res.json()) as HfModel[])
      .map((m) => {
        const p = Object.entries(m.safetensors?.parameters ?? {}),
          c = m.config ?? {};
        // (the API counts a packed 4-bit weight as an I32 parameter)
        const bytes = (t: string) =>
          pre(c) ? (t === "I32" ? 17 / 32 : (BYTES[t] ?? 1) * ON_GPU[8]!) : (BYTES[t] ?? 1);
        const gb = p.reduce((a, [t, k]) => a + k * bytes(t), 0) / 1e9,
          params = p.reduce((a, [t, k]) => a + k * (pre(c) && t === "I32" ? 8 : 1), 0); // 8 weights per packed I32
        const why = reason(c, m.gated, p.find(([t]) => !BYTES[t])?.[0]);
        return { id: m.id, gb, why, pre: pre(c), info: about(m, params), speech };
      })
      .filter((r) => r.gb >= 0.05); // < 50 MB: random-weight test fixtures
    return rows.filter((m) => !m.why).concat(q ? rows.filter((m) => m.why) : []);
  } catch {
    return "Couldn't reach Hugging Face. Type a full repo id, like org/name.";
  }
}

// load a model: a fresh page gets a fresh GPU device
// another model or weights: the URL says what's loaded, and App boots it in place on popstate (back and forward too)
export const go = (id: string, quant: number) => {
  history.pushState(null, "", `?model=${encodeURIComponent(id)}&quant=${quant}`);
  dispatchEvent(new PopStateEvent("popstate"));
};
const gbText = (gb: number) => `${gb.toFixed(gb < 1 ? 2 : 1)} GB`;

// marks the model that's loaded; keeps the other rows' names aligned with it
function Current({ on }: { on: boolean }) {
  return <span className="w-3.5 shrink-0">{on && <Check className="size-3.5 text-meter" />}</span>;
}

// what goes in and what comes out, as icons: a waveform for speech, T for text
export function Modality({ speech, className }: { speech?: boolean; className?: string }) {
  const said = speech ? "Speech to text" : "Text to text";
  return (
    <span
      title={said}
      className={cn("inline-flex h-5 flex-none items-center gap-1 rounded-md border px-1.5 [&_svg]:size-3", className)}
    >
      {speech ? <AudioLines /> : <Type />}
      <ArrowRight className="size-2.5! text-muted-foreground" />
      <Type />
      <span className="sr-only">{said}</span>
    </span>
  );
}

function RepoId({ id, info, speech }: { id: string; info?: string[]; speech?: boolean }) {
  const at = id.indexOf("/") + 1;
  return (
    <span className="flex min-w-0 flex-col gap-1">
      <span className="truncate">
        <span className="text-muted-foreground">{id.slice(0, at)}</span>
        {id.slice(at)}
      </span>
      {/* the badge only on speech models: on text ones every row would say the same */}
      {(speech || !!info?.length) && (
        <span className="flex items-center gap-3 truncate text-[11px] text-muted-foreground">
          {speech && <Modality speech className="text-foreground/80" />}
          {info?.map((t) => (
            <span key={t}>{t}</span>
          ))}
        </span>
      )}
    </span>
  );
}

// The model, as a button that opens a searchable list (a dialog, near the top: room for the list whatever the window); children go under the list (the weights, on a phone).
// sub: a line under the name on phones, where the picker is the page's header; onClear: after Clear all (Storage);
// trigger: a button of its own in place of the sidebar's (Chat's settings, for the mic's model)
export function ModelPicker({
  model,
  quant,
  speech = false,
  sub,
  shortcut,
  onClear,
  trigger,
}: {
  model: string;
  quant: number;
  speech?: boolean; // Speech to text mode: speech recognizers, the one picked for it
  sub?: ReactNode;
  shortcut?: { shown: string; aria: string }; // opens it
  onClear: () => void;
  trigger?: ReactNode;
}) {
  const [open, setOpen] = useState(!model); // nothing loaded yet: the list is the first thing to do
  const [kept, setKept] = useState(false); // the Storage dialog
  const [q, setQ] = useState("");
  const [list, setList] = useState<{ local: Row[]; rows: Row[]; note: string }>({ local: [], rows: [], note: "" }); // local: downloaded

  useEffect(() => {
    if (!open) return;
    const query = q.trim();
    let stale = false;
    const t = setTimeout(
      async () => {
        const mine = (await downloaded()).filter(
          (m) =>
            !!m.speech === speech &&
            (speech || !m.at || m.at.includes(m.pre ? 4 : quant)) &&
            m.id.toLowerCase().includes(query.toLowerCase()),
        );
        if (stale) return;
        const key = `${speech}:${query}`;
        if (!found.has(key)) {
          found.set(key, catalog(query, speech));
          setList({ local: mine, rows: [], note: "Searching Hugging Face…" });
        }
        const r = await found.get(key)!;
        if (stale) return;
        const ids = new Set(mine.map((m) => m.id));
        if (typeof r === "string") {
          found.delete(key);
          setList({ local: mine, rows: [], note: r });
        } else
          setList({
            local: mine.map((m) => ({ ...m, info: r.find((x) => x.id === m.id)?.info })), // what HF said, if it listed it
            rows: r.filter((m) => !ids.has(m.id)),
            note:
              r.length || mine.length
                ? ""
                : `No ${speech ? "speech to text" : "text"} model with safetensors weights matches "${query}".`,
          });
      },
      query ? 200 : 0,
    );
    return () => ((stale = true), clearTimeout(t));
  }, [q, open, quant, speech]);

  const runs = list.rows.filter((r) => !r.why),
    wont = list.rows.filter((r) => r.why);
  const pick = (id: string, at4?: boolean) => {
    setOpen(false);
    if (!speech) return go(id, at4 ? 4 : quant);
    setSpeechModel(id);
    void hear().catch(() => {}); // the sidebar shows how it goes
  };
  const on = (id: string) => id === model;
  const size = (r: Row) => gbText(r.pre || speech ? r.gb : r.gb * ON_GPU[quant]!); // Whisper loads as it is
  const at = model.indexOf("/") + 1;
  const typed = q.trim(),
    asTyped = /^[\w.-]+\/[\w.-]+$/.test(typed) && ![...list.local, ...list.rows].some((r) => r.id === typed); // a repo id search can't find

  return (
    <>
      <Dialog open={open} onOpenChange={setOpen}>
        {trigger ? (
          <DialogTrigger asChild>{trigger}</DialogTrigger>
        ) : (
          <Tooltip delayDuration={600}>
            <TooltipTrigger asChild>
              <DialogTrigger asChild>
                <Button
                  variant="outline"
                  aria-keyshortcuts={shortcut?.aria}
                  aria-label={model ? `Model: ${model}` : "Choose a model"}
                  className="h-auto w-full justify-between gap-3.5 rounded-xl bg-card py-3 pr-3.5 pl-4 text-left font-normal shadow-[inset_0_1px_0_rgb(255_255_255/0.04)] hover:bg-secondary narrow:min-w-0 narrow:flex-1 narrow:py-1.5 narrow:pl-3 dark:bg-card dark:hover:bg-secondary narrow:dark:bg-card/75 narrow:dark:backdrop-blur-md"
                >
                  <span className="flex min-w-0 flex-1 flex-col gap-1 narrow:gap-0.5">
                    <span className="text-xs text-muted-foreground narrow:hidden">{model.slice(0, at)}</span>
                    <span className="truncate font-serif text-[28px] leading-[1.15] font-semibold tracking-[-0.01em] narrow:text-[19px]">
                      {model.slice(at) || "Choose a model"}
                    </span>
                    {sub && (
                      <span className="hidden truncate text-[11px] leading-4 text-muted-foreground narrow:block">
                        {sub}
                      </span>
                    )}
                  </span>
                  <ChevronsUpDown className="size-4.5 text-soft" />
                </Button>
              </DialogTrigger>
            </TooltipTrigger>
            <TooltipContent side="bottom" className="flex items-center gap-2 font-mono narrow:hidden">
              Choose a model
              <Kbd className="font-mono">{shortcut?.shown}</Kbd>
            </TooltipContent>
          </Tooltip>
        )}
        <DialogContent
          showCloseButton={false}
          aria-describedby={undefined}
          className="top-[10vh] translate-y-0 gap-0 overflow-hidden rounded-[14px] p-0 font-mono text-xs shadow-[0_24px_64px_rgb(0_0_0/0.45)] sm:max-w-[700px]"
        >
          <DialogTitle className="sr-only">Choose a model</DialogTitle>
          <Command shouldFilter={false}>
            <CommandInput
              className="narrow:text-base"
              placeholder="Search Hugging Face models"
              value={q}
              onValueChange={setQ}
            />
            <p className="px-4 pt-2.5 text-[11px] text-muted-foreground">
              {speech
                ? "Weight sizes as published: the GPU memory a model needs. It writes down what you say, here and from the chat's mic."
                : `Weight sizes at ${quant ? `${quant}-bit` : "16-bit"}: the GPU memory a model needs.`}
            </p>
            <CommandList className="max-h-[min(540px,calc(80vh-130px))]">
              {list.note && <p className="px-3 py-6 text-center text-xs text-muted-foreground">{list.note}</p>}
              {asTyped && (
                <CommandGroup>
                  <CommandItem value={`load:${typed}`} onSelect={() => pick(typed)} className="h-11">
                    <Current on={false} />
                    Load {typed}
                  </CommandItem>
                </CommandGroup>
              )}
              {list.local.length > 0 && (
                <CommandGroup heading="Downloaded">
                  {list.local.map((r) => (
                    <CommandItem
                      key={r.id}
                      value={r.id}
                      disabled={!!r.why}
                      onSelect={() => pick(r.id, r.pre)}
                      className="min-h-11 py-2.5"
                    >
                      <Current on={on(r.id)} />
                      <RepoId id={r.id} info={r.info} speech={speech} />
                      <span className="ml-auto shrink-0 pl-4 whitespace-nowrap text-muted-foreground">
                        {r.why || size(r)}
                      </span>
                    </CommandItem>
                  ))}
                </CommandGroup>
              )}
              {runs.length > 0 && (
                <CommandGroup heading="On Hugging Face">
                  {runs.map((r) => (
                    <CommandItem key={r.id} value={r.id} onSelect={() => pick(r.id, r.pre)} className="min-h-11 py-2.5">
                      <Current on={on(r.id)} />
                      <RepoId id={r.id} info={r.info} speech={speech} />
                      <span className="ml-auto shrink-0 pl-4 whitespace-nowrap text-muted-foreground">{size(r)}</span>
                    </CommandItem>
                  ))}
                </CommandGroup>
              )}
              {wont.length > 0 && (
                <CommandGroup heading="Can't load these yet">
                  {wont.map((r) => (
                    <CommandItem key={r.id} value={r.id} disabled className="min-h-11 py-2.5">
                      <Current on={false} />
                      <RepoId id={r.id} info={r.info} speech={speech} />
                      <span className="ml-auto shrink-0 pl-4 whitespace-nowrap">{r.why}</span>
                    </CommandItem>
                  ))}
                </CommandGroup>
              )}
            </CommandList>
          </Command>
          <button
            type="button"
            onClick={() => (setOpen(false), setKept(true))}
            className="flex h-11 w-full items-center gap-2.5 border-t px-4 text-muted-foreground hover:text-foreground"
          >
            <HardDrive className="size-3.5" />
            Models in this browser
          </button>
        </DialogContent>
      </Dialog>
      <Storage open={kept} onOpenChange={setKept} onChange={() => (local = undefined)} onClear={onClear} />
    </>
  );
}
