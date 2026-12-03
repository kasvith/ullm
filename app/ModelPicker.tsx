import { ChevronsUpDown } from "lucide-react";
import { useEffect, useState } from "react";
import { cachedModels } from "../host/host.ts";
import { Button } from "@/components/ui/button";
import { Command, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

// Hugging Face search. Lists first the repos this runtime can load: a model_type runtime/src/lib.rs init() accepts,
// a causal LM, not gated (the /hf mirror has no token), plain float safetensors. Searches also list the rest, with why.
const TYPES = ["llama", "mistral", "qwen2", "qwen3"];
const BYTES: Record<string, number> = { BF16: 2, F16: 2, F32: 4 };
const MAX_GB = 8; // on the GPU: ponytail, what a browser tab can hold today
const ON_GPU: Record<number, number> = { 0: 1, 8: 0.56, 4: 0.3 }; // GPU bytes per file byte, for 16-bit files

type Row = { id: string; gb: number; why: string };
type Config = { model_type?: string; architectures?: string[] };
type HfModel = { id: string; gated?: unknown; config?: Config; safetensors?: { parameters?: Record<string, number> } };
const found = new Map<string, Promise<Row[] | string>>(); // query -> rows, or an error message

// why a repo can't load here, or ""
const reason = (c: Config, gb: number, quant: number, gated?: unknown, packed?: string) =>
  gated
    ? "needs a Hugging Face login"
    : !c.model_type
      ? "no config.json"
      : !TYPES.includes(c.model_type)
        ? `${c.model_type} not supported yet`
        : !c.architectures?.some((a) => a.endsWith("ForCausalLM"))
          ? "not a text generator"
          : packed
            ? `quantized (${packed})`
            : gb * ON_GPU[quant]! > MAX_GB
              ? "too big for a browser tab"
              : "";

// Models that load without a download: in the dev server's HF mirror, or (a build) in this browser's cache
let local: Promise<Row[]> | undefined; // once per page (a quant change reloads it)
const downloaded = (quant: number): Promise<Row[]> =>
  (local ??= (import.meta.env.DEV ? fetch("/hf/downloaded.json").then((r) => r.json()) : cachedModels())
    .then((ms: { id: string; gb: number; config: Config }[]) =>
      ms
        .map((m) => ({ id: m.id, gb: m.gb, why: reason(m.config, m.gb, quant) }))
        .toSorted((a, b) => +!!a.why - +!!b.why || a.id.localeCompare(b.id)),
    )
    .catch(() => []));

async function catalog(q: string, quant: number): Promise<Row[] | string> {
  const api =
    `https://huggingface.co/api/models?search=${encodeURIComponent(q)}&pipeline_tag=text-generation&filter=safetensors&num_parameters=min:0,max:8B&sort=downloads&limit=100` +
    ["config", "safetensors", "gated"].map((f) => `&expand[]=${f}`).join("");
  try {
    const res = await fetch(api);
    if (!res.ok) throw res.status;
    const rows = ((await res.json()) as HfModel[])
      .map((m) => {
        const p = Object.entries(m.safetensors?.parameters ?? {});
        const gb = p.reduce((a, [t, k]) => a + k * (BYTES[t] ?? 1), 0) / 1e9;
        return { id: m.id, gb, why: reason(m.config ?? {}, gb, quant, m.gated, p.find(([t]) => !BYTES[t])?.[0]) };
      })
      .filter((r) => r.gb >= 0.05); // < 50 MB: random-weight test fixtures
    return rows.filter((m) => !m.why).concat(q ? rows.filter((m) => m.why) : []);
  } catch {
    return "Couldn't reach Hugging Face. Type a full repo id, like org/name.";
  }
}

// a fresh page gets a fresh GPU device
const pick = (id: string) =>
  (location.search = `?model=${encodeURIComponent(id)}&quant=${new URLSearchParams(location.search).get("quant") ?? 8}`);

function RepoId({ id }: { id: string }) {
  const at = id.indexOf("/") + 1;
  return (
    <span className="min-w-0 truncate">
      <span className="text-muted-foreground">{id.slice(0, at)}</span>
      {id.slice(at)}
    </span>
  );
}

export function ModelPicker({ model, quant }: { model: string; quant: number }) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const [list, setList] = useState<{ local: Row[]; rows: Row[]; note: string }>({ local: [], rows: [], note: "" }); // local: downloaded

  useEffect(() => {
    if (!open) return;
    const query = q.trim();
    let stale = false;
    const t = setTimeout(
      async () => {
        const mine = (await downloaded(quant)).filter((m) => m.id.toLowerCase().includes(query.toLowerCase()));
        if (stale) return;
        if (!found.has(query)) {
          found.set(query, catalog(query, quant));
          setList({ local: mine, rows: [], note: "Searching Hugging Face…" });
        }
        const r = await found.get(query)!;
        if (stale) return;
        const ids = new Set(mine.map((m) => m.id));
        if (typeof r === "string") {
          found.delete(query);
          setList({ local: mine, rows: [], note: r });
        } else
          setList({
            local: mine,
            rows: r.filter((m) => !ids.has(m.id)),
            note:
              r.length || mine.length
                ? ""
                : `No text model under 8B parameters with safetensors weights matches "${query}".`,
          });
      },
      query ? 200 : 0,
    );
    return () => ((stale = true), clearTimeout(t));
  }, [q, open, quant]);

  const runs = list.rows.filter((r) => !r.why),
    wont = list.rows.filter((r) => r.why);
  const typed = q.trim(),
    asTyped = /^[\w.-]+\/[\w.-]+$/.test(typed) && ![...list.local, ...list.rows].some((r) => r.id === typed); // a repo id search can't find

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button
          variant="ghost"
          size="sm"
          // oxlint-disable-next-line jsx-a11y/prefer-tag-over-role -- a button that opens a searchable list (ARIA combobox)
          role="combobox"
          aria-expanded={open}
          aria-controls="model-list"
          aria-label="Model"
          className="min-w-0 flex-1 justify-between px-2 font-normal"
        >
          <RepoId id={model} />
          <ChevronsUpDown className="opacity-50" />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-[min(560px,calc(100vw-24px))] p-0 font-mono">
        <Command shouldFilter={false}>
          <CommandInput placeholder="Search Hugging Face models" value={q} onValueChange={setQ} />
          <CommandList id="model-list" className="max-h-[min(420px,60vh)]">
            {list.note && <p className="px-3 py-6 text-center text-xs text-muted-foreground">{list.note}</p>}
            {asTyped && (
              <CommandGroup>
                <CommandItem value={`load:${typed}`} onSelect={() => pick(typed)}>
                  Load {typed}
                </CommandItem>
              </CommandGroup>
            )}
            {list.local.length > 0 && (
              <CommandGroup heading="Downloaded">
                {list.local.map((r) => (
                  <CommandItem key={r.id} value={r.id} disabled={!!r.why} onSelect={() => pick(r.id)}>
                    <RepoId id={r.id} />
                    <span className="ml-auto shrink-0 pl-4 whitespace-nowrap text-muted-foreground">
                      {r.why || `${r.gb.toFixed(1)} GB`}
                    </span>
                  </CommandItem>
                ))}
              </CommandGroup>
            )}
            {runs.length > 0 && (
              <CommandGroup heading={list.local.length ? "Hugging Face" : undefined}>
                {runs.map((r) => (
                  <CommandItem key={r.id} value={r.id} onSelect={() => pick(r.id)}>
                    <RepoId id={r.id} />
                    <span className="ml-auto shrink-0 pl-4 whitespace-nowrap text-muted-foreground">
                      {r.gb.toFixed(1)} GB
                    </span>
                  </CommandItem>
                ))}
              </CommandGroup>
            )}
            {wont.length > 0 && (
              <CommandGroup heading="Can't load these yet">
                {wont.map((r) => (
                  <CommandItem key={r.id} value={r.id} disabled>
                    <RepoId id={r.id} />
                    <span className="ml-auto shrink-0 pl-4 whitespace-nowrap">{r.why}</span>
                  </CommandItem>
                ))}
              </CommandGroup>
            )}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}
