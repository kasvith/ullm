import { ChevronsUpDown } from "lucide-react";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Command, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

// Hugging Face search. Lists first the repos this runtime can load: a model_type runtime/src/lib.rs init() accepts,
// a causal LM, not gated (the /hf mirror has no token), plain float safetensors. Searches also list the rest, with why.
const TYPES = ["llama", "mistral", "qwen2", "qwen3"];
const BYTES: Record<string, number> = { BF16: 2, F16: 2, F32: 4 };
const MAX_GB = 8; // ponytail: what a browser tab can hold today; raise when quantized loading lands

type Row = { id: string; gb: number; why: string };
type HfModel = { id: string; gated?: unknown; config?: { model_type?: string; architectures?: string[] }; safetensors?: { parameters?: Record<string, number> } };
const found = new Map<string, Promise<Row[] | string>>(); // query -> rows, or an error message

async function catalog(q: string): Promise<Row[] | string> {
  const api = `https://huggingface.co/api/models?search=${encodeURIComponent(q)}&pipeline_tag=text-generation&filter=safetensors&num_parameters=min:0,max:4B&sort=downloads&limit=100` +
    ["config", "safetensors", "gated"].map((f) => `&expand[]=${f}`).join("");
  try {
    const r = await fetch(api);
    if (!r.ok) throw r.status;
    const rows = ((await r.json()) as HfModel[]).map((m) => {
      const c = m.config ?? {}, p = Object.entries(m.safetensors?.parameters ?? {});
      const gb = p.reduce((a, [t, k]) => a + k * (BYTES[t] ?? 1), 0) / 1e9, packed = p.find(([t]) => !BYTES[t])?.[0];
      const why = m.gated ? "needs a Hugging Face login"
        : !c.model_type ? "no config.json"
        : !TYPES.includes(c.model_type) ? `${c.model_type} not supported yet`
        : !c.architectures?.some((a) => a.endsWith("ForCausalLM")) ? "not a text generator"
        : packed ? `quantized (${packed})`
        : gb > MAX_GB ? "too big for a browser tab" : "";
      return { id: m.id, gb, why };
    }).filter((r) => r.gb >= 0.05); // < 50 MB: random-weight test fixtures
    return rows.filter((r) => !r.why).concat(q ? rows.filter((r) => r.why) : []);
  } catch {
    return "Couldn't reach Hugging Face. Type a full repo id, like org/name.";
  }
}

const pick = (id: string) => (location.search = `?model=${encodeURIComponent(id)}`); // a fresh page gets a fresh GPU device

function RepoId({ id }: { id: string }) {
  const at = id.indexOf("/") + 1;
  return (
    <span className="min-w-0 truncate">
      <span className="text-muted-foreground">{id.slice(0, at)}</span>
      {id.slice(at)}
    </span>
  );
}

export function ModelPicker({ model }: { model: string }) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const [list, setList] = useState<{ rows: Row[]; note: string }>({ rows: [], note: "" });

  useEffect(() => {
    if (!open) return;
    const query = q.trim();
    let stale = false;
    const t = setTimeout(async () => {
      if (!found.has(query)) found.set(query, catalog(query)), setList({ rows: [], note: "Searching Hugging Face…" });
      const r = await found.get(query)!;
      if (stale) return;
      if (typeof r === "string") found.delete(query), setList({ rows: [], note: r });
      else setList({ rows: r, note: r.length ? "" : `No text model under 4B parameters with safetensors weights matches "${query}".` });
    }, query ? 200 : 0);
    return () => ((stale = true), clearTimeout(t));
  }, [q, open]);

  const runs = list.rows.filter((r) => !r.why), wont = list.rows.filter((r) => r.why);
  const typed = q.trim(), asTyped = /^[\w.-]+\/[\w.-]+$/.test(typed) && !list.rows.some((r) => r.id === typed); // a repo id search can't find

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm" role="combobox" aria-expanded={open} aria-label="Model" className="min-w-0 flex-1 justify-between px-2 font-normal">
          <RepoId id={model} />
          <ChevronsUpDown className="opacity-50" />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-[min(560px,calc(100vw-24px))] p-0 font-mono">
        <Command shouldFilter={false}>
          <CommandInput placeholder="Search Hugging Face models" value={q} onValueChange={setQ} />
          <CommandList className="max-h-[min(420px,60vh)]">
            {list.note && <p className="px-3 py-6 text-center text-xs text-muted-foreground">{list.note}</p>}
            {asTyped && (
              <CommandGroup>
                <CommandItem value={`load:${typed}`} onSelect={() => pick(typed)}>Load {typed}</CommandItem>
              </CommandGroup>
            )}
            {runs.length > 0 && (
              <CommandGroup>
                {runs.map((r) => (
                  <CommandItem key={r.id} value={r.id} onSelect={() => pick(r.id)}>
                    <RepoId id={r.id} />
                    <span className="ml-auto shrink-0 pl-4 whitespace-nowrap text-muted-foreground">{r.gb.toFixed(1)} GB</span>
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
