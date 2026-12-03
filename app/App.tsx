import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { chatTemplate, type Message } from "../host/chat.ts";
import { boot, type Runtime } from "../host/host.ts";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "cn";
import { Globe } from "lucide-react";
import { ModelPicker } from "./ModelPicker.tsx";

const DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct";
const REPO = "https://github.com/kasvith/ullm";
const params = new URLSearchParams(location.search);
// how weights are stored on the GPU: 8-bit matches the original weights' greedy output on every reference model and
// is faster; 4-bit is half that again, a little less exact (and too coarse for the smallest models)
const QUANTS = { 8: "8-bit", 4: "4-bit", 0: "16-bit" } as const;
type Quant = 0 | 4 | 8;
const QUANT = (Number(params.get("quant") ?? 8) in QUANTS ? Number(params.get("quant") ?? 8) : 8) as Quant;
const mb = (n: number) => (n / 1e6).toFixed(0);
const since = (t: number) => ((performance.now() - t) / 1e3).toFixed(1);
const repoName = (id: string) => id.split("/").pop()!;

type Turn = Message & { tokens?: string[]; live?: boolean }; // tokens: replies generated here, shown token by token
type Status = { text: string; bad?: boolean };
const plain = (turns: Turn[]): Message[] => turns.map(({ role, content }) => ({ role, content })); // what templates and snapshots get

declare global {
  interface Window {
    llm?: Runtime;
  } // the running runtime, for the console
}

export function App() {
  const [model, setModel] = useState(() => params.get("model") ?? DEFAULT_MODEL);
  const [quant, setQuant] = useState<Quant>(QUANT);
  const [llm, setLlm] = useState<Runtime | null>(null);
  const [failed, setFailed] = useState<string | null>(null); // why the first load failed
  const [turns, setTurns] = useState<Turn[]>([]);
  const [reply, setReply] = useState<string[] | null>(null); // tokens of the reply being generated
  const [busy, setBusy] = useState(true);
  const [progress, setProgress] = useState<number | null>(0); // weights loaded, 0..1; null when idle
  const [status, setStatus] = useState<Status>({ text: "Enter to send, Shift+Enter for a new line" });
  const [draft, setDraft] = useState("");
  const [temp, setTemp] = useState(0);
  const [max, setMax] = useState(256);
  const log = useRef<HTMLDivElement>(null),
    input = useRef<HTMLTextAreaElement>(null),
    file = useRef<HTMLInputElement>(null);

  // Prompt = the model's own chat template over the whole conversation; the runtime reuses KV for the shared prefix.
  const template = useMemo(() => llm && chatTemplate(llm.meta), [llm]);
  const prompt = (convo: Turn[]) => (template ? template(plain(convo)) : convo.map((m) => m.content).join("")); // base model: plain continuation

  // Load `model` from the HF mirror, or resume a snapshot file (runtime + this chat). A failed resume keeps the current one.
  async function start(snap?: Blob) {
    setBusy(true);
    setProgress(0);
    const t0 = performance.now();
    let next: Runtime;
    try {
      next = await boot({
        model,
        hf: import.meta.env.DEV ? "/hf" : undefined, // dev: the dev server's mirror of huggingface.co
        quant,
        snap,
        onProgress: (_, got, total) => {
          setProgress(got / total);
          setStatus({ text: `${snap ? "Resuming" : "Loading weights"}: ${mb(got)} / ${mb(total)} MB` });
        },
      });
    } catch (e) {
      setProgress(null);
      setStatus({ text: (e as Error).message, bad: true });
      if (!llm) setFailed((e as Error).message);
      return setBusy(!llm);
    }
    llm?.device.destroy();
    window.llm = next;
    setLlm(next);
    setModel(next.model);
    setQuant(next.quant as Quant);
    setTurns(next.app?.messages ?? []);
    setProgress(null);
    setStatus({ text: `${snap ? "Resumed" : "Loaded"} in ${since(t0)}s` });
    setBusy(false);
  }
  // oxlint-disable-next-line react-hooks/exhaustive-deps, react/set-state-in-effect, react/exhaustive-effect-dependencies -- load once, on mount
  useEffect(() => void start(), []);
  useEffect(() => void (busy || input.current?.focus()), [busy]);
  // oxlint-disable-next-line react/exhaustive-effect-dependencies -- follow the log as turns and the reply grow
  useEffect(() => void (log.current && (log.current.scrollTop = log.current.scrollHeight)), [turns, reply]);

  async function send(e: FormEvent) {
    e.preventDefault();
    const msg = draft.trim();
    if (!msg || busy || !llm) return;
    const convo: Turn[] = [...turns, { role: "user", content: msg }];
    setDraft("");
    setBusy(true);
    setTurns(convo);
    setReply([]);
    const tokens: string[] = [];
    let t = 0,
      n = 0; // rate counts decode only, from the first token
    try {
      for await (const s of llm.generate(prompt(convo), { temp, max })) {
        tokens.push(s);
        setReply([...tokens]);
        if (!n++) t = performance.now();
        setStatus({ text: `${n} tokens, ${((n - 1) / ((performance.now() - t) / 1e3 || 1)).toFixed(1)} tok/s` });
      }
      setTurns([...convo, { role: "assistant", content: tokens.join(""), tokens }]);
    } catch (err) {
      setTurns(turns); // drop the failed turn, give the text back
      setDraft(msg);
      setStatus({ text: (err as Error).message, bad: true });
    }
    setReply(null);
    setBusy(false);
  }

  async function save() {
    if (!llm) return;
    setBusy(true);
    setStatus({ text: "Saving…" });
    const blob = await llm.snapshot({ messages: plain(turns) });
    const a = Object.assign(document.createElement("a"), {
      href: URL.createObjectURL(blob),
      download: `${repoName(model)}.ullm`,
    });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60e3); // the download reads it after click() returns
    setStatus({ text: `Saved ${(blob.size / 1e6).toFixed(1)} MB` });
    setBusy(false);
  }

  // The live reply sits where its finished turn will, so the same element just drops `live` and its marks fade.
  const shown: Turn[] = reply ? [...turns, { role: "assistant", content: "", tokens: reply, live: true }] : turns;

  return (
    <main className="mx-auto flex h-dvh max-w-[720px] flex-col px-5 max-sm:px-3">
      <header className="relative flex items-center gap-2.5 border-b py-3">
        <h1 className="mr-1 font-bold max-sm:hidden">ullm</h1>
        <ModelPicker model={model} quant={quant} />
        <Button
          variant="outline"
          size="sm"
          title="Save this conversation and what the model remembers of it to a small file"
          disabled={busy || !llm}
          onClick={save}
        >
          Save
        </Button>
        <Button
          variant="outline"
          size="sm"
          title="Open a saved .ullm file"
          disabled={busy && !failed}
          onClick={() => file.current?.click()}
        >
          Resume
        </Button>
        <input
          ref={file}
          type="file"
          accept=".ullm"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) start(f).then(() => (e.target.value = ""));
          }}
        />
        <Button asChild variant="ghost" size="icon-sm" className="-mr-1.5 text-muted-foreground hover:text-foreground">
          <a href={REPO} target="_blank" rel="noopener" title="Source on GitHub" aria-label="Source on GitHub">
            <GitHubMark />
          </a>
        </Button>
        {/* the header's rule doubles as the weights meter */}
        <div
          aria-hidden
          className={cn(
            "absolute -bottom-px left-0 h-0.5 bg-meter transition-[width,opacity] duration-200",
            progress == null && "opacity-0 duration-700",
          )}
          style={{ width: `${(progress ?? 1) * 100}%` }}
        />
      </header>

      <div ref={log} aria-live="polite" className="flex-1 overflow-y-auto pt-2 pb-7">
        {shown.length ? (
          shown.map((m, i) =>
            m.role === "user" ? (
              <div key={i} className="mt-7 mb-2 whitespace-pre-wrap text-muted-foreground before:content-['›_']">
                {m.content}
              </div>
            ) : (
              // a reply streams in with every other token marked, then settles into plain text
              <div
                key={i}
                className={cn(
                  "max-w-[65ch] font-serif text-[17px] leading-[1.65] whitespace-pre-wrap [&>span]:rounded-[2px] [&>span]:transition-colors [&>span]:duration-1000",
                  m.live &&
                    "after:animate-blink after:text-muted-foreground after:content-['▍'] [&>span]:transition-none [&>span:nth-child(even)]:bg-mark",
                )}
              >
                {m.tokens ? m.tokens.map((s, j) => <span key={j}>{s}</span>) : m.content}
              </div>
            ),
          )
        ) : (
          <Note model={model} loaded={!!llm} failed={failed} />
        )}
      </div>

      <form onSubmit={send} className="border-t pt-3.5 pb-4">
        <div className="flex gap-2.5">
          <Textarea
            ref={input}
            rows={2}
            placeholder="Ask something"
            aria-label="Message"
            disabled={busy}
            value={draft}
            className="max-h-48 min-h-0 flex-1 resize-none font-mono text-[15px] md:text-[15px]"
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) =>
              e.key === "Enter" && !e.shiftKey && (e.preventDefault(), e.currentTarget.form?.requestSubmit())
            }
          />
          <Button type="submit" disabled={busy} className="h-auto px-5">
            Send
          </Button>
        </div>
        <div className="mt-2 flex items-center gap-4 text-xs text-muted-foreground max-sm:gap-2.5">
          <label className="flex items-center gap-1.5" title="0 always picks the likeliest token">
            temp
            <Input
              type="number"
              min={0}
              max={2}
              step={0.1}
              value={temp}
              onChange={(e) => setTemp(+e.target.value)}
              className="h-7 w-16 px-1.5 text-xs md:text-xs"
            />
          </label>
          <label className="flex items-center gap-1.5" title="Longest reply, in tokens">
            max
            <Input
              type="number"
              min={1}
              max={2048}
              value={max}
              onChange={(e) => setMax(+e.target.value)}
              className="h-7 w-16 px-1.5 text-xs md:text-xs"
            />
          </label>
          <label
            className="flex items-center gap-1.5"
            title="How the weights are stored on your GPU: fewer bits are smaller and faster, a little less exact. Reloads the model."
          >
            weights
            <select
              value={quant}
              disabled={busy}
              onChange={(e) => (location.search = `?model=${encodeURIComponent(model)}&quant=${e.target.value}`)}
              className="h-7 rounded-md border border-input bg-transparent px-1 text-xs shadow-xs outline-none focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/50 disabled:opacity-50"
            >
              {Object.entries(QUANTS)
                .toReversed()
                .map(([q, name]) => (
                  <option key={q} value={q}>
                    {name}
                  </option>
                ))}
            </select>
          </label>
          <output className={cn("ml-auto text-right", status.bad && "text-destructive")}>{status.text}</output>
        </div>
      </form>
    </main>
  );
}

// what the log shows before there is a conversation
function Note({ model, loaded, failed }: { model: string; loaded: boolean; failed: string | null }) {
  const name = <b>{repoName(model)}</b>;
  return (
    <div className="mt-[16vh] max-w-[50ch] font-serif text-lg leading-relaxed text-muted-foreground [&_b]:font-semibold [&_b]:text-foreground [&_p]:mb-4">
      {failed ? (
        <>
          <p>
            Couldn't load <b>{model}</b>: {failed}
          </p>
          <p>Check the repo id, pick another model above, or resume a saved file.</p>
        </>
      ) : loaded ? (
        <>
          <p>{name} is running on your GPU, in this tab. Nothing you type leaves it.</p>
          <p>
            Save keeps this conversation, and what the model remembers of it, in a file of a few MB. Resume picks it up
            again.
          </p>
        </>
      ) : (
        <p>Loading {name}…</p>
      )}
      <p className="mt-12 flex flex-wrap gap-x-5 gap-y-1 font-mono text-xs [&_a]:inline-flex [&_a]:items-center [&_a]:gap-1.5 [&_a]:underline-offset-4 [&_a:hover]:text-foreground [&_a:hover]:underline [&_svg]:size-3.5">
        <a href={REPO} target="_blank" rel="noopener">
          <GitHubMark /> kasvith/ullm
        </a>
        <a href="https://kasvith.me" target="_blank" rel="noopener">
          <Globe /> Kasun Vithanage
        </a>
      </p>
    </div>
  );
}

// GitHub's mark (Octicons, MIT); lucide has no brand icons
function GitHubMark() {
  return (
    <svg viewBox="0 0 16 16" fill="currentColor" aria-hidden>
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}
