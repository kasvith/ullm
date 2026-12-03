import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { Globe, SlidersHorizontal } from "lucide-react";
import { chatTemplate, type Message } from "../host/chat.ts";
import { boot, type Runtime } from "../host/host.ts";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Slider } from "@/components/ui/slider";
import { cn } from "cn";
import { Lattice } from "./Lattice.tsx";
import { go, ModelPicker } from "./ModelPicker.tsx";

const DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct";
const REPO = "https://github.com/kasvith/ullm";
const params = new URLSearchParams(location.search);
// how weights are stored on the GPU: 8-bit matches the original weights' greedy output on every reference model and
// is faster; 4-bit is half that again, a little less exact (and too coarse for the smallest models)
const QUANTS = { 8: "8-bit", 4: "4-bit", 0: "16-bit" } as const;
type Quant = 0 | 4 | 8;
const QUANT = (Number(params.get("quant") ?? 8) in QUANTS ? Number(params.get("quant") ?? 8) : 8) as Quant;
const QUANT_NOTES: Record<Quant, string> = {
  0: "The weights as published: the largest and slowest.",
  8: "Same output as 16-bit on every model ullm is tested with, at about half the size.",
  4: "About a third of the size, and the fastest. A little less exact; the smallest models feel it most.",
};
// a reply's settings: how varied (temperature), and how long at most
const LENGTHS = [128, 256, 512, 1024, 2048];
const tempNote = (t: number) =>
  t === 0
    ? "Always the likeliest next word: the same question gets the same reply."
    : t <= 0.5
      ? "Mostly the likeliest words, with a little variety."
      : t <= 1
        ? "Varied replies that stay on topic."
        : "Very varied: replies may wander off.";
// kept across reloads (a model or weights change reloads the page)
const stored = (k: string, ok: (v: number) => boolean, d: number) => {
  const v = Number(localStorage.getItem(k) ?? NaN);
  return ok(v) ? v : d;
};
const MOD = /Mac|iPhone|iPad/.test(navigator.userAgent) ? "⌘" : "Ctrl ";
const mb = (n: number) => (n / 1e6).toFixed(0);
const count = (n: number) => (n >= 1e9 ? `${+(n / 1e9).toFixed(2)}B` : `${Math.round(n / 1e6)}M`);
const since = (t: number) => ((performance.now() - t) / 1e3).toFixed(1);
const repoName = (id: string) => id.split("/").pop()!;

type Turn = Message & { tokens?: string[]; live?: boolean }; // tokens: replies generated here, shown token by token
type Status = { text: string; bad?: boolean };
type Load = { got: number; total: number; resuming: boolean }; // weights streaming in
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
  const [rate, setRate] = useState<number | null>(null); // decode tokens/s of that reply, or of the last one
  const [busy, setBusy] = useState(true);
  const [load, setLoad] = useState<Load | null>({ got: 0, total: 0, resuming: false }); // null when idle
  const [status, setStatus] = useState<Status>({ text: "Enter to send" });
  const [draft, setDraft] = useState("");
  const [temp, setTemp] = useState(() => stored("ullm.temp", (v) => v >= 0 && v <= 2, 0));
  const [max, setMax] = useState(() => stored("ullm.max", (v) => LENGTHS.includes(v), 256));
  const log = useRef<HTMLDivElement>(null),
    input = useRef<HTMLTextAreaElement>(null),
    file = useRef<HTMLInputElement>(null);

  // Prompt = the model's own chat template over the whole conversation; the runtime reuses KV for the shared prefix.
  const template = useMemo(() => llm && chatTemplate(llm.meta), [llm]);
  const prompt = (convo: Turn[]) => (template ? template(plain(convo)) : convo.map((m) => m.content).join("")); // base model: plain continuation

  // Load `model` from the HF mirror, or resume a snapshot file (runtime + this chat). A failed resume keeps the current one.
  async function start(snap?: Blob) {
    setBusy(true);
    setLoad({ got: 0, total: 0, resuming: !!snap });
    const t0 = performance.now();
    let next: Runtime;
    try {
      next = await boot({
        model,
        hf: import.meta.env.DEV ? "/hf" : undefined, // dev: the dev server's mirror of huggingface.co
        quant,
        snap,
        onProgress: (_, got, total) => setLoad({ got, total, resuming: !!snap }),
      });
    } catch (e) {
      setLoad(null);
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
    setLoad(null);
    setRate(null);
    setStatus({ text: `${snap ? "Resumed" : "Loaded"} in ${since(t0)}s` });
    setBusy(false);
  }
  // oxlint-disable-next-line react-hooks/exhaustive-deps, react/set-state-in-effect, react/exhaustive-effect-dependencies -- load once, on mount
  useEffect(() => void start(), []);
  useEffect(() => void (busy || input.current?.focus()), [busy]);
  useEffect(() => {
    localStorage.setItem("ullm.temp", String(temp));
    localStorage.setItem("ullm.max", String(max));
  }, [temp, max]);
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
        else setRate((n - 1) / ((performance.now() - t) / 1e3));
        setStatus({ text: `${n} tokens` });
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
  const progress = load ? (load.total ? load.got / load.total : 0) : llm ? 1 : 0;
  const fileBits = llm?.meta["config.json"]?.torch_dtype === "float32" ? "32-bit" : "16-bit"; // quant 0 keeps the files' type
  const fact = load
    ? load.total
      ? `${load.resuming ? "Resuming" : "Loading onto your GPU"}: ${mb(load.got)} of ${mb(load.total)} MB.`
      : `${load.resuming ? "Resuming" : "Loading"}…`
    : llm
      ? `${count(llm.params)} parameters in ${quant ? QUANTS[quant] : fileBits}: ${mb(llm.gpuBytes)} MB on your GPU.`
      : "Nothing loaded.";

  return (
    <div className="relative flex h-dvh narrow:flex-col">
      {/* the model, as an object: its weights on the GPU, what it is, how it's stored */}
      <aside
        aria-label="Model"
        className="die relative flex w-[clamp(380px,34vw,460px)] flex-none flex-col border-r bg-background text-foreground narrow:h-62 narrow:w-auto narrow:border-r-0 narrow:border-b"
      >
        {/* the lattice has a box of its own: nothing below it can resize it; a gradient fades it into the ground */}
        <Lattice
          progress={progress}
          bits={quant || 16}
          active={!!reply}
          className="absolute inset-x-0 top-16 h-[calc(100%-4rem)] w-full narrow:top-0 narrow:h-full"
        />
        <div className="relative z-10 flex h-16 flex-none items-center justify-between pr-4 pl-7 narrow:absolute narrow:inset-x-0 narrow:top-0 narrow:h-15 narrow:pl-5">
          <h1 className="text-[15px] font-semibold tracking-[-0.02em]">ullm</h1>
          <a
            href={REPO}
            target="_blank"
            rel="noopener"
            title="Source on GitHub"
            aria-label="Source on GitHub"
            className="flex size-11 items-center justify-center text-muted-foreground hover:text-foreground narrow:hidden"
          >
            <GitHubMark className="size-4.5" />
          </a>
        </div>
        <div className="flex-1" />
        <div className="relative flex-none bg-background before:pointer-events-none before:absolute before:inset-x-0 before:bottom-full before:h-28 before:bg-linear-to-b before:from-transparent before:to-background narrow:absolute narrow:inset-x-0 narrow:bottom-0 narrow:bg-transparent narrow:bg-linear-to-b narrow:from-transparent narrow:to-background narrow:to-50% narrow:pt-10 narrow:before:hidden">
          {/* the weights meter */}
          <div className="mx-7 h-0.5 bg-border narrow:hidden">
            <div
              className={cn(
                "h-full bg-meter transition-[width,opacity] duration-200",
                !load && "opacity-0 duration-700",
              )}
              style={{ width: `${progress * 100}%` }}
            />
          </div>
          <div className="flex flex-col gap-4.5 px-7 pt-5 pb-4.5 narrow:gap-2 narrow:px-3 narrow:pb-3">
            <ModelPicker model={model} quant={quant}>
              <Weights
                model={model}
                quant={quant}
                disabled={busy && !failed}
                className="hidden border-t p-3 narrow:flex"
              />
            </ModelPicker>
            <div className="flex flex-col gap-2 narrow:flex-row narrow:flex-wrap narrow:items-center narrow:gap-x-4 narrow:px-1">
              <p className="font-serif text-[17px] leading-normal text-soft narrow:font-mono narrow:text-xs">{fact}</p>
              {/* always there, so nothing moves when a reply starts */}
              <p className={cn("flex h-[18px] items-center gap-2.5", reply ? "text-meter" : "text-muted-foreground")}>
                {(reply || rate != null) && (
                  <span
                    aria-hidden
                    className={cn("size-2 rounded-[2px]", reply ? "bg-meter" : "bg-muted-foreground/40")}
                  />
                )}
                {rate != null && `${rate.toFixed(0)} tokens/s${reply ? "" : " in the last reply"}`}
              </p>
            </div>
            <Weights model={model} quant={quant} disabled={busy && !failed} className="narrow:hidden" />
            <Credits className="-my-2 narrow:hidden" />
          </div>
        </div>
      </aside>

      <main className="flex min-w-0 flex-1 flex-col">
        <div className="flex h-16 flex-none items-center justify-end gap-2 border-b px-6 narrow:absolute narrow:top-0 narrow:right-0 narrow:z-20 narrow:h-15 narrow:border-0 narrow:px-3 narrow:[color-scheme:dark]">
          <Button
            variant="outline"
            title="Save this conversation, and what the model remembers of it, to a small file"
            disabled={busy || !llm}
            onClick={save}
            className="h-10 rounded-[9px] px-4 text-xs hover:bg-secondary narrow:bg-background/80"
          >
            Save
          </Button>
          <Button
            variant="outline"
            title="Open a saved .ullm file"
            disabled={busy && !failed}
            onClick={() => file.current?.click()}
            className="h-10 rounded-[9px] px-4 text-xs hover:bg-secondary narrow:bg-background/80"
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
        </div>

        <div
          ref={log}
          aria-live="polite"
          className="min-h-0 flex-1 overflow-y-auto [scrollbar-gutter:stable_both-edges]"
        >
          <div className="mx-auto max-w-[680px] px-8 pt-6 pb-10 narrow:px-5">
            {shown.length ? (
              shown.map((m, i) =>
                m.role === "user" ? (
                  <p
                    key={i}
                    className="mt-7 mb-2.5 text-[13px] leading-relaxed whitespace-pre-wrap text-soft before:text-muted-foreground before:content-['›__']"
                  >
                    {m.content}
                  </p>
                ) : (
                  // a reply streams in with every other token marked, then settles into plain text
                  <div
                    key={i}
                    className={cn(
                      "max-w-[62ch] font-serif text-lg leading-[1.65] whitespace-pre-wrap [&>span]:rounded-[2px] [&>span]:transition-colors [&>span]:duration-1000",
                      m.live &&
                        "after:animate-blink after:text-muted-foreground after:content-['▍'] [&>span]:transition-none [&>span:nth-child(even)]:bg-mark",
                    )}
                  >
                    {m.tokens ? m.tokens.map((s, j) => <span key={j}>{s}</span>) : m.content}
                  </div>
                ),
              )
            ) : (
              <Note model={model} failed={failed} />
            )}
          </div>
        </div>

        {/* Enter sends from the message box; ⌘/Ctrl+Enter from anywhere in the composer, the settings panel too
            (keys from its fields bubble up here) */}
        {/* oxlint-disable-next-line jsx-a11y/no-noninteractive-element-interactions */}
        <form
          onSubmit={send}
          onKeyDown={(e) => {
            if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing) return;
            if (e.metaKey || e.ctrlKey || e.target === input.current) {
              e.preventDefault();
              e.currentTarget.requestSubmit();
            }
          }}
          className="mx-auto w-full max-w-[680px] flex-none px-8 pb-7 narrow:px-3 narrow:pb-3"
        >
          <div className="rounded-[14px] border bg-card shadow-[inset_0_1px_0_rgb(255_255_255/0.04)] focus-within:border-muted-foreground">
            <textarea
              ref={input}
              rows={3}
              placeholder="Ask something"
              title={`Enter or ${MOD}Enter to send, Shift+Enter for a new line`}
              aria-label="Message"
              disabled={busy}
              value={draft}
              className="block max-h-48 w-full resize-none bg-transparent px-4.5 pt-4 pb-1 text-sm leading-relaxed outline-none placeholder:text-muted-foreground disabled:cursor-not-allowed narrow:pt-3.5"
              onChange={(e) => setDraft(e.target.value)}
            />
            <div className="flex items-center gap-2 p-2 text-muted-foreground">
              <Settings temp={temp} max={max} setTemp={setTemp} setMax={setMax} />
              <output
                className={cn(
                  "ml-auto min-w-[11ch] text-right tabular-nums narrow:hidden",
                  status.bad && "text-destructive",
                )}
              >
                {status.text}
              </output>
              <Button
                type="submit"
                disabled={busy}
                aria-keyshortcuts="Meta+Enter Control+Enter"
                className="h-11 gap-2.5 rounded-[10px] px-4.5 text-xs font-semibold narrow:ml-auto narrow:px-5.5"
              >
                Send
                <kbd className="font-normal text-background/55 narrow:hidden">{MOD}↵</kbd>
              </Button>
            </div>
          </div>
          {status.bad && <p className="mt-2 hidden px-1 text-destructive narrow:block">{status.text}</p>}
        </form>
      </main>
    </div>
  );
}

// how the weights sit on the GPU; a change reloads the page (a fresh page gets a fresh GPU device)
// one of a few choices, as a row of buttons
function Segmented<T extends number>({
  options,
  value,
  label,
  onPick,
  disabled,
}: {
  options: T[];
  value: T;
  label: (v: T) => string;
  onPick: (v: T) => void;
  disabled?: boolean;
}) {
  return (
    <div className="grid auto-cols-fr grid-flow-col gap-[3px] rounded-[11px] border p-[3px]">
      {options.map((o) => (
        <button
          key={o}
          type="button"
          aria-pressed={o === value}
          disabled={disabled}
          onClick={() => o !== value && onPick(o)}
          className={cn(
            "h-10 rounded-lg font-semibold tabular-nums disabled:opacity-50",
            o === value ? "bg-foreground text-background" : "text-soft hover:bg-secondary",
          )}
        >
          {label(o)}
        </button>
      ))}
    </div>
  );
}

// how the weights sit on the GPU; a change reloads the page (a fresh page gets a fresh GPU device)
function Weights({
  model,
  quant,
  disabled,
  className,
}: {
  model: string;
  quant: Quant;
  disabled: boolean;
  className?: string;
}) {
  return (
    <fieldset className={cn("flex min-w-0 flex-col gap-2", className)}>
      <legend className="mb-2 text-muted-foreground">Weights on the GPU</legend>
      <Segmented
        options={[0, 8, 4] as Quant[]}
        value={quant}
        label={(q) => QUANTS[q]}
        onPick={(q) => go(model, q)}
        disabled={disabled}
      />
      <p className="leading-relaxed text-muted-foreground">{QUANT_NOTES[quant]} Changing it reloads the model.</p>
    </fieldset>
  );
}

// the next reply's settings, behind a button that says what they are
function Settings({
  temp,
  max,
  setTemp,
  setMax,
}: {
  temp: number;
  max: number;
  setTemp: (t: number) => void;
  setMax: (n: number) => void;
}) {
  const t = String(temp);
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          aria-label={`Reply settings: temperature ${t}, up to ${max} tokens`}
          className="h-11 gap-2 rounded-[10px] px-2.5 text-xs font-normal text-soft hover:bg-secondary dark:hover:bg-secondary"
        >
          <SlidersHorizontal className="size-4" />
          <span className="tabular-nums">
            <span className="narrow:hidden">Temperature </span>
            {t}, <span className="narrow:hidden">up to </span>
            {max} tokens
          </span>
        </Button>
      </PopoverTrigger>
      <PopoverContent
        side="top"
        align="start"
        sideOffset={10}
        className="flex w-[min(340px,calc(100vw-24px))] flex-col gap-6 rounded-[14px] p-4 font-mono text-xs"
      >
        <div className="flex flex-col gap-3">
          <div className="flex items-baseline justify-between">
            <span className="font-semibold">Temperature</span>
            <span className="text-soft tabular-nums">{t}</span>
          </div>
          <Slider
            aria-label="Temperature"
            min={0}
            max={2}
            step={0.1}
            value={[temp]}
            onValueChange={([v]) => setTemp(Math.round(v! * 10) / 10)}
            className="py-1.5"
          />
          <p className="leading-relaxed text-muted-foreground">{tempNote(temp)}</p>
        </div>
        <fieldset className="flex min-w-0 flex-col gap-2">
          <legend className="mb-3 font-semibold">Longest reply, in tokens</legend>
          <Segmented options={LENGTHS} value={max} label={String} onPick={setMax} />
          <p className="leading-relaxed text-muted-foreground">A token is about three quarters of a word.</p>
        </fieldset>
      </PopoverContent>
    </Popover>
  );
}

function Credits({ className }: { className?: string }) {
  return (
    <p
      className={cn(
        "flex flex-wrap gap-x-5.5 text-soft [&_a]:inline-flex [&_a]:min-h-11 [&_a]:items-center [&_a]:gap-2 [&_a:hover]:text-foreground [&_svg]:size-3.5",
        className,
      )}
    >
      <a href={REPO} target="_blank" rel="noopener">
        <GitHubMark /> kasvith/ullm
      </a>
      <a href="https://kasvith.me" target="_blank" rel="noopener">
        <Globe /> Kasun Vithanage
      </a>
    </p>
  );
}

// what the log shows before there is a conversation
function Note({ model, failed }: { model: string; failed: string | null }) {
  return (
    <div className="pt-[12vh] font-serif narrow:pt-4">
      {failed ? (
        <>
          <p className="mb-5 max-w-[24ch] text-[30px] leading-[1.3] tracking-[-0.01em] narrow:text-2xl">
            Couldn't load {repoName(model)}.
          </p>
          <p className="max-w-[46ch] text-lg leading-[1.65] text-soft">
            {failed}. Check the repo id, pick another model, or resume a saved file.
          </p>
        </>
      ) : (
        <>
          <p className="mb-5 max-w-[24ch] text-[30px] leading-[1.3] tracking-[-0.01em] narrow:text-2xl">
            Everything happens on your GPU, in this tab. Nothing you type leaves it.
          </p>
          <p className="max-w-[46ch] text-lg leading-[1.65] text-soft">
            Save keeps the conversation, and what the model remembers of it, in a file of a few MB. Resume picks it up
            again.
          </p>
        </>
      )}
      <Credits className="mt-8 hidden font-mono narrow:flex" />
    </div>
  );
}

// GitHub's mark (Octicons, MIT); lucide has no brand icons
function GitHubMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="currentColor" aria-hidden className={className}>
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}
