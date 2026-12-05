import {
  Fragment,
  lazy,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentProps,
  type CSSProperties,
  type FormEvent,
  type ReactNode,
} from "react";
import {
  ArrowUp,
  AudioLines,
  Check,
  ChevronsUpDown,
  Command,
  Copy,
  CornerDownLeft,
  Download,
  Ellipsis,
  FolderOpen,
  Globe,
  MessageSquareText,
  SlidersHorizontal,
  Square,
  SquarePen,
  X,
} from "lucide-react";
import { chatTemplate, type Message } from "../host/chat.ts";
import { boot, NoWebGPU, type Runtime } from "../host/host.ts";
import { Button } from "@/components/ui/button";
import { Kbd } from "@/components/ui/kbd";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Sidebar, SidebarContent, SidebarHeader, SidebarProvider, useSidebar } from "@/components/ui/sidebar";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "cn";
import { Lattice } from "./Lattice.tsx";
import { hear, Mic, pcmOf, speechModel, useEar, write, type Said } from "./Mic.tsx";
import { NoGpu } from "./NoGpu.tsx";
import { go, ModelPicker } from "./ModelPicker.tsx";

// the markdown renderer is about as big as the rest of the app: it loads on its own, from the start, alongside the model
const md = import("./Markdown.tsx");
const Markdown = lazy(() => md.then((m) => ({ default: m.Markdown })));

const REPO = "https://github.com/kasvith/ullm";
// how weights are stored on the GPU: 8-bit matches the original weights' greedy output on every reference model and
// is faster; 4-bit is half that again, a little less exact (and too coarse for the smallest models)
const QUANTS = { 8: "8-bit", 4: "4-bit", 0: "16-bit" } as const;
type Quant = 0 | 4 | 8;
// what the page does: chat with a model, or write down speech (Whisper's own model, in the sidebar; no chat model loads
// for it). Text to speech joins them when the runtime has a model for it
type Mode = "chat" | "listen";
const MODES = [
  ["chat", "Chat", MessageSquareText],
  ["listen", "Speech to text", AudioLines],
] as const;
// what the URL asks for (no model: none loads until one is picked; mode=listen: Speech to text), and the tokens a reply
// may use (boot()'s vocab: this browser's choice, kept in localStorage)
const wanted = () => {
  const p = new URLSearchParams(location.search),
    q = Number(p.get("quant") ?? 8);
  return {
    model: p.get("model") ?? "",
    quant: (q in QUANTS ? q : 8) as Quant,
    vocab: localStorage.getItem("ullm.vocab") === "common" ? VOCAB : 0,
    mode: (p.get("mode") === "listen" ? "listen" : "chat") as Mode,
  };
};
const chatting = () => !!wanted().model && wanted().mode === "chat"; // the chat model loads on arrival
// a transcript's language, by name; its clip's length
const langs = new Intl.DisplayNames(["en"], { type: "language" });
const langName = (code: string) => {
  try {
    return langs.of(code) ?? code;
  } catch {
    return code;
  }
};
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
// Common: a reply picks only from the first VOCAB token ids (and the special ones). Byte-level BPE vocabularies number
// tokens about by frequency, so decode skips scoring the rest: most of lm_head, the largest matvec. Rarer words then
// come out in pieces or as other words, even in English; scripts other than Latin mostly have no tokens left.
const VOCAB = 32768;
const VOCAB_NOTES: Record<number, string> = {
  0: "Every token the model has: any language. Changing it reloads the model.",
  [VOCAB]:
    "Only its 32k commonest: up to a fifth faster with a large vocabulary (Qwen, Llama 3), but rarer words come out as others, even in English. Most other scripts break. Changing it reloads the model.",
};
const QUANT_NOTES: Record<Quant, string> = {
  0: "The weights as published: the largest and slowest. Changing it reloads the model.",
  8: "Same output as 16-bit on every model ullm is tested with, at about half the size. Changing it reloads the model.",
  4: "About a third of the size, and the fastest. A little less exact; the smallest models feel it most. Changing it reloads the model.",
};
// a reply's settings: how varied (temperature), and how long at most
const LENGTHS = [128, 256, 512, 1024, 2048];
const TEMP = 0,
  MAX = 256; // the defaults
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
const MAC = /Mac|iPhone|iPad/.test(navigator.userAgent);
// a shortcut as this platform writes it (⇧⌘O; Ctrl+Shift+O) and as aria-keyshortcuts does (Meta+Shift+O)
type Keys = { shown: string; aria: string };
const keys = (k: string, shift = false): Keys => ({
  shown: MAC ? `${shift ? "⇧" : ""}⌘${k}` : `Ctrl+${shift ? "Shift+" : ""}${k}`,
  aria: `${MAC ? "Meta" : "Control"}+${shift ? "Shift+" : ""}${k}`,
});
const ACTION = "h-10 gap-2 rounded-[9px] pr-4 pl-3 text-xs hover:bg-secondary [&_svg]:size-[18px]"; // New chat, Save, Resume, Settings
const REPLY = "max-w-[62ch] font-serif text-lg leading-[1.65]";
const KBD = "h-6 gap-0.5 rounded-md bg-background/10 px-1.5 font-mono text-[11px] text-background/70"; // on the light Send button
const mb = (n: number) => (n / 1e6).toFixed(0);
const count = (n: number) => (n >= 1e9 ? `${+(n / 1e9).toFixed(2)}B` : `${Math.round(n / 1e6)}M`);
const since = (t: number) => ((performance.now() - t) / 1e3).toFixed(1);
const repoName = (id: string) => id.split("/").pop()!;
const bitsOf = (rt?: Runtime | null) => (rt?.meta["config.json"]?.torch_dtype === "float32" ? "32-bit" : "16-bit"); // quant 0 keeps the files' type

// live: the reply being written; note: how a reply ended, shown under it
type Turn = Message & { live?: boolean; note?: string };
type Status = { text: string; bad?: boolean };
type Load = { got: number; total: number; resuming: boolean }; // weights streaming in
type Heard = Said & { from: string }; // a transcript, and what it's of: a recording or a file
const plain = (turns: Turn[]): Message[] => turns.map(({ role, content }) => ({ role, content })); // what templates and snapshots get

declare global {
  interface Window {
    llm?: Runtime;
  } // the running runtime, for the console
}

export function App() {
  const [model, setModel] = useState(() => wanted().model);
  const [quant, setQuant] = useState<Quant>(() => wanted().quant);
  const [vocab, setVocab] = useState(() => wanted().vocab);
  const [llm, setLlm] = useState<Runtime | null>(null);
  const [failed, setFailed] = useState<string | null>(null); // why the first load failed
  const [noGpu, setNoGpu] = useState<NoWebGPU | null>(null); // no WebGPU: a screen of its own, with how to get it
  const [turns, setTurns] = useState<Turn[]>([]);
  const [reply, setReply] = useState<string | null>(null); // the reply being generated
  const [rate, setRate] = useState<number | null>(null); // decode tokens/s of that reply, or of the last one
  const [busy, setBusy] = useState(chatting);
  const [load, setLoad] = useState<Load | null>(() => (chatting() ? { got: 0, total: 0, resuming: false } : null)); // null when idle
  const [mode, setMode] = useState(() => wanted().mode);
  const [heard, setHeard] = useState<Heard[]>([]); // Speech to text's transcripts, oldest first
  const [opening, setOpening] = useState(""); // an audio file being written down
  const [status, setStatus] = useState<Status>({ text: "" }); // the panel's speed line shows it; an error gets a line under the composer
  const [draft, setDraft] = useState("");
  const [temp, setTemp] = useState(() => stored("ullm.temp", (v) => v >= 0 && v <= 2, TEMP));
  const [max, setMax] = useState(() => stored("ullm.max", (v) => LENGTHS.includes(v), MAX));
  const [system, setSystem] = useState(() => localStorage.getItem("ullm.system") ?? "");
  const log = useRef<HTMLElement>(null),
    input = useRef<HTMLTextAreaElement>(null),
    file = useRef<HTMLInputElement>(null),
    audio = useRef<HTMLInputElement>(null),
    stop = useRef(false), // Stop (or Esc) while a reply is written: it ends after the token in flight
    fresh = useRef(false); // New chat while a reply is written: it stops, then the conversation goes

  // Prompt = the model's own chat template over the whole conversation; the runtime reuses KV for the shared prefix.
  const template = useMemo(() => llm && chatTemplate(llm.meta), [llm]);
  // the system prompt goes first; a base model (no template) gets plain continuation, without it
  const prompt = (convo: Turn[]) =>
    template
      ? template([...(system.trim() ? [{ role: "system", content: system.trim() } as const] : []), ...plain(convo)])
      : convo.map((m) => m.content).join("");

  // boot a model in this page: on load, for another model or weights (the conversation carries over: every reply
  // prefills it in full), or from a saved file
  async function start(snap?: Blob, want = snap ? { model, quant, vocab } : wanted()) {
    setBusy(true);
    setLoad({ got: 0, total: 0, resuming: !!snap });
    // another model or weights: free the GPU first, as both may not fit; a file keeps the old one until it loads
    let keep = llm;
    if (!snap && llm) {
      llm.device.destroy();
      setLlm((keep = null));
    }
    if (!snap) {
      // the lattice redraws at the new size as it loads
      setModel(want.model);
      setQuant(want.quant);
      setVocab(want.vocab);
    }
    const t0 = performance.now();
    let next: Runtime;
    try {
      next = await boot({
        model: want.model,
        hf: import.meta.env.DEV ? "/hf" : undefined, // dev: the dev server's mirror of huggingface.co
        quant: want.quant,
        vocab: want.vocab,
        snap,
        // a render per MB, not per network read
        onProgress: (_, got, total) =>
          setLoad((l) => (l?.total === total && mb(l.got) === mb(got) ? l : { got, total, resuming: !!snap })),
      });
    } catch (e) {
      setLoad(null);
      setStatus({ text: (e as Error).message, bad: true });
      if (!keep) setFailed((e as Error).message);
      if (e instanceof NoWebGPU) setNoGpu(e);
      return setBusy(!keep);
    }
    keep?.device.destroy();
    setFailed(null);
    window.llm = next;
    setLlm(next);
    setModel(next.model);
    setQuant(next.quant as Quant);
    setVocab(next.vocab);
    localStorage.setItem("ullm.last", JSON.stringify({ model: next.model, quant: next.quant })); // main.tsx's
    if (snap) setTurns(next.app?.messages ?? []);
    setLoad(null);
    setRate(null);
    setStatus({ text: `${snap ? "Resumed" : "Loaded"} in ${since(t0)}s` });
    setBusy(false);
  }
  // oxlint-disable-next-line react-hooks/exhaustive-deps, react/set-state-in-effect, react/exhaustive-effect-dependencies -- load once, on mount
  useEffect(() => void (chatting() && start()), []);
  const listen = mode === "listen",
    ear = useEar(); // Whisper, as it loads
  // Speech to text shows its model loaded, as Chat does (the mic loads it only when used)
  useEffect(() => void (listen && hear().catch(() => {})), [listen]);
  const writing = reply != null;
  useEffect(() => {
    if (!writing) return;
    const esc = (e: KeyboardEvent) => {
      if (e.key === "Escape") stop.current = true;
    };
    addEventListener("keydown", esc);
    return () => removeEventListener("keydown", esc);
  }, [writing]);
  // ⌘/Ctrl shortcuts press the button that declares them (aria-keyshortcuts): what a click does, nothing while it's
  // disabled. ⌘K the model, ⇧⌘O a new chat, ⌘S save, ⌘O resume, ⌘, settings
  useEffect(() => {
    const press = (e: KeyboardEvent) => {
      if (!(MAC ? e.metaKey : e.ctrlKey) || e.altKey || e.repeat) return;
      const b = document.querySelector<HTMLElement>(
        `[aria-keyshortcuts="${CSS.escape(keys(e.key.toUpperCase(), e.shiftKey).aria)}"]`,
      );
      if (!b) return;
      e.preventDefault();
      b.click();
    };
    addEventListener("keydown", press);
    return () => removeEventListener("keydown", press);
  }, []);
  // the picker and the weights buttons change the URL; so do back and forward. Mid-load or mid-reply there's no
  // stopping the GPU, so then the page reloads instead; so does back to no model
  // back or forward across the mode switch changes only the mode: the chat model stays as it is
  useEffect(() => {
    const on = () => {
      const w = wanted();
      setMode(w.mode);
      if (w.mode === "listen" || (w.model === model && w.quant === quant && w.vocab === vocab && (llm || busy))) return;
      if (!w.model || (busy && !failed)) location.reload();
      else void start();
    };
    addEventListener("popstate", on);
    return () => removeEventListener("popstate", on);
  });
  // back to the message box after a reply, where there's a mouse; on a phone that would raise the keyboard over it
  useEffect(() => void (busy || !matchMedia("(pointer: fine)").matches || input.current?.focus()), [busy]);
  // a log scrolled to its end stays there when it gets shorter (a phone's keyboard opening, the message box growing)
  useEffect(() => {
    const el = log.current!;
    let h = el.clientHeight;
    const ro = new ResizeObserver(() => {
      if (el.scrollHeight - el.scrollTop - h < 8) el.scrollTop = el.scrollHeight;
      h = el.clientHeight;
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    localStorage.setItem("ullm.temp", String(temp));
    localStorage.setItem("ullm.max", String(max));
    localStorage.setItem("ullm.system", system);
  }, [temp, max, system]);
  // oxlint-disable-next-line react/exhaustive-effect-dependencies -- follow the log as turns and the reply grow
  useEffect(() => void (log.current && (log.current.scrollTop = log.current.scrollHeight)), [turns, reply]);

  async function send(e: FormEvent) {
    e.preventDefault();
    const msg = draft.trim();
    if (!msg || busy || !llm) return;
    const convo: Turn[] = [...turns, { role: "user", content: msg }];
    setDraft("");
    if (input.current) input.current.style.height = "";
    setBusy(true);
    setTurns(convo);
    setReply("");
    setStatus({ text: "" });
    stop.current = false;
    let text = "";
    let t = 0,
      n = 0, // rate counts decode only, from the first token
      tps = 0;
    try {
      for await (const s of llm.generate(prompt(convo), { temp, max })) {
        setReply((text += s));
        if (!n++) t = performance.now();
        else setRate((tps = (n - 1) / ((performance.now() - t) / 1e3)));
        // leaving the loop ends the generator where it waits; the next reply's prefill re-syncs the KV to the text kept
        if (stop.current) break;
      }
      const note = stop.current
        ? `Stopped at ${n} tokens`
        : n >= max
          ? `${n} tokens: the longest reply allowed`
          : `${n} tokens at ${tps.toFixed(0)} tokens/s`;
      setTurns([...convo, { role: "assistant", content: text, note }]);
    } catch (err) {
      setTurns(turns); // drop the failed turn, give the text back
      setDraft(msg);
      setStatus({ text: (err as Error).message, bad: true });
    }
    if (fresh.current) {
      fresh.current = false;
      setTurns([]);
    }
    setReply(null);
    setBusy(false);
  }

  // Chat or Speech to text: the URL says which; the chat model loads when Chat is first shown
  function toMode(m: Mode) {
    const u = new URL(location.href);
    if (m === "listen") u.searchParams.set("mode", m);
    else u.searchParams.delete("mode");
    history.pushState(null, "", u);
    setMode(m);
    setStatus({ text: "" });
    if (m === "chat" && !llm && !busy && wanted().model) void start();
  }

  // ponytail: a file and a recording written down at once would share Whisper's one context; one at a time in practice
  async function openAudio(f: File) {
    setOpening(f.name);
    setStatus({ text: "" });
    try {
      const said = await write(await pcmOf(f));
      if (said.text) setHeard((h) => [...h, { ...said, from: f.name }]);
      else setStatus({ text: `Heard no speech in ${f.name}.`, bad: true });
    } catch (e) {
      setStatus({ text: `Speech: ${(e as Error).message}`, bad: true });
    }
    setOpening("");
  }

  // start over, the model as it is: the next prompt shares little with the old one, so its prefill re-syncs the KV
  function newChat() {
    if (writing) return void (stop.current = fresh.current = true);
    setTurns([]);
    if (status.bad) setStatus({ text: "" });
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

  // The live reply sits where its finished turn will, so the same element just drops `live` and its cursor.
  const line = (!status.bad && status.text) || (rate != null ? `${rate.toFixed(0)} tokens/s in the last reply` : "");
  const shown: Turn[] = writing ? [...turns, { role: "assistant", content: reply, live: true }] : turns;
  const progress = load ? (load.total ? load.got / load.total : 0) : llm ? 1 : 0;
  const fileBits = bitsOf(llm);
  // a repo published in 4 bits (AWQ, GPTQ): its matrices load as they are, whatever the weights setting
  const pre: string | undefined = llm?.meta["config.json"]?.quantization_config?.quant_method;
  const bitsText = pre ? `4-bit ${pre.toUpperCase()}` : quant ? QUANTS[quant] : fileBits;
  const fact = load
    ? load.total
      ? `${load.resuming ? "Resuming" : "Loading onto your GPU"}: ${mb(load.got)} of ${mb(load.total)} MB.`
      : `${load.resuming ? "Resuming" : "Loading"}…`
    : llm
      ? `${count(llm.params)} parameters in ${bitsText}: ${mb(llm.gpuBytes)} MB on your GPU${llm.compat ? ", in WebGPU's compatibility mode" : ""}.`
      : "Nothing loaded.";
  // the same, in the phone's header
  const short = load
    ? load.total
      ? `${load.resuming ? "Resuming" : "Loading"}: ${mb(load.got)} of ${mb(load.total)} MB`
      : `${load.resuming ? "Resuming" : "Loading"}…`
    : llm
      ? `${count(llm.params)} in ${bitsText}, ${mb(llm.gpuBytes)} MB on the GPU`
      : "Nothing loaded";
  // the sidebar's model: the chat model, or in Speech to text, Whisper (as published: no weights choice yet)
  const ew = ear?.w,
    live = writing && !listen; // a reply being written, shown
  const side = listen
    ? {
        model: ear?.model ?? speechModel(),
        progress: ew ? 1 : ear?.total ? ear.got / ear.total : 0,
        loading: !!ear && !ew && !ear.error,
        fact: ear?.error
          ? `Couldn't load it: ${ear.error}.`
          : ew
            ? `${count(ew.params)} parameters in ${bitsOf(ew)}: ${mb(ew.gpuBytes)} MB on your GPU.`
            : ear?.total
              ? `Loading onto your GPU: ${mb(ear.got)} of ${mb(ear.total)} MB.`
              : "Loading…",
        short: ew
          ? `${count(ew.params)} in ${bitsOf(ew)}, ${mb(ew.gpuBytes)} MB on the GPU`
          : ear?.total
            ? `Loading: ${mb(ear.got)} of ${mb(ear.total)} MB`
            : "Loading…",
        line: ear?.ms ? `Loaded in ${(ear.ms / 1e3).toFixed(1)}s` : "",
      }
    : { model, progress, loading: !!load, fact, short, line };

  // the conversation's actions, and the settings: in the top bar (bar) or a phone's menu
  const actions = (bar: boolean) => (
    <>
      <Action
        bar={bar}
        named
        icon={<SquarePen />}
        label="New chat"
        tip="Start over with this model"
        keys={keys("O", true)}
        disabled={!turns.length}
        onClick={newChat}
      />
      <Action
        bar={bar}
        icon={<Download />}
        label="Save"
        tip="Save the conversation to a file"
        keys={keys("S")}
        disabled={busy || !llm}
        onClick={save}
      />
      <Action
        bar={bar}
        icon={<FolderOpen />}
        label="Resume"
        tip="Resume a saved conversation"
        keys={keys("O")}
        disabled={busy && !failed}
        onClick={() => file.current?.click()}
      />
      <Settings bar={bar} temp={temp} max={max} system={system} />
    </>
  );

  return (
    <SidebarProvider defaultOpen={false} style={{ "--sidebar-width": "22rem" } as CSSProperties}>
      <div className="relative flex h-dvh min-w-0 flex-1 narrow:fixed narrow:inset-x-0 narrow:top-(--vvt) narrow:h-(--vvh) narrow:flex-col narrow:px-[env(safe-area-inset-left)]">
        {/* the model, as an object: its weights on the GPU, what it is, how it's stored */}
        <aside
          aria-label="Model"
          className="die relative flex w-[clamp(380px,34vw,460px)] flex-none flex-col border-r bg-background text-foreground narrow:w-auto narrow:border-r-0 narrow:border-b narrow:pt-[env(safe-area-inset-top)]"
        >
          {/* the lattice has a box of its own: nothing below it can resize it; a gradient fades it into the ground */}
          <Lattice
            progress={side.progress}
            loading={side.loading}
            bits={listen ? 16 : pre ? 4 : quant || 16}
            active={live}
            className="absolute inset-x-0 top-16 h-[calc(100%-4rem)] w-full narrow:top-0 narrow:h-full narrow:opacity-60"
          />
          <div className="relative z-10 flex h-16 flex-none items-center justify-between pr-4 pl-7 narrow:sr-only">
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
          <div className="flex-1 narrow:hidden" />
          <div className="relative flex-none bg-background before:pointer-events-none before:absolute before:inset-x-0 before:bottom-full before:h-28 before:bg-linear-to-b before:from-transparent before:to-background narrow:bg-transparent narrow:before:hidden">
            {/* the weights meter */}
            <div className="mx-7 h-0.5 bg-border narrow:hidden">
              <div
                className={cn(
                  "h-full bg-meter transition-[width,opacity] duration-200",
                  !side.loading && "opacity-0 duration-700",
                )}
                style={{ width: `${side.progress * 100}%` }}
              />
            </div>
            <div className="flex flex-col gap-4.5 px-7 pt-5 pb-4.5 narrow:flex-row narrow:items-center narrow:gap-1.5 narrow:p-2">
              <ModelPicker
                model={side.model}
                quant={quant}
                speech={listen}
                shortcut={keys("K")}
                onClear={() => (setTemp(TEMP), setMax(MAX), setSystem(""))}
                sub={live && rate != null ? <span className="text-meter">{rate.toFixed(0)} tokens/s</span> : side.short}
              />
              <div className="flex min-h-[77px] flex-col gap-2 narrow:hidden">
                {/* the block holds two lines of this (77px: 2 × 25.5, the gap, the speed line), so a fact that wraps
                  once loaded doesn't move anything */}
                <p className="font-serif text-[17px] leading-normal text-soft">{side.fact}</p>
                {/* always there, so nothing moves when a reply starts */}
                {/* the live speed while a reply is written; otherwise the latest on the model: loaded, saved, or the
                  last reply's speed */}
                <p className={cn("flex h-[18px] items-center gap-2.5", live ? "text-meter" : "text-muted-foreground")}>
                  {(live || side.line) && (
                    <span
                      aria-hidden
                      className={cn("size-2 rounded-[2px]", live ? "bg-meter" : "bg-muted-foreground/40")}
                    />
                  )}
                  {live ? rate != null && `${rate.toFixed(0)} tokens/s` : side.line}
                </p>
              </div>
              {!listen && (
                <Weights
                  model={model}
                  quant={quant}
                  pre={pre}
                  disabled={(busy && !failed) || !model}
                  className="narrow:hidden"
                />
              )}
              <Credits className="-my-2 narrow:hidden" />
              {/* phones: the rest of the panel, and New chat / Save / Resume, behind one button in the header */}
              <Popover>
                <PopoverTrigger asChild>
                  <Button
                    variant="ghost"
                    aria-label="New chat, save, resume, weights"
                    className="hidden size-12 flex-none rounded-xl bg-card/75 backdrop-blur-md hover:bg-secondary narrow:flex dark:hover:bg-secondary"
                  >
                    <Ellipsis className="size-5" />
                  </Button>
                </PopoverTrigger>
                <PopoverContent
                  align="end"
                  sideOffset={8}
                  className="flex w-[min(340px,calc(100vw-24px))] flex-col gap-5 rounded-[14px] p-4 font-mono text-xs"
                >
                  {!listen && (
                    <>
                      {/* four across: each icon over its label */}
                      <div className="grid grid-cols-4 gap-2 [&>button]:h-auto [&>button]:flex-col [&>button]:gap-1.5 [&>button]:px-2 [&>button]:py-2.5">
                        {actions(false)}
                      </div>
                      <Weights model={model} quant={quant} pre={pre} disabled={(busy && !failed) || !model} />
                    </>
                  )}
                  <Credits className="-my-2" />
                </PopoverContent>
              </Popover>
            </div>
            {/* phones: the modes, under the header */}
            <Modes mode={mode} onPick={toMode} className="mx-2 mb-2 hidden narrow:grid" />
          </div>
        </aside>

        <div className="relative flex min-h-0 min-w-0 flex-1">
          {/* one scroller for the whole column, so its scrollbar runs full height: the actions stick to its top and the
          composer to its bottom, each over a fade, and the conversation passes under them */}
          <main
            ref={log}
            className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto overscroll-contain [scrollbar-gutter:stable_both-edges]"
          >
            <div className="sticky top-0 z-10 flex h-16 flex-none items-center justify-end gap-2 bg-linear-to-b from-background from-70% to-transparent px-6 narrow:hidden">
              <Modes mode={mode} onPick={toMode} className="mr-auto" />
              {!listen && actions(true)}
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
              aria-live="polite"
              className="mx-auto w-full max-w-[680px] flex-1 px-8 pt-2 pb-6 narrow:px-4 narrow:pt-4 narrow:pb-4"
            >
              {listen ? (
                <Transcripts heard={heard} />
              ) : shown.length ? (
                shown.map((m, i) =>
                  m.role === "user" ? (
                    <p
                      key={i}
                      className="mt-7 mb-2.5 text-[13px] leading-relaxed whitespace-pre-wrap text-soft before:text-muted-foreground before:content-['›__']"
                    >
                      {m.content}
                    </p>
                  ) : (
                    // markdown, its new words marked in amber as they come (plain text, should the renderer be late)
                    <Fragment key={i}>
                      <Suspense fallback={<p className={REPLY}>{m.content}</p>}>
                        <Markdown text={m.content} live={m.live} className={REPLY} />
                      </Suspense>
                      {!m.live && (
                        <p className="mt-2 flex gap-3 text-[11px] text-muted-foreground">
                          {m.note}
                          <CopyReply text={m.content} />
                        </p>
                      )}
                    </Fragment>
                  ),
                )
              ) : noGpu ? (
                <NoGpu api={noGpu.api} />
              ) : (
                <Note model={model} failed={failed} />
              )}
            </div>

            {listen ? (
              // Speech to text: record, or open or drop an audio file, where Chat's composer is
              <div className="sticky bottom-0 z-10 mx-auto w-full max-w-[680px] flex-none bg-linear-to-b from-transparent to-background to-[1.5rem] px-8 pt-6 pb-6 narrow:px-2 narrow:pt-4 narrow:pb-[max(0.5rem,var(--safe-b))]">
                {/* oxlint-disable-next-line jsx-a11y/no-static-element-interactions -- a drop target; Open a file does the same */}
                <div
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    const f = e.dataTransfer.files[0];
                    if (f && !opening) void openAudio(f);
                  }}
                  className="flex flex-wrap items-center gap-x-4 gap-y-3 rounded-[14px] border border-dashed border-muted-foreground/40 bg-card p-3.5 shadow-[0_12px_40px_-12px_rgb(0_0_0/0.5),inset_0_1px_0_rgb(255_255_255/0.04)]"
                >
                  <Mic
                    big
                    disabled={!!opening}
                    onText={(said) => setHeard((h) => [...h, { ...said, from: "Recording" }])}
                    onError={(text) => setStatus({ text, bad: true })}
                  />
                  <p className="flex min-w-0 flex-1 flex-col gap-1">
                    <span className="text-sm">
                      {opening ? (
                        `Writing down ${opening}…`
                      ) : (
                        <>
                          Record, or <span className="narrow:hidden">drop an audio file</span>
                          <span className="hidden narrow:inline">open a file</span>
                        </>
                      )}
                    </span>
                    <span className="text-[11px] text-muted-foreground">Up to 30 s a clip</span>
                  </p>
                  <Button
                    type="button"
                    variant="outline"
                    disabled={!!opening}
                    onClick={() => audio.current?.click()}
                    aria-label="Open a file"
                    className="h-11 rounded-[10px] text-xs narrow:size-11 narrow:p-0"
                  >
                    <FolderOpen className="hidden narrow:block" />
                    <span className="narrow:hidden">Open a file</span>
                  </Button>
                  <input
                    ref={audio}
                    type="file"
                    accept="audio/*,video/*"
                    hidden
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      e.target.value = "";
                      if (f) void openAudio(f);
                    }}
                  />
                </div>
                {status.bad && <p className="mt-2 px-1 text-destructive">{status.text}</p>}
              </div>
            ) : (
              <>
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
                  className="sticky bottom-0 z-10 mx-auto w-full max-w-[680px] flex-none bg-linear-to-b from-transparent to-background to-[1.5rem] px-8 pt-6 pb-6 narrow:px-2 narrow:pt-4 narrow:pb-[max(0.5rem,var(--safe-b))]"
                >
                  <div className="@container rounded-[14px] border bg-card shadow-[0_12px_40px_-12px_rgb(0_0_0/0.5),inset_0_1px_0_rgb(255_255_255/0.04)] focus-within:border-muted-foreground narrow:flex narrow:items-end narrow:gap-1 narrow:p-1">
                    <textarea
                      ref={input}
                      rows={1}
                      placeholder={llm || busy ? "Ask something" : "Choose a model first"}
                      title={`Enter or ${MAC ? "⌘" : "Ctrl+"}Enter to send, Shift+Enter for a new line`}
                      aria-label="Message"
                      disabled={busy || !llm}
                      value={draft}
                      className="block max-h-48 min-h-[calc(2lh+1.25rem)] w-full resize-none bg-transparent px-4.5 pt-4 pb-1 text-sm leading-relaxed outline-none placeholder:text-muted-foreground disabled:cursor-not-allowed narrow:order-2 narrow:max-h-40 narrow:min-h-0 narrow:min-w-0 narrow:flex-1 narrow:px-1 narrow:py-2.5 narrow:text-base narrow:leading-normal"
                      onChange={(e) => {
                        setDraft(e.target.value);
                        // it grows with what's typed, up to its max-height; a log at its end stays there
                        const l = log.current!,
                          end = l.scrollHeight - l.scrollTop - l.clientHeight < 8;
                        e.target.style.height = "auto";
                        e.target.style.height = `${e.target.scrollHeight}px`;
                        if (end) l.scrollTop = l.scrollHeight;
                      }}
                    />
                    <div className="flex items-center gap-2 p-2 text-muted-foreground narrow:contents">
                      <Mic
                        disabled={busy || !llm}
                        className="narrow:order-1"
                        onError={(text) => setStatus({ text, bad: true })}
                        onText={({ text: said }) => {
                          setDraft((d) => (d.trim() ? `${d.trimEnd()} ${said}` : said));
                          requestAnimationFrame(() => {
                            const t = input.current!;
                            t.style.height = "auto";
                            t.style.height = `${t.scrollHeight}px`;
                            t.focus();
                          });
                        }}
                      />
                      <Button
                        // while a reply is written, Send is Stop (same size, so nothing moves)
                        type={writing ? "button" : "submit"}
                        onClick={writing ? () => (stop.current = true) : undefined}
                        disabled={busy && !writing}
                        aria-keyshortcuts={writing ? "Escape" : "Meta+Enter Control+Enter"}
                        className="ml-auto h-11 rounded-[10px] pr-2.5 pl-4.5 text-xs font-semibold narrow:order-3 narrow:size-11 narrow:p-0"
                      >
                        {/* both labels share one cell, so the button is as wide as the wider: nothing moves when it turns */}
                        <span className="grid narrow:hidden">
                          <span
                            className={cn(
                              "flex items-center justify-between gap-3 [grid-area:1/1]",
                              writing && "invisible",
                            )}
                          >
                            Send
                            <Kbd className={KBD}>
                              {MAC ? <Command className="size-3.5" /> : "Ctrl"}
                              <CornerDownLeft className="size-3.5" />
                            </Kbd>
                          </span>
                          <span
                            className={cn(
                              "flex items-center justify-between gap-3 [grid-area:1/1]",
                              !writing && "invisible",
                            )}
                          >
                            Stop
                            <Kbd className={KBD}>Esc</Kbd>
                          </span>
                        </span>
                        <span className="hidden narrow:contents">
                          <span className="sr-only">{writing ? "Stop" : "Send"}</span>
                          {writing ? <Square className="size-4 fill-current" /> : <ArrowUp className="size-5" />}
                        </span>
                      </Button>
                    </div>
                  </div>
                  {/* an error gets a line of its own, under the box */}
                  {status.bad && !noGpu && <p className="mt-2 px-1 text-destructive">{status.text}</p>}
                </form>
              </>
            )}
          </main>
          {/* a model loading: how far, over the column (the conversation stays under it, and carries over); it shows
          only if loading takes a moment */}
          {load && !listen && (
            <div className="absolute inset-0 z-20 grid animate-in place-items-center bg-background/60 p-4 backdrop-blur-[2px] delay-300 duration-300 fade-in fill-mode-backwards">
              <div className="w-[min(400px,100%)] rounded-[14px] border bg-card p-6 shadow-[0_12px_40px_-12px_rgb(0_0_0/0.5),inset_0_1px_0_rgb(255_255_255/0.04)]">
                <p className="text-muted-foreground">
                  {load.resuming ? "Resuming a saved conversation" : "Loading onto your GPU"}
                </p>
                <p className="mt-1 truncate font-serif text-[22px] leading-[1.3] font-semibold tracking-[-0.01em]">
                  {load.resuming ? "From your file" : repoName(model)}
                </p>
                <progress
                  aria-label="Weights loaded"
                  value={progress}
                  className="mt-5 block h-1 w-full appearance-none overflow-hidden rounded-full bg-border [&::-moz-progress-bar]:bg-meter [&::-webkit-progress-bar]:bg-border [&::-webkit-progress-value]:bg-meter"
                />
                <p className="mt-3 flex justify-between text-soft tabular-nums">
                  <span>{load.total ? `${mb(load.got)} of ${mb(load.total)} MB` : "Starting…"}</span>
                  {/* a fixed width: nothing moves when a digit is added */}
                  {load.total > 0 && <span className="w-[4ch] text-right">{Math.floor(progress * 100)}%</span>}
                </p>
                <p className="mt-4 leading-relaxed text-muted-foreground">
                  {turns.length ? "The conversation carries over." : "It downloads once; this browser keeps it."}
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
      <SettingsPanel
        vocab={vocab}
        locked={(busy && !failed) || !model}
        temp={temp}
        max={max}
        system={system}
        setTemp={setTemp}
        setMax={setMax}
        setSystem={setSystem}
      />
    </SidebarProvider>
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

// how the weights sit on the GPU; a change reloads the model. pre: the model's quantization method, if it was
// published in 4 bits: then that is the only choice
function Weights({
  model,
  quant,
  pre,
  disabled,
  className,
}: {
  model: string;
  quant: Quant;
  pre?: string;
  disabled: boolean;
  className?: string;
}) {
  return (
    <fieldset className={cn("flex min-w-0 flex-col gap-2", className)}>
      <legend className="mb-2 text-muted-foreground">Weights on the GPU</legend>
      <Segmented
        options={pre ? [4] : ([0, 8, 4] as Quant[])}
        value={pre ? 4 : quant}
        label={(q) => QUANTS[q]}
        onPick={(q) => go(model, q)}
        disabled={disabled}
      />
      {/* every note takes the space of the longest, so the panel, and the lattice above it, keep their height */}
      <Notes
        notes={{
          ...QUANT_NOTES,
          1: `Published in 4 bits (${pre?.toUpperCase() ?? "AWQ"}): its weights load as they are.`,
        }}
        value={pre ? 1 : quant}
      />
    </fieldset>
  );
}

// the note on the option picked; each takes the space of the longest
function Notes({ notes, value }: { notes: Record<number, string>; value: number }) {
  return (
    <div className="grid">
      {Object.entries(notes).map(([k, n]) => (
        <p key={k} className={cn("[grid-area:1/1] leading-relaxed text-muted-foreground", +k !== value && "invisible")}>
          {n}
        </p>
      ))}
    </div>
  );
}

// the next replies' settings: the button opens them in a side panel (shadcn's sidebar, on the right; a sheet on phones)
function Settings({ bar, temp, max, system }: { bar: boolean; temp: number; max: number; system: string }) {
  const { toggleSidebar } = useSidebar();
  return (
    <Action
      bar={bar}
      icon={<SlidersHorizontal />}
      label="Settings"
      tip="Settings"
      keys={keys(",")}
      aria-label={`Settings: temperature ${temp}, up to ${max} tokens${system.trim() ? ", a system prompt" : ""}`}
      onClick={toggleSidebar}
    />
  );
}

// One of the top bar's buttons. There, New chat (named) shows its name and shortcut and the rest only an icon, a
// tooltip naming what it does and its shortcut; in a phone's menu, each is its icon over its name.
function Action({
  bar,
  named,
  icon,
  label,
  tip,
  keys: k,
  ...props
}: ComponentProps<typeof Button> & {
  bar: boolean;
  named?: boolean;
  icon: ReactNode;
  label: string;
  tip: string;
  keys: Keys;
}) {
  const bare = bar && !named; // an icon alone
  const button = (
    <Button
      variant={bare ? "ghost" : "outline"}
      aria-keyshortcuts={k.aria}
      className={cn(ACTION, bare && "w-10 px-0 text-soft hover:text-foreground")}
      {...props}
    >
      {icon}
      <span className={cn(bare && "sr-only")}>{label}</span>
      {bar && named && (
        <Kbd aria-hidden className="ml-1 font-mono text-[11px]">
          {k.shown}
        </Kbd>
      )}
    </Button>
  );
  return bar ? (
    <Tooltip>
      <TooltipTrigger asChild>{button}</TooltipTrigger>
      <TooltipContent side="bottom" className="flex items-center gap-2 font-mono">
        {tip}
        <Kbd className="font-mono">{k.shown}</Kbd>
      </TooltipContent>
    </Tooltip>
  ) : (
    button
  );
}

function SettingsPanel({
  vocab,
  locked,
  temp,
  max,
  system,
  setTemp,
  setMax,
  setSystem,
}: {
  vocab: number;
  locked: boolean; // the vocabulary reloads the model: not mid-load, mid-reply, or with none
  temp: number;
  max: number;
  system: string;
  setTemp: (t: number) => void;
  setMax: (n: number) => void;
  setSystem: (s: string) => void;
}) {
  const { setOpen, setOpenMobile } = useSidebar();
  const t = String(temp);
  const ear = useEar(), // the mic's Whisper: picked here or in Speech to text, loaded on first use
    heard = ear?.model ?? speechModel(),
    at = heard.indexOf("/") + 1;
  return (
    <Sidebar side="right" className="font-mono text-xs">
      <SidebarHeader className="flex-row items-center justify-between pt-3 pr-3 pl-6">
        <h2 className="font-serif text-xl">Settings</h2>
        <Button
          variant="ghost"
          aria-label="Close settings"
          onClick={() => (setOpen(false), setOpenMobile(false))}
          className="size-11 text-muted-foreground"
        >
          <X className="size-4.5" />
        </Button>
      </SidebarHeader>
      <SidebarContent className="gap-7 px-6 pt-2 pb-6">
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
        <div className="flex flex-col gap-3">
          <span className="font-semibold">System prompt</span>
          <Textarea
            aria-label="System prompt"
            placeholder="Answer in one short paragraph."
            value={system}
            onChange={(e) => setSystem(e.target.value)}
            className="max-h-40 min-h-[calc(3lh+1rem)] resize-none rounded-lg bg-background text-xs leading-relaxed md:text-xs narrow:text-base dark:bg-background"
          />
          <p className="leading-relaxed text-muted-foreground">
            Goes before the conversation, to set how the model replies. Empty: the model's own default.
          </p>
        </div>
        {/* before the vocabulary, whose notes keep room for the longest: nothing then hangs under a gap */}
        <div className="flex flex-col gap-3">
          <span className="font-semibold">Speech to text</span>
          <ModelPicker
            speech
            model={heard}
            quant={0}
            onClear={() => (setTemp(TEMP), setMax(MAX), setSystem(""))}
            trigger={
              <Button
                variant="outline"
                aria-label={`Speech to text model: ${heard}`}
                className="h-11 justify-between gap-3 rounded-lg bg-background px-3 text-xs font-normal dark:bg-background"
              >
                <span className="truncate">
                  <span className="text-muted-foreground">{heard.slice(0, at)}</span>
                  {heard.slice(at)}
                </span>
                <ChevronsUpDown className="text-soft" />
              </Button>
            }
          />
          <p className="leading-relaxed text-muted-foreground">
            The message box&apos;s mic writes down what you say with it.{" "}
            {ear?.error
              ? `It couldn't load: ${ear.error}.`
              : ear?.w
                ? `${mb(ear.w.gpuBytes)} MB on your GPU.`
                : ear
                  ? ear.total
                    ? `Loading onto your GPU: ${mb(ear.got)} of ${mb(ear.total)} MB.`
                    : "Loading…"
                  : "It loads the first time you use the mic."}
          </p>
        </div>
        <fieldset className="flex min-w-0 flex-col gap-2">
          <legend className="mb-3 font-semibold">Tokens a reply may use</legend>
          <Segmented
            options={[0, VOCAB]}
            value={vocab}
            label={(v) => (v ? "Common" : "All")}
            onPick={(v) => {
              localStorage.setItem("ullm.vocab", v ? "common" : "all");
              dispatchEvent(new PopStateEvent("popstate")); // App boots it in place, as for go()
            }}
            disabled={locked}
          />
          <Notes notes={VOCAB_NOTES} value={vocab} />
        </fieldset>
      </SidebarContent>
    </Sidebar>
  );
}

// a reply's markdown, as the model wrote it. Always shown (a phone has no hover); its padding reaches past the line,
// a bigger target that takes no room
function CopyReply({ text }: { text: string }) {
  const [said, setSaid] = useState("");
  const say = (s: string) => (setSaid(s), setTimeout(() => setSaid(""), 1500));
  return (
    <button
      type="button"
      className="-mx-1.5 -my-2 inline-flex items-center gap-1 rounded-md px-1.5 py-2 hover:text-foreground"
      onClick={() =>
        navigator.clipboard.writeText(text).then(
          () => say("Copied"),
          () => say("Couldn't copy"),
        )
      }
    >
      {said === "Copied" ? <Check className="size-3" /> : <Copy className="size-3" />}
      {said || "Copy"}
    </button>
  );
}

function Credits({ className }: { className?: string }) {
  return (
    <p
      className={cn(
        "flex flex-wrap gap-x-5.5 text-soft [&_a]:inline-flex [&_a]:min-h-11 [&_a]:items-center [&_a]:gap-2 [&_a:hover]:text-foreground [&_svg]:size-4",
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

// Chat or Speech to text: a row in the top bar; on a phone, under the header
function Modes({ mode, onPick, className }: { mode: Mode; onPick: (m: Mode) => void; className?: string }) {
  return (
    <nav
      aria-label="Mode"
      className={cn(
        "flex gap-[3px] rounded-[11px] border p-[3px] narrow:auto-cols-fr narrow:grid-flow-col narrow:bg-card/75 narrow:backdrop-blur-md",
        className,
      )}
    >
      {MODES.map(([m, label, Icon]) => (
        <button
          key={m}
          type="button"
          aria-pressed={m === mode}
          onClick={() => m !== mode && onPick(m)}
          className={cn(
            "flex h-9 items-center justify-center gap-2 rounded-lg px-3 text-xs narrow:h-10 [&_svg]:size-4 narrow:[&_svg]:hidden",
            m === mode ? "bg-secondary text-foreground" : "text-muted-foreground hover:text-foreground",
          )}
        >
          <Icon aria-hidden />
          {label}
        </button>
      ))}
    </nav>
  );
}

// Speech to text's log: each transcript under what it's of; before any, what the mode does
function Transcripts({ heard }: { heard: Heard[] }) {
  if (!heard.length)
    return (
      <div className="pt-[12vh] font-serif narrow:pt-4">
        <p className="mb-5 max-w-[24ch] text-[30px] leading-[1.3] tracking-[-0.01em] narrow:text-2xl">
          Speak, or open a recording. It&apos;s written down on your GPU; the audio never leaves this tab.
        </p>
        <p className="max-w-[46ch] text-lg leading-[1.65] text-soft">
          Whisper works out the language, then writes in it. Up to 30 s a clip.
        </p>
        <Credits className="mt-8 hidden font-mono narrow:flex" />
      </div>
    );
  return heard.map((s, i) => (
    <div key={i} className="mt-7">
      <p className="mb-2 flex flex-wrap gap-x-3 text-[11px] text-muted-foreground">
        <span>
          {s.from} · {clock(Math.min(s.secs, 30))}
          {s.secs > 30 && ` of ${clock(s.secs)}`} · {langName(s.lang)} · written in {Math.round(s.ms)} ms
        </span>
        <CopyReply text={s.text} />
      </p>
      <p className={REPLY}>{s.text}</p>
    </div>
  ));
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
            {model
              ? "Save keeps the conversation, and what the model remembers of it, in a file of a few MB. Resume picks it up again."
              : "Choose a model to start. It downloads once; this browser keeps it."}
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
