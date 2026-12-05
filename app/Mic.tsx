// Speech to text. One Whisper runtime for the page, beside the chat model's, kept for the next time: the mic in the
// message box and the Speech to text mode share it. Which Whisper: the model picker's, in that mode (localStorage).
// Mic records from the microphone (up to 30 s, what Whisper hears at once) while Whisper loads, then transcribes there.
import { LoaderCircle, Mic as MicIcon, Square } from "lucide-react";
import { useRef, useState, useSyncExternalStore } from "react";
import { boot, type Runtime } from "../host/host.ts";
import { Button } from "@/components/ui/button";
import { cn } from "cn";

const SOT = "<|startoftranscript|>";
export const speechModel = () => localStorage.getItem("ullm-speech") ?? "openai/whisper-tiny";
export const setSpeechModel = (id: string) => localStorage.setItem("ullm-speech", id);

// the runtime as it loads: got of total bytes, then w and how long it took (ms); error if it failed
export type Ear = { model: string; got: number; total: number; w?: Runtime; ms?: number; error?: string };
let ear: (Ear & { rt: Promise<Runtime> }) | undefined, shown: Ear | undefined; // what useEar() renders: a new object on each change
const subs = new Set<() => void>();
const changed = () => {
  shown = ear && { ...ear };
  for (const f of subs) f();
};
export const useEar = () =>
  useSyncExternalStore(
    (f) => (subs.add(f), () => subs.delete(f)),
    () => shown,
  );

// the speech model, loading it (or another, picked since) if it isn't
export function hear(): Promise<Runtime> {
  const model = speechModel();
  if (ear?.model === model && !ear.error) return ear.rt;
  void ear?.rt.then(
    (w) => w.device.destroy(),
    () => {},
  );
  const t0 = performance.now(),
    e = { model, got: 0, total: 0 } as Ear & { rt: Promise<Runtime> };
  e.rt = boot({
    model,
    hf: import.meta.env.DEV ? "/hf" : undefined,
    onProgress: (_, got, total) => {
      if (ear !== e || (e.total === total && got - e.got < 1e6)) return; // a render per MB
      Object.assign(e, { got, total });
      changed();
    },
  });
  e.rt.then(
    (w) => ear === e && (Object.assign(e, { w, ms: performance.now() - t0 }), changed()),
    (err: Error) => ear === e && ((e.error = err.message), changed()),
  );
  ear = e;
  changed();
  return e.rt;
}

// what was said: the text, its language (Whisper's code), how long the audio was and how long writing it took
export type Said = { text: string; lang: string; secs: number; ms: number };
export async function write(pcm: Float32Array): Promise<Said> {
  const w = await hear(),
    t0 = performance.now();
  w.listen(pcm.subarray(0, 30 * 16000));
  // the language: what Whisper says next after SOT (a language token, as <|en|>), then the transcript in it
  let lang = "";
  for await (const s of w.generate(SOT, { max: 1 })) lang = s;
  if (!/^<\|[a-z]{2,3}\|>$/.test(lang)) lang = "<|en|>";
  let text = "";
  for await (const s of w.generate(`${SOT}${lang}<|transcribe|><|notimestamps|>`, { max: 224 })) text += s;
  return { text: text.trim(), lang: lang.slice(2, -2), secs: pcm.length / 16000, ms: performance.now() - t0 };
}

// audio of any kind the browser decodes, as Whisper's 16 kHz mono
export async function pcmOf(blob: Blob) {
  const ctx = new AudioContext({ sampleRate: 16000 });
  try {
    return (await ctx.decodeAudioData(await blob.arrayBuffer())).getChannelData(0);
  } finally {
    void ctx.close();
  }
}

export function Mic({
  disabled,
  onText,
  onError,
  className,
  big,
}: {
  disabled?: boolean;
  onText: (said: Said) => void;
  onError: (message: string) => void;
  className?: string;
  big?: boolean; // Speech to text's record button
}) {
  const [state, setState] = useState<"" | "rec" | "hear">("");
  const [note, setNote] = useState(""); // beside the button: how long it's recorded, then what's happening
  const rec = useRef<MediaRecorder>(null);

  async function click() {
    if (rec.current) return rec.current.stop();
    let stream: MediaStream | undefined, tick: ReturnType<typeof setInterval> | undefined;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const r = (rec.current = new MediaRecorder(stream)),
        parts: Blob[] = [],
        stopped = new Promise((ok) => (r.onstop = ok));
      r.ondataavailable = (e) => parts.push(e.data);
      r.start();
      setState("rec");
      const model = speechModel(),
        name = model.slice(model.indexOf("/") + 1),
        t0 = Date.now();
      let ready = false;
      hear().then(
        () => (ready = true),
        () => {},
      );
      tick = setInterval(() => {
        const s = Math.floor((Date.now() - t0) / 1000);
        setNote(
          r.state === "recording"
            ? `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`
            : !ready && shown?.total
              ? `Loading ${name} ${Math.floor((100 * shown.got) / shown.total)}%`
              : `Writing it down (${name})`,
        );
      }, 250);
      const cap = setTimeout(() => r.stop(), 30_000);
      await stopped;
      clearTimeout(cap);
      for (const t of stream.getTracks()) t.stop();
      setState("hear");
      const said = await write(await pcmOf(new Blob(parts)));
      if (said.text) onText(said);
    } catch (e) {
      onError(`Speech: ${(e as Error).message}`);
    } finally {
      clearInterval(tick);
      for (const t of stream?.getTracks() ?? []) t.stop();
      rec.current = null;
      setState("");
      setNote("");
    }
  }

  const label = {
    "": big ? "Record" : `Speak a message (${speechModel()})`,
    rec: "Stop, and write it down",
    hear: "Writing it down",
  }[state];
  return (
    <>
      <Button
        type="button"
        variant={big ? "default" : "ghost"}
        onClick={click}
        disabled={disabled || state === "hear"}
        aria-label={label}
        title={label}
        aria-pressed={state === "rec"}
        className={cn(
          big ? "size-14 flex-none rounded-full [&_svg]:size-6" : "size-11 rounded-[10px]",
          state === "rec" && (big ? "bg-meter hover:bg-meter" : "text-meter hover:text-meter"),
          className,
        )}
      >
        {state === "rec" ? (
          <Square className="size-4 animate-pulse fill-current" />
        ) : state === "hear" ? (
          <LoaderCircle className="size-5 animate-spin" />
        ) : (
          <MicIcon className="size-5" />
        )}
      </Button>
      {note && (
        <span className="text-xs text-muted-foreground tabular-nums narrow:hidden" aria-live="polite">
          {note}
        </span>
      )}
    </>
  );
}
