// Mic: speech to text, into the message box. It records from the microphone (up to 30 s, what Whisper hears at once)
// while Whisper loads onto the GPU, a runtime of its own beside the chat model's, kept for the next time; then
// transcribes there, and hands the text to onText. Which Whisper: the model picker's Speech to text list sets it.
import { LoaderCircle, Mic as MicIcon, Square } from "lucide-react";
import { useRef, useState } from "react";
import { boot, type Runtime } from "../host/host.ts";
import { Button } from "@/components/ui/button";
import { cn } from "cn";

const SOT = "<|startoftranscript|>";
export const speechModel = () => localStorage.getItem("ullm-speech") ?? "openai/whisper-tiny";
export const setSpeechModel = (id: string) => localStorage.setItem("ullm-speech", id);
let ear: { model: string; rt: Promise<Runtime> } | undefined;

export function Mic({
  disabled,
  onText,
  onError,
  className,
}: {
  disabled?: boolean;
  onText: (text: string) => void;
  onError: (message: string) => void;
  className?: string;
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
        name = model.slice(model.indexOf("/") + 1);
      let got = "";
      if (ear?.model !== model) {
        void ear?.rt.then(
          (w) => w.device.destroy(),
          () => {},
        ); // another Whisper was picked
        const rt = boot({
          model,
          hf: import.meta.env.DEV ? "/hf" : undefined,
          onProgress: (_, done, total) => (got = total ? ` ${Math.floor((100 * done) / total)}%` : ""),
        });
        rt.then(
          () => (got = ""),
          () => (ear = undefined),
        ); // the next try loads again
        ear = { model, rt };
      }
      const loading = ear.rt,
        t0 = Date.now();
      tick = setInterval(() => {
        const s = Math.floor((Date.now() - t0) / 1000);
        setNote(
          r.state === "recording"
            ? `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`
            : got && `Loading ${name}${got}`,
        );
      }, 250);
      const cap = setTimeout(() => r.stop(), 30_000);
      await stopped;
      clearTimeout(cap);
      for (const t of stream.getTracks()) t.stop();
      setState("hear");
      const ctx = new AudioContext({ sampleRate: 16000 }), // decodes it resampled to Whisper's 16 kHz
        pcm = (await ctx.decodeAudioData(await new Blob(parts).arrayBuffer())).getChannelData(0);
      void ctx.close();
      const w = await loading;
      clearInterval(tick);
      setNote(`Writing it down (${name})`);
      w.listen(pcm.subarray(0, 30 * 16000));
      // the language: what Whisper says next after SOT (a language token, as <|en|>), then the transcript in it
      let lang = "";
      for await (const s of w.generate(SOT, { max: 1 })) lang = s;
      let text = "";
      const prompt = `${SOT}${/^<\|[a-z]{2,3}\|>$/.test(lang) ? lang : "<|en|>"}<|transcribe|><|notimestamps|>`;
      for await (const s of w.generate(prompt, { max: 224 })) text += s;
      if (text.trim()) onText(text.trim());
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

  const label = { "": `Speak a message (${speechModel()})`, rec: "Stop, and write it down", hear: "Writing it down" }[
    state
  ];
  return (
    <>
      <Button
        type="button"
        variant="ghost"
        onClick={click}
        disabled={disabled || state === "hear"}
        aria-label={label}
        title={label}
        aria-pressed={state === "rec"}
        className={cn("size-11 rounded-[10px]", state === "rec" && "text-meter hover:text-meter", className)}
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
