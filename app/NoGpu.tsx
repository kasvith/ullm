import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";

// Shown in place of the conversation when there's no WebGPU: a frown in the lattice's tiles, what's wrong, and how to
// fix it in this browser. Browser support as of late 2026: Chrome and Edge since 113 (Android 12+ from 121; on Linux
// only Intel from 144 and NVIDIA on Wayland from 147), Safari 26 on macOS/iOS/iPadOS 26, Firefox on Windows from 141
// and Apple silicon Macs from 145.

const FACE = [
  ".............",
  ".............",
  "...xx...xx...",
  "...xx...xx...",
  ".........t...",
  ".............",
  ".....xxx.....",
  "....x...x....",
  "...x.....x...",
];
const STEP = 16,
  TILE = 12;

function Frown() {
  return (
    <svg
      aria-hidden
      viewBox={`0 0 ${FACE[0]!.length * STEP - 4} ${FACE.length * STEP - 4}`}
      className="mb-8 w-[204px] text-soft narrow:mb-6 narrow:w-[168px]"
    >
      {FACE.flatMap((row, y) =>
        [...row].map((c, x) => (
          <rect
            key={`${x}.${y}`}
            x={x * STEP}
            y={y * STEP}
            width={TILE}
            height={TILE}
            rx={2}
            fill="currentColor"
            // empty tiles vary a little, like the lattice's; the tear drips now and then
            opacity={c === "x" ? 0.9 : c === "t" ? 0.5 : 0.05 + ((x * 7 + y * 13) % 5) * 0.02}
            className={c === "t" ? "motion-safe:animate-tear" : undefined}
          />
        )),
      )}
    </svg>
  );
}

// a setting's path or an address to paste: one tap or click selects all of it
const Path = ({ children }: { children: ReactNode }) => (
  <code className="rounded-[4px] bg-secondary px-1 py-px text-foreground select-all">{children}</code>
);

function tips(api: boolean): { lead: string; steps: ReactNode[] } {
  const ua = navigator.userAgent;
  const ios = /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1); // iPadOS says Mac
  const android = /Android/.test(ua),
    linux = /Linux/.test(ua) && !android && !/CrOS/.test(ua);
  const firefox = !ios && /Firefox\//.test(ua),
    chromium = !ios && !firefox && /Chrome\//.test(ua),
    safari = !ios && !firefox && !chromium && /Safari\//.test(ua);
  const name = /Edg\//.test(ua) ? "Edge" : /OPR\//.test(ua) ? "Opera" : "Chrome";
  const scheme = name === "Edge" ? "edge://" : name === "Opera" ? "opera://" : "chrome://";

  // the browser has WebGPU, but no GPU came with it
  if (api) {
    const lead = "This browser has WebGPU, but it found no GPU it's allowed to use.";
    if (chromium && linux)
      return {
        lead: `On Linux, ${name} turns WebGPU on only for some GPUs so far: Intel from Gen12, and NVIDIA's own driver on Wayland.`,
        steps: [
          <>
            For other GPUs, turn on <Path>{scheme}flags/#enable-unsafe-webgpu</Path> and{" "}
            <Path>{scheme}flags/#enable-vulkan</Path>, then relaunch {name}.
          </>,
          <>
            <Path>{scheme}gpu</Path> lists the GPUs WebGPU can see, under Dawn Info.
          </>,
        ],
      };
    if (chromium)
      return {
        lead,
        steps: [
          <>
            Turn on <b>Use graphics acceleration when available</b> in {name}'s settings, under System, then relaunch{" "}
            {name}.
          </>,
          <>
            <Path>{scheme}gpu</Path> shows what's blocked. If your GPU is on the blocklist,{" "}
            <Path>{scheme}flags/#enable-unsafe-webgpu</Path> turns WebGPU on anyway.
          </>,
        ],
      };
    if (firefox)
      return {
        lead,
        steps: [
          <>
            In Firefox's settings, under General › Performance, untick <b>Use recommended performance settings</b> and
            tick <b>Use hardware acceleration when available</b>. Then restart Firefox.
          </>,
          <>Update your graphics driver.</>,
        ],
      };
    return { lead, steps: [<>Quit and reopen the browser, and update your system.</>] };
  }

  if (ios)
    return {
      lead: "WebGPU comes with iOS 26 and iPadOS 26.",
      steps: [
        <>
          Update in <Path>Settings › General › Software Update</Path>. From then on Safari has it, and so does every
          other browser on iPhone and iPad.
        </>,
        <>
          On iOS 18, Safari can turn it on: <Path>Settings › Apps › Safari › Advanced › Feature Flags</Path>, then{" "}
          <b>WebGPU</b>.
        </>,
      ],
    };
  if (safari)
    return {
      lead: "Safari has WebGPU from macOS Tahoe 26.",
      steps: [
        <>
          Update in <Path>System Settings › General › Software Update</Path>.
        </>,
        <>
          On an older macOS, Safari 18 can turn it on: <Path>Develop › Feature Flags</Path>, then <b>WebGPU</b>. No
          Develop menu? Tick <b>Show features for web developers</b> in Safari's settings, under Advanced.
        </>,
        <>Or open this page in Chrome or Edge.</>,
      ],
    };
  if (firefox && (linux || android))
    return {
      lead: `Firefox doesn't have WebGPU on ${android ? "Android" : "Linux"} yet.`,
      steps: android
        ? [<>Chrome has it on Android 12 and later.</>]
        : [
            <>
              To try it anyway: open <Path>about:config</Path>, set <Path>dom.webgpu.enabled</Path> to true, and restart
              Firefox.
            </>,
            <>Or use Chrome, which has it for recent Intel and NVIDIA GPUs.</>,
          ],
    };
  if (firefox)
    return {
      lead: "Firefox has WebGPU on Windows from version 141, and on Macs with Apple silicon from 145.",
      steps: [
        <>Update Firefox: Help › About Firefox.</>,
        <>
          On an Intel Mac it isn't on yet: open <Path>about:config</Path>, set <Path>dom.webgpu.enabled</Path> to true,
          and restart Firefox. Or use Chrome or Safari.
        </>,
      ],
    };
  if (chromium && android)
    return {
      lead: "Chrome has WebGPU on Android 12 and later, on phones with Qualcomm or ARM GPUs.",
      steps: [
        <>Update Chrome from the Play Store, and Android in Settings › System.</>,
        <>
          For other GPUs, turn on <Path>chrome://flags/#enable-unsafe-webgpu</Path> and relaunch Chrome.
        </>,
      ],
    };
  if (chromium && linux)
    return {
      lead: `On Linux, ${name} has WebGPU for some GPUs so far: Intel from version 144, NVIDIA on Wayland from 147.`,
      steps: [
        <>
          For others, turn on <Path>{scheme}flags/#enable-unsafe-webgpu</Path> and{" "}
          <Path>{scheme}flags/#enable-vulkan</Path>, then relaunch {name}.
        </>,
      ],
    };
  if (chromium)
    return {
      lead: `${name} has had WebGPU since version 113.`,
      steps: [<>Update {name} from its About page, under Help.</>],
    };
  return {
    lead: "This browser doesn't have WebGPU.",
    steps: [
      <>Open this page in a recent Chrome or Edge, in Safari 26, or in Firefox on Windows or an Apple silicon Mac.</>,
    ],
  };
}

export function NoGpu({ api }: { api: boolean }) {
  const { lead, steps } = tips(api);
  return (
    <div className="pt-[10vh] narrow:pt-4">
      <Frown />
      <p className="mb-4 max-w-[24ch] font-serif text-[30px] leading-[1.3] tracking-[-0.01em] narrow:text-2xl">
        {api ? "WebGPU found no GPU to run on." : "No WebGPU here, so nothing to run on."}
      </p>
      <p className="mb-6 max-w-[46ch] font-serif text-lg leading-[1.65] text-soft">
        ullm runs the model on your GPU through WebGPU, with no slower fallback. {lead}
      </p>
      {/* steps to try, in no particular order: the lattice's tile as the marker */}
      <ul className="mb-7 flex max-w-[60ch] flex-col gap-3 text-[13px] leading-relaxed text-soft">
        {steps.map((s, i) => (
          <li
            key={i}
            className="relative pl-5 before:absolute before:top-[0.6em] before:left-0 before:size-2 before:rounded-[2px] before:bg-muted-foreground/50"
          >
            {s}
          </li>
        ))}
      </ul>
      <Button variant="outline" onClick={() => location.reload()} className="h-10 rounded-[9px] px-4 text-xs">
        Try again
      </Button>
    </div>
  );
}
