import { createRoot } from "react-dom/client";
import { App } from "./App.tsx";
import { downloaded } from "./ModelPicker.tsx";
import "@fontsource-variable/literata/opsz.css";
import "@fontsource-variable/literata/opsz-italic.css";
import "@fontsource-variable/martian-mono/standard.css";
import "./globals.css";

// Phones: the app is pinned to the visual viewport (--vvh, --vvt), so it fits between iOS Safari's toolbars and above
// its keyboard, which shrinks only the visual viewport; while the keyboard is up the home-indicator inset is dropped
const vv = window.visualViewport;
if (vv) {
  const root = document.documentElement.style;
  const fit = () => {
    if (vv.scale > 1.01) return; // pinch zoom: leave the layout alone
    root.setProperty("--vvh", `${vv.height}px`);
    root.setProperty("--vvt", `${vv.offsetTop}px`);
    if (document.documentElement.clientHeight - vv.height > 120) root.setProperty("--safe-b", "0px");
    else root.removeProperty("--safe-b");
  };
  vv.addEventListener("resize", fit);
  vv.addEventListener("scroll", fit);
  fit();
}

// offline after one visit (sw.ts). Not under the dev server: it would cache Vite's modules
if (import.meta.env.PROD) navigator.serviceWorker?.register("/sw.js");

// a bare URL loads the model last loaded here, if this browser still has it at those weights (no download); else
// App opens the picker. Not in Speech to text (mode=listen): no chat model loads there
const last = JSON.parse(localStorage.getItem("ullm.last") ?? "null") as { model: string; quant: number } | null;
const p = new URLSearchParams(location.search);
if (last && !p.has("model") && p.get("mode") !== "listen") {
  const m = (await downloaded().catch(() => [])).find((d) => d.id === last.model && !d.why);
  if (m && (!m.at || m.at.includes(last.quant)))
    history.replaceState(null, "", `?model=${encodeURIComponent(last.model)}&quant=${last.quant}`);
}

// no StrictMode: it would boot the runtime twice in development
createRoot(document.getElementById("root")!).render(<App />);
