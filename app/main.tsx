import { createRoot } from "react-dom/client";
import { App } from "./App.tsx";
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

// no StrictMode: it would boot the runtime twice in development
createRoot(document.getElementById("root")!).render(<App />);
