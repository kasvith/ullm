import { createRoot } from "react-dom/client";
import { App } from "./App.tsx";
import "@fontsource-variable/literata/opsz.css";
import "@fontsource-variable/martian-mono/standard.css";
import "./globals.css";

// no StrictMode: it would boot the runtime twice in development
createRoot(document.getElementById("root")!).render(<App />);
