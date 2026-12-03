import babel from "@rolldown/plugin-babel";
import tailwindcss from "@tailwindcss/vite";
import react, { reactCompilerPreset } from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { unllm } from "./vite.plugin.ts";

// pages: / (index.html, the chat app in app/) and /check/ (check/index.html)
export default defineConfig({
  plugins: [react(), babel({ presets: [reactCompilerPreset()] }), tailwindcss(), unllm()],
  resolve: { alias: { "@": `${import.meta.dirname}/app` } },
  server: {
    host: "127.0.0.1", // WebGPU needs a secure context: localhost is one
    port: 8080,
    strictPort: true,
    watch: { ignored: ["**/models/**", "**/runtime/target/**"] },
  },
  build: { target: "esnext", rollupOptions: { input: { app: "index.html", check: "check/index.html" } } },
});
