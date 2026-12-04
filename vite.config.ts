import { cloudflare } from "@cloudflare/vite-plugin";
import babel from "@rolldown/plugin-babel";
import tailwindcss from "@tailwindcss/vite";
import react, { reactCompilerPreset } from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { ullm } from "./vite.plugin.ts";

// The app: index.html (app/). The build is the Cloudflare Worker's assets (wrangler.jsonc). The Cloudflare plugin is
// build only: dev serves the app itself, and miniflare doesn't run under `bun --bun`.
export default defineConfig(({ command }) => ({
  plugins: [
    ullm(),
    react(),
    babel({ presets: [reactCompilerPreset()] }),
    tailwindcss(),
    command === "build" && cloudflare(),
  ],
  resolve: { alias: { "@": `${import.meta.dirname}/app` } },
  server: {
    host: "127.0.0.1", // WebGPU needs a secure context: localhost is one
    port: 8080,
    strictPort: true,
    watch: { ignored: ["**/models/**", "**/runtime/target/**", `${import.meta.dirname}/.claude/**`] }, // agents' worktrees (this checkout's own, not the one it may be)
  },
  build: { target: "esnext" },
}));
