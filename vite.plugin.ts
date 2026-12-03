// ullm's dev endpoints, served next to Vite's own:
//  /ullm.wasm        rebuilds the runtime (runtime/) first; cargo no-ops when nothing changed
//  /hf/<org>/<repo>/resolve/<main or a commit>/<file>   HF mirror: served from models/hf/, fetched + saved on first use
//  /hf/downloaded.json   repos the mirror has all the weights of (the model picker lists them first)
//  /check/refs.json   the reference files the check page compares against
//  /check             -> /check/ (the check page)
// `vite build` emits ullm.wasm next to the app, and sw.js (app/sw.ts).
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream, createWriteStream, existsSync, statSync } from "node:fs";
import { mkdir, readdir, readFile, rename, writeFile } from "node:fs/promises";
import type { ServerResponse } from "node:http";
import { dirname } from "node:path";
import { Readable } from "node:stream";
import type { ReadableStream as NodeStream } from "node:stream/web"; // fetch bodies are these; the DOM typings just spell them differently
import { pipeline } from "node:stream/promises";
import { type Plugin, transformWithOxc } from "vite";

const root = import.meta.dirname;
const wasm = `${root}/runtime/target/wasm32-unknown-unknown/release/ullm.wasm`;

// null when the build succeeded, else cargo's errors
function cargo() {
  const b = spawnSync("cargo", ["build", "--release", "--target", "wasm32-unknown-unknown"], {
    cwd: `${root}/runtime`,
    encoding: "utf8",
  });
  return b.status === 0 ? null : b.stderr || String(b.error);
}

function send(res: ServerResponse, status: number, body: string, type = "text/plain") {
  res.writeHead(status, { "content-type": type }).end(body);
}

async function file(res: ServerResponse, path: string, headers = {}) {
  res.writeHead(200, { "content-length": statSync(path).size, ...headers });
  await pipeline(createReadStream(path), res);
}

// main's commit, per repo, as HF says it (a HEAD, no download)
const commits: Record<string, Promise<string | null>> = {};
function commit(repo: string) {
  return (commits[repo] ??= fetch(`https://huggingface.co/${repo}/resolve/main/config.json`, { method: "HEAD" }).then(
    (r) => r.headers.get("x-repo-commit"),
    () => null,
  ));
}

// ponytail: one copy of each file, whatever commit it came from, served for any commit and said to be main's current
// one (so snapshots pin a commit, and resume from the same files); a copy per commit if dev ever needs two
async function hf(path: string, res: ServerResponse) {
  const m = path.match(/^\/hf\/([\w.-]+\/[\w.-]+)\/resolve\/(main|[0-9a-f]{40})\/([\w.-]+(?:\/[\w.-]+)*)$/);
  if (!m || path.includes("..")) return send(res, 400, "bad path");
  const [, repo, rev, name] = m;
  // config.json says which commit it is from, as on HF
  const sha = name === "config.json" && (rev === "main" ? await commit(repo!) : rev);
  const tag = sha ? { "x-repo-commit": sha } : {};
  const local = `${root}/models/hf/${repo}/${name}`;
  if (existsSync(local)) return file(res, local, tag);
  if (existsSync(`${local}.404`)) return send(res, 404, "not found"); // optional files most repos lack
  const up = await fetch(`https://huggingface.co/${repo}/resolve/${rev}/${name}`);
  await mkdir(dirname(local), { recursive: true });
  if (up.status === 404) return (await writeFile(`${local}.404`, ""), send(res, 404, "not found"));
  if (!up.ok || !up.body) return send(res, up.status, await up.text());
  // ponytail: two concurrent first-time requests for one file both write .part; single-user dev server
  const [save, client] = up.body.tee();
  pipeline(Readable.fromWeb(save as unknown as NodeStream), createWriteStream(`${local}.part`))
    .then(() => rename(`${local}.part`, local))
    .catch((e) => console.error(`hf: ${repo}/${name}: ${e}`));
  const n = up.headers.get("content-length");
  res.writeHead(200, { ...(n && { "content-length": n }), ...tag });
  await pipeline(Readable.fromWeb(client as unknown as NodeStream), res).catch(() => {}); // the page stops reading once it has the tensors it needs
}

async function downloaded() {
  const mirror = `${root}/models/hf`,
    repos = [];
  for (const org of await readdir(mirror).catch(() => []))
    for (const name of await readdir(`${mirror}/${org}`).catch(() => [])) {
      const dir = `${mirror}/${org}/${name}`,
        json = (f: string) => readFile(`${dir}/${f}`, "utf8").then(JSON.parse, () => null);
      const [config, index] = await Promise.all([json("config.json"), json("model.safetensors.index.json")]);
      const shards: string[] = index
        ? [...new Set(Object.values(index.weight_map as Record<string, string>))]
        : ["model.safetensors"];
      if (!config || !shards.every((s) => existsSync(`${dir}/${s}`))) continue; // not a model, or still downloading
      const gb = shards.reduce((a, s) => a + statSync(`${dir}/${s}`).size, 0) / 1e9;
      repos.push({
        id: `${org}/${name}`,
        gb,
        config: { model_type: config.model_type, architectures: config.architectures },
      });
    }
  return repos;
}

export function ullm(): Plugin {
  return {
    name: "ullm",
    configureServer(server) {
      // oxlint-disable-next-line oxc/no-async-endpoint-handlers -- every await is inside the try below
      server.middlewares.use(async (req, res, next) => {
        const url = new URL(req.url!, "http://localhost"),
          path = url.pathname;
        try {
          if (path === "/check") return res.writeHead(302, { location: `/check/${url.search}` }).end();
          if (path === "/check/refs.json")
            return send(
              res,
              200,
              JSON.stringify((await readdir(`${root}/check/refs`)).filter((f) => f.endsWith(".json"))),
              "application/json",
            );
          if (path === "/hf/downloaded.json")
            return send(res, 200, JSON.stringify(await downloaded()), "application/json");
          if (path.startsWith("/hf/")) return await hf(path, res);
          if (path === "/ullm.wasm") {
            const err = cargo();
            return err
              ? (console.error(err), send(res, 500, err))
              : await file(res, wasm, { "content-type": "application/wasm" });
          }
        } catch (e) {
          return res.headersSent ? res.destroy() : send(res, 500, String(e));
        }
        next();
      });
    },
    generateBundle: {
      order: "post", // after index.html is in the bundle
      async handler(_, bundle) {
        const err = cargo();
        if (err) this.error(err);
        const bin = await readFile(wasm);
        this.emitFile({ type: "asset", fileName: "ullm.wasm", source: bin });
        // the service worker: precaches the app (index.html, assets/, ullm.wasm, the favicon) in a cache named for it
        const app = Object.values(bundle).filter(
          (f) => f.fileName === "index.html" || f.fileName.startsWith("assets/"),
        );
        const hash = createHash("sha256").update(bin);
        for (const f of app) hash.update(f.type === "chunk" ? f.code : f.source);
        const files = [
          ...app.map((f) => (f.fileName === "index.html" ? "/" : `/${f.fileName}`)),
          "/ullm.wasm",
          "/favicon.svg",
        ];
        const sw = await transformWithOxc(await readFile(`${root}/app/sw.ts`, "utf8"), "sw.ts");
        this.emitFile({
          type: "asset",
          fileName: "sw.js",
          source: `const FILES = ${JSON.stringify(files)}, CACHE = "ullm-app-${hash.digest("hex").slice(0, 16)}";\n${sw.code}`,
        });
      },
    },
  };
}
