// The service worker, production builds only (main.tsx registers it): the app loads offline after one visit. The build
// (vite.plugin.ts) puts FILES, the app's files, and CACHE, a cache named for that build, in front of this.
// Hashed files (/assets/) come from the cache; the rest (pages, ullm.wasm) from the network while there is one, so a
// deploy shows up on the next load. Other origins pass through: host.ts keeps huggingface.co's model files itself.
declare const FILES: string[], CACHE: string;
declare const self: typeof globalThis & { skipWaiting(): Promise<void> }; // a ServiceWorkerGlobalScope
type Ev = Event & { waitUntil(p: Promise<unknown>): void };
type Fetch = Ev & { request: Request; respondWith(r: Promise<Response>): void };

addEventListener("install", (e) => {
  (e as Ev).waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)));
  self.skipWaiting(); // open tabs switch to this build's cache; their next load is network-first anyway
});

addEventListener("activate", (e) =>
  (e as Ev).waitUntil(
    caches
      .keys()
      .then((ks) => Promise.all(ks.map((k) => k.startsWith("ullm-app-") && k !== CACHE && caches.delete(k)))),
  ),
);

addEventListener("fetch", (ev) => {
  const e = ev as Fetch,
    r = e.request,
    url = new URL(r.url);
  if (r.method !== "GET" || url.origin !== location.origin) return;
  // any page is the app. ignoreVary: a `Vary: Origin` response stored here wouldn't match a module script's request
  const cached = () => caches.match(r.mode === "navigate" ? "/" : r, { cacheName: CACHE, ignoreVary: true });
  e.respondWith(
    url.pathname.startsWith("/assets/")
      ? cached().then((c) => c ?? fetch(r))
      : fetch(r).catch(() => cached().then((c) => c ?? Response.error())),
  );
});
