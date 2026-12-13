/*
 * ML Atlas's service worker: keeps a copy of the site and of Python (Pyodide and NumPy) once they
 * have been used (packages from Pyodide's CDN included), so lessons open and exercises run without a connection.
 * Built files have content hashes in their names, so they never change and are served from the copy;
 * the page itself is fetched fresh when online, so a new version shows up on the next visit.
 */
const VERSION = "v1";
const SITE = `ml-atlas-site-${VERSION}`;
const PYTHON = `ml-atlas-python-${VERSION}`;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith("ml-atlas-") && k !== SITE && k !== PYTHON).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

async function cacheFirst(req, name) {
  const cache = await caches.open(name);
  const hit = await cache.match(req, { ignoreSearch: true });
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok && (res.type === "basic" || res.type === "cors")) await cache.put(req, res.clone()).catch(() => {});
  return res;
}

async function networkFirst(req) {
  const cache = await caches.open(SITE);
  try {
    const res = await fetch(req);
    if (res.ok && res.type === "basic") await cache.put(req, res.clone()).catch(() => {});
    return res;
  } catch {
    return (await cache.match(req, { ignoreSearch: true })) ?? (await cache.match(new URL("./", self.registration.scope).href)) ?? Response.error();
  }
}

self.addEventListener("fetch", (e) => {
  const req = e.request;
  const url = new URL(req.url);
  if (req.method !== "GET") return;
  const path = url.pathname;
  // NumPy and the other Python packages come from Pyodide's CDN on the web
  if (url.hostname === "cdn.jsdelivr.net" && path.startsWith("/pyodide/")) return e.respondWith(cacheFirst(req, PYTHON));
  if (url.origin !== self.location.origin) return;
  if (path.includes("/pyodide/")) e.respondWith(cacheFirst(req, PYTHON));
  else if (path.includes("/assets/") || /\.(woff2?|svg|png|ico|webmanifest)$/.test(path)) e.respondWith(cacheFirst(req, SITE));
  else e.respondWith(networkFirst(req));
});
