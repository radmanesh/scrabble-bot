// Browser storage: the games live here, in IndexedDB, and the server keeps nothing. Every page
// and action is wrapped in a POST to /_state carrying the games it needs; the reply is the page
// (or redirect) plus whatever changed, which is saved before the page is shown.
"use strict";
importScripts("/static/store.js");

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

const PUBLIC = /^\/(static\/|api\/|docs|openapi\.json|favicon\.ico|sw\.js|_state)/;

// One change at a time, so two tabs cannot overwrite each other's saves.
let queue = Promise.resolve();
function inTurn(work) {
  const result = queue.then(work);
  queue = result.catch(() => {});
  return result;
}

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin || PUBLIC.test(url.pathname)) return;
  if (request.method !== "GET" && request.method !== "POST") return;

  const picture = url.pathname.match(/^\/game\/([^/]+)\/picture\/([^/]+)$/);
  if (request.method === "GET" && picture) {
    event.respondWith(storedPicture(picture[1], picture[2]));
    return;
  }
  const run = () => forward(request, url).catch(failed);
  const changes = request.method === "POST" || request.mode === "navigate";
  event.respondWith(changes ? inTurn(run) : run());
});

async function storedPicture(gameId, pictureId) {
  const found = await wwfStore.picture(gameId, pictureId);
  if (!found) return new Response("Picture not found", { status: 404 });
  return new Response(found.data, { headers: { "Content-Type": found.type } });
}

async function forward(request, url) {
  const form = new FormData();
  form.append("method", request.method);
  form.append("url", url.pathname + url.search);
  if (request.method === "POST") {
    // some phones leave the multipart boundary out of the header: the server finds it in the body
    form.append("content_type", request.headers.get("content-type") || "");
    form.append("body", new Blob([await request.arrayBuffer()]), "body");
  }

  // a game's own pages need only that game; the home and settings pages need them all
  const match = url.pathname.match(/^\/game\/([^/]+)(\/.*)?$/);
  let games = [];
  if (match) {
    const game = await wwfStore.game(match[1]);
    if (game) games = [game];
  } else if (url.pathname !== "/upload" && url.pathname !== "/new") {
    games = await wwfStore.games();
  }
  form.append("games", new Blob([JSON.stringify(games)]), "games.json");

  // the picture itself is sent only to the pages that read its pixels
  const reads = url.pathname.match(/^\/game\/([^/]+)\/picture\/([^/]+)\/(view|board\.png|square\/)/);
  if (reads) {
    const found = await wwfStore.picture(reads[1], reads[2]);
    if (found) form.append("pictures", new Blob([found.data], { type: found.type }), reads[1] + "/" + reads[2]);
  }

  const reply = await fetch("/_state", {
    method: "POST", body: form, headers: { "X-WWF-State": "1" }, credentials: "same-origin",
  });
  if (!reply.ok) {
    const said = (await reply.text().catch(() => "")).slice(0, 160).replace(/\s+/g, " ");
    return failed(new Error(reply.status === 413
      ? "That was too large to send. Try a smaller picture."
      : "The server could not do that (" + reply.status + ")" + (said ? ": " + said : "") + "."));
  }
  const result = await reply.json();
  await wwfStore.apply({
    games: result.games,
    deleted: result.deleted,
    pictures: result.pictures.map((p) => ({
      key: p.game + "/" + p.id, type: p.content_type,
      data: wwfStore.fromBase64(p.data),
    })),
  });
  if (result.location) {
    return Response.redirect(new URL(result.location, self.location.origin).href, result.status);
  }
  return new Response(wwfStore.fromBase64(result.body), {
    status: result.status,
    headers: result.content_type ? { "Content-Type": result.content_type } : {},
  });
}

function failed(error) {
  const text = String((error && error.message) || error).replace(/[&<>]/g, "");
  return new Response(
    '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">' +
    "<title>WWF Solver</title><body><div class=\"notice error\">" + text +
    '</div><p>Nothing was changed. <a href="">Try again</a> or <a href="/">go to your games</a>.</p>',
    { status: 502, headers: { "Content-Type": "text/html; charset=utf-8" } });
}
