"""Games kept in each user's browser, for a hosted deploy where the server keeps nothing.

The browser holds the games and pictures in IndexedDB. Its service worker (static/sw.js) wraps
every page and action in a POST to /_state carrying the games it needs. Here they are loaded into
a store that lasts for that one request, the ordinary route runs against it, and the response goes
back with the games that changed. The routes and pages are the same as with games on disk.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import logging
from typing import Any
from urllib.parse import unquote, urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.datastructures import UploadFile
from starlette.types import Message, Scope

from wwf.api.app import SERVICES_SCOPE_KEY, WEB_DIR
from wwf.api.games import GameStore
from wwf.api.routes_web import templates
from wwf.api.services import Services

log = logging.getLogger("wwf.api")

STATE_PATH = "/_state"
STATE_HEADER = "x-wwf-state"  # a custom header, so other sites' forms cannot post here
# served as they are, to anyone: they involve no games
PUBLIC_PATHS = ("/static/", "/api/", "/docs", "/openapi.json", "/favicon.ico", "/sw.js")


def install(app: FastAPI, svc: Services) -> None:
    @app.get("/sw.js", include_in_schema=False)
    def service_worker() -> Response:
        # served from the root so that it controls every page
        return FileResponse(
            WEB_DIR / "static" / "sw.js",
            media_type="text/javascript",
            headers={"Cache-Control": "no-cache"},
        )

    @app.post(STATE_PATH, include_in_schema=False)
    async def state(request: Request) -> Response:
        return await handle(app, svc, request)

    @app.middleware("http")
    async def need_games(request: Request, call_next: Any) -> Response:
        path = request.url.path
        if (
            SERVICES_SCOPE_KEY in request.scope
            or path == STATE_PATH
            or path.startswith(PUBLIC_PATHS)
        ):
            response: Response = await call_next(request)
            return response
        # a page asked for without its games: a first visit, or a hard reload
        if request.method == "GET":
            return templates.TemplateResponse(request, "bootstrap.html")
        return PlainTextResponse("Reload the page and try again.", status_code=409)


async def handle(app: FastAPI, svc: Services, request: Request) -> Response:
    """Run one wrapped request against the games it brought."""
    if request.headers.get(STATE_HEADER) != "1":
        return PlainTextResponse("not allowed", status_code=403)
    form = await request.form()
    method = str(form.get("method", "GET"))
    url = str(form.get("url", ""))
    target = urlsplit(url)
    if method not in ("GET", "POST") or not url.startswith("/") or target.netloc:
        return PlainTextResponse("bad request", status_code=400)
    if target.path == STATE_PATH:
        return PlainTextResponse("bad request", status_code=400)

    store = GameStore(None)
    games_part, body_part = form.get("games"), form.get("body")
    raw_games = json.loads(await games_part.read()) if isinstance(games_part, UploadFile) else []
    unreadable = []
    for raw in raw_games:
        try:
            store.restore(raw)
        except Exception:
            log.exception("skipping unreadable game from a browser")
            unreadable.append(raw.get("id") if isinstance(raw, dict) else None)
    for part in form.getlist("pictures"):
        if isinstance(part, UploadFile) and part.filename:
            game_id, _, picture_id = part.filename.partition("/")
            store.put_picture_bytes(game_id, picture_id, await part.read())
    body = await body_part.read() if isinstance(body_part, UploadFile) else b""

    before = store.snapshot()
    had_pictures = set(store.memory_pictures())
    scoped = copy.copy(svc)  # shares the solvers, word lists and reader
    scoped.games = store
    content_type = with_boundary(str(form.get("content_type", "")), body) if body else ""
    status, headers, content = await dispatch(app, request, scoped, method, url, content_type, body)
    after = store.snapshot()
    if status == 422 and content.startswith(b"{"):
        # a refused form: say what arrived, so a phone that sends something odd can be diagnosed
        try:
            said = json.loads(content)
            said["received"] = {
                "content_type": content_type,
                "bytes": len(body),
                "starts": body[:60].decode("latin-1"),
            }
            content = json.dumps(said).encode()
        except ValueError:
            pass

    def header(name: bytes) -> str | None:
        return next((v.decode("latin-1") for k, v in headers if k.lower() == name), None)

    pictures = []
    for (game_id, picture_id), data in store.memory_pictures().items():
        game = store.get(game_id)
        pic = game.picture(picture_id) if game else None
        if pic is not None and (game_id, picture_id) not in had_pictures:
            pictures.append(
                {
                    "game": game_id,
                    "id": picture_id,
                    "content_type": pic.content_type,
                    "data": base64.b64encode(data).decode(),
                }
            )
    response = JSONResponse(
        {
            "status": status,
            "content_type": header(b"content-type"),
            "location": header(b"location"),
            "body": base64.b64encode(content).decode(),
            "games": {gid: g for gid, g in after.items() if before.get(gid) != g},
            "deleted": [gid for gid in before if gid not in after],
            "pictures": pictures,
        },
        headers={"Cache-Control": "no-store"},
    )
    for name, value in headers:
        if name.lower() == b"set-cookie":  # the settings cookie
            response.headers.append("set-cookie", value.decode("latin-1"))
    return response


def with_boundary(content_type: str, body: bytes) -> str:
    """The body's content type, with the multipart boundary put back when it went missing.

    Some phones' service workers hand over a FormData request without its Content-Type, or with
    no boundary in it, and the form can't be read without that. The boundary is the first line
    of the body, so it can be recovered from there."""
    kind = content_type.split(";")[0].strip().lower()
    if "boundary=" in content_type.lower() or kind not in ("", "multipart/form-data"):
        return content_type
    first = body[:200].split(b"\r\n", 1)[0]
    if first.startswith(b"--") and len(first) > 2 and body[len(first) : len(first) + 2] == b"\r\n":
        return "multipart/form-data; boundary=" + first[2:].decode("latin-1")
    return content_type


async def dispatch(
    app: FastAPI,
    outer: Request,
    svc: Services,
    method: str,
    url: str,
    content_type: str,
    body: bytes,
) -> tuple[int, list[tuple[bytes, bytes]], bytes]:
    """Send the unwrapped request through the app itself and collect the response."""
    target = urlsplit(url)
    headers = [(b"content-length", str(len(body)).encode())]
    if content_type:
        headers.append((b"content-type", content_type.encode("latin-1")))
    headers += [(k, v) for k, v in outer.scope["headers"] if k in (b"host", b"cookie")]
    scope: Scope = {
        key: outer.scope[key]
        for key in ("type", "asgi", "http_version", "scheme", "server", "client", "root_path")
        if key in outer.scope
    }
    scope.update(
        method=method,
        path=unquote(target.path),
        raw_path=target.path.encode(),
        query_string=target.query.encode(),
        headers=headers,
        state={},
    )
    scope[SERVICES_SCOPE_KEY] = svc

    status = 500
    response_headers: list[tuple[bytes, bytes]] = []
    chunks: list[bytes] = []
    sent, done = False, asyncio.Event()

    async def receive() -> Message:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await done.wait()  # "disconnected" before the reply is finished would cancel it
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        nonlocal status, response_headers
        if message["type"] == "http.response.start":
            status = message["status"]
            response_headers = list(message.get("headers", []))
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                done.set()

    await app(scope, receive, send)
    return status, response_headers, b"".join(chunks)
