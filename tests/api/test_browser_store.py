"""Browser storage: the server keeps nothing; games travel with each request (see sw.js)."""

from __future__ import annotations

import base64
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from tests.api.helpers import FakeReader, form, reading
from wwf.api.app import create_app
from wwf.api.services import Services, Settings
from wwf.core.config import cache_dir, config_dir, dictionaries_dir
from wwf.core.dictionary import load_dictionary_registry

PASSCODE = "open sesame"


class Browser:
    """What sw.js does: wrap each request with the games, then save what comes back."""

    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.games: dict[str, Any] = {}
        self.pictures: dict[str, bytes] = {}

    def send(
        self,
        method: str,
        url: str,
        data: dict[str, Any] | None = None,
        image: bytes | None = None,
        picture: str | None = None,
        header: str | None = None,
    ) -> dict[str, Any]:
        body, content_type = b"", ""
        if image is not None:
            request = self.client.build_request(
                "POST", url, files={"image": ("b.png", image, "image/png")}, data=data
            )
            body, content_type = request.read(), request.headers["content-type"]
            if header is not None:  # what a phone's service worker may pass on instead
                content_type = header
        elif data is not None:
            body = urlencode(data, doseq=True).encode()
            content_type = "application/x-www-form-urlencoded"
        parts = url.split("?")[0].split("/")
        if len(parts) > 2 and parts[1] == "game":
            games = [self.games[parts[2]]] if parts[2] in self.games else []
        else:
            games = [] if url in ("/upload", "/new") else list(self.games.values())
        files = [
            ("games", ("games.json", json.dumps(games).encode(), "application/json")),
            ("body", ("body", body, "application/octet-stream")),
        ]
        if picture is not None:
            files.append(("pictures", (picture, self.pictures[picture], "image/png")))
        reply = self.client.post(
            "/_state",
            data={"method": method, "url": url, "content_type": content_type},
            files=files,
            headers={"X-WWF-State": "1"},
        )
        assert reply.status_code == 200, reply.text
        result: dict[str, Any] = reply.json()
        self.games.update(result["games"])
        for gid in result["deleted"]:
            del self.games[gid]
        for p in result["pictures"]:
            self.pictures[f"{p['game']}/{p['id']}"] = base64.b64decode(p["data"])
        result["text"] = base64.b64decode(result["body"]).decode(errors="replace")
        result["set_cookie"] = reply.headers.get("set-cookie", "")
        return result

    def new_game(self) -> str:
        return str(self.send("POST", "/new", {})["location"]).rsplit("/", 1)[1]


@pytest.fixture
def reader() -> FakeReader:
    return FakeReader()


@pytest.fixture
def client(reader: FakeReader, tmp_path: Path) -> Iterator[TestClient]:
    lists = tmp_path / "dictionaries"
    shutil.copytree(dictionaries_dir(), lists)
    registry = load_dictionary_registry(config_dir() / "dictionaries.json", lists, cache_dir())
    settings = Settings(
        browser_storage=True, retrain=False, model_path=tmp_path / "none.npz", passcode=PASSCODE
    )
    app = create_app(settings, recognizer=reader, dictionaries=registry)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def browser(client: TestClient) -> Browser:
    return Browser(client)


def _kept(client: TestClient) -> int:
    svc: Services = client.app.state.services  # type: ignore[attr-defined]
    return len(svc.games)


def test_a_page_without_games_loads_the_service_worker(client: TestClient) -> None:
    page = client.get("/game/abc")
    assert page.status_code == 200 and "serviceWorker" in page.text
    assert client.post("/new").status_code == 409
    assert client.get("/sw.js").headers["content-type"].startswith("text/javascript")
    assert client.get("/static/store.js").status_code == 200
    assert client.get("/api/v1/health").json()["shared_words"] is False


def test_the_state_endpoint_wants_its_header(client: TestClient) -> None:
    assert client.post("/_state", data={"method": "GET", "url": "/"}).status_code == 403
    for url in ("//elsewhere.example/x", "/_state", "relative"):
        reply = client.post(
            "/_state", data={"method": "GET", "url": url}, headers={"X-WWF-State": "1"}
        )
        assert reply.status_code == 400, url


def test_games_belong_to_the_browser_that_sends_them(client: TestClient) -> None:
    mine, theirs = Browser(client), Browser(client)
    gid = mine.new_game()
    mine.send("POST", f"/game/{gid}/rename", {"name": "Only mine"})
    assert "Only mine" in mine.send("GET", "/")["text"]
    assert "Only mine" not in theirs.send("GET", "/")["text"]
    assert theirs.send("GET", f"/game/{gid}")["status"] == 404
    assert _kept(client) == 0


def test_a_game_is_played_and_deleted(browser: Browser) -> None:
    gid = browser.new_game()
    browser.send("POST", f"/game/{gid}/board", {**form({7: (5, "HELLO")}, "AT"),
                                                "action": "start_opponent"})  # fmt: skip
    word = {"word": "HELLOS", "row": 8, "col": 6, "direction": "across", "player": "opponent"}
    done = browser.send("POST", f"/game/{gid}/compose/record", word)
    assert done["status"] == 303
    assert len(browser.games[gid]["turns"]) == 2

    # the message about what happened survives the redirect, and is shown once
    assert browser.games[gid]["flash"]
    assert "move was recorded" in browser.send("GET", f"/game/{gid}")["text"]
    assert "move was recorded" not in browser.send("GET", f"/game/{gid}")["text"]

    browser.send("POST", f"/game/{gid}/solve", {})
    assert browser.games[gid]["last_result"]["moves"]

    assert browser.send("POST", f"/game/{gid}/delete", {})["deleted"] == [gid]
    assert browser.games == {}


def test_ticked_games_are_deleted_from_the_browser(browser: Browser) -> None:
    first, second, kept = browser.new_game(), browser.new_game(), browser.new_game()
    result = browser.send("POST", "/games/delete", {"game": [first, second]})
    assert sorted(result["deleted"]) == sorted([first, second])
    assert list(browser.games) == [kept]


def test_pictures_go_to_the_browser_and_come_back_when_read(
    client: TestClient, browser: Browser, reader: FakeReader, png_bytes: bytes
) -> None:
    reader.next = reading({7: (5, "HELLO")}, "AT")
    gid = str(browser.send("POST", "/upload", image=png_bytes)["location"]).rsplit("/", 1)[1]
    assert browser.pictures == {f"{gid}/p1": png_bytes}
    assert browser.games[gid]["pictures"][0]["id"] == "p1"

    square = f"/game/{gid}/picture/p1/square/7/5.png"
    assert browser.send("GET", square, picture=f"{gid}/p1")["content_type"] == "image/png"
    assert browser.send("GET", square)["status"] == 404  # without the bytes

    reader.next = reading({7: (5, "HELLO")}, "ATE")
    browser.send("POST", f"/game/{gid}/image", image=png_bytes)
    assert set(browser.pictures) == {f"{gid}/p1", f"{gid}/p2"}
    assert _kept(client) == 0


def test_settings_are_still_remembered_in_a_cookie(browser: Browser) -> None:
    result = browser.send(
        "POST", "/options", {"solver_id": "anchor_trie", "dictionary_id": "enable1"}
    )
    assert "wwf_options=" in result["set_cookie"]
    gid = browser.new_game()  # the cookie goes with later requests
    assert browser.games[gid]["dictionary_id"] == "enable1"


class Shared:
    def __init__(self) -> None:
        self.added: list[tuple[str, list[str]]] = []
        self.taken: list[tuple[str, list[str]]] = []

    def words(self, dictionary_id: str) -> list[str]:
        return []

    def removed(self, dictionary_id: str) -> list[str]:
        return []

    def add(self, dictionary_id: str, words: list[str]) -> None:
        self.added.append((dictionary_id, list(words)))

    def remove(self, dictionary_id: str, words: list[str]) -> None:
        self.taken.append((dictionary_id, list(words)))


def _opponent_game(browser: Browser) -> str:
    gid = browser.new_game()
    browser.send("POST", f"/game/{gid}/board", {**form({7: (5, "HELLO")}, "AT"),
                                                "action": "start_opponent"})  # fmt: skip
    return gid


def _word(word: str) -> dict[str, Any]:
    return {"word": word, "row": 8, "col": 6, "direction": "across", "player": "opponent",
            "force": "1"}  # fmt: skip


def test_a_forced_word_is_saved_for_everyone(client: TestClient, browser: Browser) -> None:
    shared = Shared()
    svc: Services = client.app.state.services  # type: ignore[attr-defined]
    svc.dictionaries.shared = shared
    assert "wwf_words=" in browser.send("POST", "/passcode", {"code": PASSCODE})["set_cookie"]
    gid = _opponent_game(browser)
    unforced = {**_word("HELLOZQ"), "force": ""}
    assert browser.send("POST", f"/game/{gid}/compose/record", unforced)["status"] == 422
    assert browser.send("POST", f"/game/{gid}/compose/record", _word("HELLOZQ"))["status"] == 303
    assert shared.added == [(browser.games[gid]["dictionary_id"], ["hellozq"])]
    assert client.get("/api/v1/health").json()["shared_words"] is True


def test_without_the_passcode_the_word_list_does_not_change(
    client: TestClient, browser: Browser
) -> None:
    shared = Shared()
    svc: Services = client.app.state.services  # type: ignore[attr-defined]
    svc.dictionaries.shared = shared
    wrong = browser.send("POST", "/passcode", {"code": "open says me"})
    assert wrong["set_cookie"] == "" and wrong["location"] == "/options?wrong=1"
    assert "not right" in browser.send("GET", "/options?wrong=1")["text"]
    client.cookies.set("wwf_words", "made-up")

    # a forced move is still recorded for this game, but the shared list is left alone
    gid = _opponent_game(browser)
    assert browser.send("POST", f"/game/{gid}/compose/record", _word("HELLOZQ"))["status"] == 303
    assert browser.games[gid]["turns"][-1]["forced"] is True
    assert "needs the passcode" in browser.send("GET", f"/game/{gid}")["text"]
    assert not svc.dictionaries.get().contains("HELLOZQ")

    solved = browser.new_game()
    browser.send("POST", f"/game/{solved}/board", {**form({7: (5, "HELLO")}, "SATIRE?"),
                                                   "action": "start_me"})  # fmt: skip
    browser.send("POST", f"/game/{solved}/solve", {})
    move = browser.games[solved]["last_result"]["moves"][0]
    page = browser.send("GET", f"/game/{solved}")["text"]
    assert "Removing a word needs the passcode" in page and 'id="reject-form"' not in page
    data = {"turn": len(browser.games[solved]["turns"]) + 1, "word": move["word"]}
    assert browser.send("POST", f"/game/{solved}/reject/0", data)["status"] == 403
    assert svc.dictionaries.get().contains(move["word"])
    assert shared.added == shared.taken == []

    # unlocked, the same request works; locked again, it doesn't
    client.cookies.clear()
    browser.send("POST", "/passcode", {"code": f" {PASSCODE} "})
    assert 'id="reject-form"' in browser.send("GET", f"/game/{solved}")["text"]
    assert browser.send("POST", f"/game/{solved}/reject/0", data)["status"] == 303
    assert shared.taken == [(browser.games[solved]["dictionary_id"], [move["word"].lower()])]
    browser.send("POST", "/passcode", {"action": "lock"})
    assert browser.send("POST", f"/game/{solved}/reject/0", data)["status"] == 403


def test_with_no_passcode_set_up_nobody_changes_the_list(
    client: TestClient, browser: Browser
) -> None:
    svc: Services = client.app.state.services  # type: ignore[attr-defined]
    svc.settings.passcode = None
    assert browser.send("POST", "/passcode", {"code": ""})["set_cookie"] == ""
    assert "turned off on this site" in browser.send("GET", "/options")["text"]
    gid = _opponent_game(browser)
    assert browser.send("POST", f"/game/{gid}/compose/record", _word("HELLOZQ"))["status"] == 303
    assert not svc.dictionaries.get().contains("HELLOZQ")


@pytest.mark.parametrize("header", ["", "multipart/form-data"])
def test_a_picture_is_read_when_the_phone_drops_the_boundary(
    browser: Browser, png_bytes: bytes, header: str
) -> None:
    sent = browser.send("POST", "/upload", image=png_bytes, header=header)
    assert sent["status"] == 303 and "/game/" in str(sent["location"])


def test_a_refused_form_says_what_arrived(browser: Browser) -> None:
    sent = browser.send("POST", "/upload", data={"source": "photo"})
    assert sent["status"] == 422
    got = json.loads(sent["text"])["received"]
    assert got["bytes"] > 0 and got["content_type"] == "application/x-www-form-urlencoded"
