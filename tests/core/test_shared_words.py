"""Forced words reach every server instance through a shared store."""

from __future__ import annotations

import io
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from wwf.api import shared_words
from wwf.core import dictionary
from wwf.core.dictionary import DictionaryRegistry, load_dictionary_registry


class Memory:
    def __init__(self) -> None:
        self.kept: dict[str, set[str]] = {}
        self.gone: dict[str, set[str]] = {}

    def words(self, dictionary_id: str) -> set[str]:
        return set(self.kept.get(dictionary_id, ()))

    def removed(self, dictionary_id: str) -> set[str]:
        return set(self.gone.get(dictionary_id, ()))

    def add(self, dictionary_id: str, words: Iterable[str]) -> None:
        words = {w.lower() for w in words}
        self.kept.setdefault(dictionary_id, set()).update(words)
        self.gone.setdefault(dictionary_id, set()).difference_update(words)

    def remove(self, dictionary_id: str, words: Iterable[str]) -> None:
        words = {w.lower() for w in words}
        self.gone.setdefault(dictionary_id, set()).update(words)
        self.kept.setdefault(dictionary_id, set()).difference_update(words)


def _registry(folder: Path, store: Memory) -> DictionaryRegistry:
    folder.mkdir()
    (folder / "a.txt").write_text("cat\n")
    return load_dictionary_registry(folder / "none.json", folder, shared=store)


def test_a_word_learned_by_one_server_is_known_to_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Memory()
    first = _registry(tmp_path / "1", store)
    second = _registry(tmp_path / "2", store)
    assert not second.get("a").contains("QI")

    assert first.learn("a", ["QI"]) == ["qi"]
    assert store.kept == {"a": {"qi"}}
    assert not second.get("a").contains("QI")  # not asked again yet

    monkeypatch.setattr(dictionary, "SHARED_REFRESH_S", 0.0)
    assert second.get("a").contains("QI")
    assert _registry(tmp_path / "3", store).get("a").contains("QI")  # a fresh start


def test_a_removed_word_leaves_the_file_and_every_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dictionary, "SHARED_REFRESH_S", 0.0)
    store = Memory()
    first = _registry(tmp_path / "1", store)
    second = _registry(tmp_path / "2", store)
    (tmp_path / "1" / "a.txt").write_bytes(b"cat\r\nCATS\r\nqi\r\n")
    assert second.get("a").contains("CAT")

    assert first.forget("a", ["CAT", "ZZZ"]) == ["cat"]
    assert (tmp_path / "1" / "a.txt").read_bytes() == b"CATS\r\nqi\r\n"
    assert not first.get("a").contains("CAT") and first.get("a").contains("CATS")
    assert not second.get("a").contains("CAT")
    assert first.forget("a", ["CAT"]) == []

    first.learn("a", ["CAT"])  # forced again: it comes back everywhere
    assert second.get("a").contains("CAT")
    assert store.removed("a") == set()


def test_redis_commands_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[Any] = []

    def answer(request: Any, timeout: float) -> io.BytesIO:
        sent.append((request.full_url, request.headers["Authorization"], json.loads(request.data)))
        return io.BytesIO(json.dumps({"result": ["qi", "not a word!", "ZA"]}).encode())

    monkeypatch.setattr(shared_words.urllib.request, "urlopen", answer)
    store = shared_words.shared_words_from_env(
        {"KV_REST_API_URL": "https://db.example/", "KV_REST_API_TOKEN": "t"}
    )
    assert store is not None
    assert store.words("words") == ["qi", "za"]
    store.add("words", ["QI", "x", "1ab"])
    store.add("words", ["x"])  # nothing storable: no request
    assert sent == [
        ("https://db.example", "Bearer t", ["SMEMBERS", "wwf:words:words"]),
        ("https://db.example", "Bearer t", ["SADD", "wwf:words:words", "qi"]),
        ("https://db.example", "Bearer t", ["SREM", "wwf:removed:words", "qi"]),
    ]
    sent.clear()
    store.remove("words", ["ZA"])
    assert store.removed("words") == ["qi", "za"]
    assert [command for _, _, command in sent] == [
        ["SADD", "wwf:removed:words", "za"],
        ["SREM", "wwf:words:words", "za"],
        ["SMEMBERS", "wwf:removed:words"],
    ]

    def down(request: Any, timeout: float) -> io.BytesIO:
        raise OSError("unreachable")

    monkeypatch.setattr(shared_words.urllib.request, "urlopen", down)
    assert store.words("words") == []
    store.add("words", ["qi"])  # logged, not raised
    store.remove("words", ["qi"])
    assert store.removed("words") == []


def test_settings_with_a_prefix() -> None:
    env = {"STORAGE_KV_REST_API_URL": "https://db.example", "STORAGE_KV_REST_API_TOKEN": "t"}
    store = shared_words.shared_words_from_env(env)
    assert store is not None and store.url == "https://db.example"
    assert shared_words.shared_words_from_env({"STORAGE_KV_REST_API_URL": "https://x"}) is None


def test_a_redis_address(monkeypatch: pytest.MonkeyPatch) -> None:
    env = {"STORAGE_REDIS_URL": "redis://default:secret@db.example:6379"}
    store = shared_words.shared_words_from_env(env)
    assert isinstance(store, shared_words.RedisURLWords)
    # the HTTPS pair wins when a database offers both
    rest = {"KV_REST_API_URL": "https://db.example", "KV_REST_API_TOKEN": "t"}
    assert not isinstance(
        shared_words.shared_words_from_env(env | rest), shared_words.RedisURLWords
    )
    assert shared_words.shared_words_from_env({"REDIS_URL": "https://not-redis"}) is None

    sent: list[tuple[str, ...]] = []

    def answer(*args: str) -> object:
        sent.append(args)
        return {"qi", "not a word!"}

    monkeypatch.setattr(store._client, "execute_command", answer)
    assert store.words("words") == ["qi"]
    store.remove("words", ["ZA"])
    assert sent == [
        ("SMEMBERS", "wwf:words:words"),
        ("SADD", "wwf:removed:words", "za"),
        ("SREM", "wwf:words:words", "za"),
    ]

    def down(*args: str) -> object:
        raise shared_words.redis.ConnectionError("unreachable")

    monkeypatch.setattr(store._client, "execute_command", down)
    assert store.words("words") == []
    store.add("words", ["qi"])  # logged, not raised


def test_no_settings_no_store() -> None:
    assert shared_words.shared_words_from_env({}) is None
