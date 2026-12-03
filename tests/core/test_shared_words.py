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

    def words(self, dictionary_id: str) -> set[str]:
        return set(self.kept.get(dictionary_id, ()))

    def add(self, dictionary_id: str, words: Iterable[str]) -> None:
        self.kept.setdefault(dictionary_id, set()).update(words)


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
    ]

    def down(request: Any, timeout: float) -> io.BytesIO:
        raise OSError("unreachable")

    monkeypatch.setattr(shared_words.urllib.request, "urlopen", down)
    assert store.words("words") == []
    store.add("words", ["qi"])  # logged, not raised


def test_no_settings_no_store() -> None:
    assert shared_words.shared_words_from_env({}) is None
