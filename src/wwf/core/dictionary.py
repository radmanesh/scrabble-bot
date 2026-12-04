"""Word list as a trie, cached on disk as a pickle keyed by the source file's hash."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

CACHE_VERSION = 2
SHARED_REFRESH_S = 30.0  # how often words learned elsewhere are fetched


class TrieNode:
    __slots__ = ("children", "terminal")

    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.terminal: bool = False


class Dictionary(Protocol):
    def contains(self, word: str) -> bool: ...
    def root(self) -> TrieNode: ...
    def __len__(self) -> int: ...


class SharedWords(Protocol):
    """Learned and removed words kept somewhere every server instance can see them.

    A word is in at most one of the two: adding it takes it out of the removed ones, and the
    other way round. Implementations report their own failures: `words` and `removed` return
    what they can and `add` and `remove` do not raise, so a store that is down never stops a
    game."""

    def words(self, dictionary_id: str) -> Iterable[str]: ...
    def removed(self, dictionary_id: str) -> Iterable[str]: ...
    def add(self, dictionary_id: str, words: Iterable[str]) -> None: ...
    def remove(self, dictionary_id: str, words: Iterable[str]) -> None: ...


class TrieDictionary:
    """Trie plus a set for O(1) membership checks."""

    def __init__(self, words: Iterable[str]) -> None:
        self._root = TrieNode()
        self._words: set[str] = set()
        for raw in words:
            self.add(raw)

    def add(self, raw: str) -> bool:
        """Add a word; False if it was skipped (junk, single letter) or already present."""
        w = raw.strip().upper()
        if len(w) < 2 or not w.isascii() or not w.isalpha():
            return False  # single letters are not words; skip junk lines
        if w in self._words:
            return False
        self._words.add(w)
        node = self._root
        for ch in w:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = node.children[ch] = TrieNode()
            node = nxt
        node.terminal = True
        return True

    def remove(self, raw: str) -> bool:
        """Take a word out; False if it wasn't there. Longer words starting with it stay."""
        w = raw.strip().upper()
        if w not in self._words:
            return False
        self._words.discard(w)
        node = self._root
        for ch in w:
            node = node.children[ch]
        node.terminal = False
        return True

    def contains(self, word: str) -> bool:
        return word.upper() in self._words

    def root(self) -> TrieNode:
        return self._root

    def __len__(self) -> int:
        return len(self._words)

    def __contains__(self, word: object) -> bool:
        return isinstance(word, str) and self.contains(word)


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_dictionary(path: Path, cache_dir: Path | None = None) -> TrieDictionary:
    """Load a newline-separated word list. Case is normalised to uppercase.

    The result is moved out of the garbage collector's view (gc.freeze): the trie is several
    hundred thousand long-lived objects, and rescanning them on every full collection otherwise
    roughly doubles move-generation time.
    """
    dictionary = _load(path, cache_dir)
    gc.freeze()
    return dictionary


def _load(path: Path, cache_dir: Path | None) -> TrieDictionary:
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_path = cache_dir / f"{path.stem}.{_file_hash(path)}.v{CACHE_VERSION}.pickle"
        if cache_path.exists():
            try:
                with cache_path.open("rb") as f:
                    cached = pickle.load(f)
                if isinstance(cached, TrieDictionary):
                    return cached
            except (OSError, pickle.UnpicklingError, EOFError, AttributeError):
                pass  # corrupt or stale cache: rebuild below

    with path.open(encoding="utf-8") as f:
        dictionary = TrieDictionary(f)

    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                pickle.dump(dictionary, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(cache_path)
        except OSError:
            pass  # read-only disk (a hosted deploy): the cache is only a speed-up
    return dictionary


# --- choosing between word lists ------------------------------------------------------------


class DictionaryError(ValueError):
    """config/dictionaries.json is malformed or names a missing file."""


@dataclass(frozen=True)
class DictionaryInfo:
    id: str
    label: str
    description: str
    path: Path


class DictionaryRegistry:
    """The word lists the user can choose from, loaded lazily and kept once loaded.

    Entries come from config/dictionaries.json; any other *.txt file in the dictionaries folder
    is offered too, under its file stem, so dropping in a word list is enough to make it
    selectable. The WWF_DICTIONARY environment variable overrides the configured default.
    """

    def __init__(
        self,
        infos: list[DictionaryInfo],
        default_id: str,
        cache_dir: Path | None = None,
        shared: SharedWords | None = None,
    ) -> None:
        self._infos = {i.id: i for i in infos}
        if default_id not in self._infos:
            raise DictionaryError(
                f"default dictionary {default_id!r} is not available (have {sorted(self._infos)})"
            )
        self.default_id = default_id
        self._cache_dir = cache_dir
        self._loaded: dict[str, TrieDictionary] = {}
        self.shared = shared
        self._fetched: dict[str, float] = {}  # when each list's shared words were last read
        self._lock = threading.Lock()

    def infos(self) -> list[DictionaryInfo]:
        return list(self._infos.values())

    def info(self, dictionary_id: str) -> DictionaryInfo:
        return self._infos[dictionary_id]

    def is_loaded(self, dictionary_id: str) -> bool:
        return dictionary_id in self._loaded

    def get(self, dictionary_id: str | None = None) -> TrieDictionary:
        """The dictionary with this id (the default if None). KeyError for unknown ids."""
        did = dictionary_id or self.default_id
        info = self._infos[did]
        with self._lock:
            if did not in self._loaded:
                self._loaded[did] = load_dictionary(info.path, self._cache_dir)
            dictionary = self._loaded[did]
        self._merge_shared(did, dictionary)
        return dictionary

    def _merge_shared(self, did: str, dictionary: TrieDictionary) -> None:
        """Take in other server instances' learned and removed words, at most every so often."""
        if self.shared is None:
            return
        now = time.monotonic()
        with self._lock:
            last = self._fetched.get(did)
            if last is not None and now - last < SHARED_REFRESH_S:
                return
            self._fetched[did] = now
        # outside the lock: these may be network calls
        words = list(self.shared.words(did))
        removed = list(self.shared.removed(did))
        with self._lock:
            for word in words:
                dictionary.add(word)
            for word in removed:
                dictionary.remove(word)

    def learn(self, dictionary_id: str | None, words: Iterable[str]) -> list[str]:
        """Add words to a word list, in memory, in its file and in the shared store if there is
        one, for future use.

        Returns the words that were new. The file gains one lowercase word per line."""
        did = dictionary_id or self.default_id
        dictionary = self.get(did)
        with self._lock:
            added = [w.strip().lower() for w in words if dictionary.add(w)]
            if added:
                try:
                    with self._infos[did].path.open("rb+") as f:
                        lead = b""
                        if f.seek(0, os.SEEK_END):
                            f.seek(-1, os.SEEK_END)
                            if f.read(1) != b"\n":
                                lead = b"\n"
                        f.write(lead + "".join(f"{w}\n" for w in added).encode())
                except OSError:
                    pass  # read-only disk: the shared store, if any, is what lasts
        if added and self.shared is not None:
            self.shared.add(did, added)
        return added

    def forget(self, dictionary_id: str | None, words: Iterable[str]) -> list[str]:
        """Remove words from a word list, in memory, in its file and in the shared store if there
        is one. `learn` puts them back.

        Returns the words that were there."""
        did = dictionary_id or self.default_id
        dictionary = self.get(did)
        with self._lock:
            removed = [w.strip().lower() for w in words if dictionary.remove(w)]
            if removed:
                path = self._infos[did].path
                gone = {w.encode() for w in removed}
                try:
                    lines = path.read_bytes().splitlines(keepends=True)
                    tmp = path.with_name(path.name + ".tmp")
                    tmp.write_bytes(b"".join(x for x in lines if x.strip().lower() not in gone))
                    tmp.replace(path)
                except OSError:
                    pass  # read-only disk: the shared store, if any, is what lasts
        if removed and self.shared is not None:
            self.shared.remove(did, removed)
        return removed


def load_dictionary_registry(
    config_path: Path,
    dictionaries_dir: Path,
    cache_dir: Path | None = None,
    shared: SharedWords | None = None,
) -> DictionaryRegistry:
    data: dict[str, Any] = {}
    if config_path.exists():
        with config_path.open() as f:
            data = json.load(f)

    infos: list[DictionaryInfo] = []
    listed_files: set[str] = set()
    for entry in data.get("dictionaries", []):
        if "id" not in entry or "file" not in entry:
            raise DictionaryError(f"dictionary entry needs 'id' and 'file': {entry}")
        path = dictionaries_dir / str(entry["file"])
        if not path.is_file():
            raise DictionaryError(f"dictionary {entry['id']!r}: file {path} not found")
        if any(i.id == entry["id"] for i in infos):
            raise DictionaryError(f"dictionary id {entry['id']!r} listed twice")
        listed_files.add(path.name)
        infos.append(
            DictionaryInfo(
                id=str(entry["id"]),
                label=str(entry.get("label", entry["id"])),
                description=str(entry.get("description", "")),
                path=path,
            )
        )
    taken = {i.id for i in infos}
    for path in sorted(dictionaries_dir.glob("*.txt")):
        if path.name in listed_files or path.stem in taken:
            continue
        infos.append(DictionaryInfo(path.stem, path.name, "Unlisted word list", path))
        taken.add(path.stem)

    if not infos:
        raise DictionaryError(f"no word lists found in {dictionaries_dir}")
    default_id = os.environ.get("WWF_DICTIONARY") or str(data.get("default", infos[0].id))
    return DictionaryRegistry(infos, default_id, cache_dir, shared)


def default_dictionary_registry(shared: SharedWords | None = None) -> DictionaryRegistry:
    """Registry built from config/dictionaries.json and assets/dictionaries/."""
    from wwf.core.config import cache_dir, config_dir, dictionaries_dir

    return load_dictionary_registry(
        config_dir() / "dictionaries.json", dictionaries_dir(), cache_dir(), shared
    )
