"""Word list changes shared by everyone using a hosted deploy, kept in Redis.

The server's disk is read-only there, so forced and removed words go to an Upstash Redis database
(added to a Vercel project from its Storage tab), one set of each per word list. It is spoken to
over Upstash's HTTPS API, which needs no client library.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
from collections.abc import Iterable, Mapping
from typing import Any

log = logging.getLogger("wwf.api")

KEY_PREFIX = "wwf:words:"
REMOVED_PREFIX = "wwf:removed:"
TIMEOUT_S = 3.0
WORD = re.compile(r"[a-z]{2,15}")  # what a board can hold; anything else is not stored
# the names Vercel's integration and Upstash itself give the same two settings
ENV_NAMES = (
    ("KV_REST_API_URL", "KV_REST_API_TOKEN"),
    ("UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN"),
)


def _clean(words: Iterable[object]) -> list[str]:
    lowered = (str(w).strip().lower() for w in words)
    return sorted({w for w in lowered if WORD.fullmatch(w)})


class RedisWords:
    def __init__(self, url: str, token: str) -> None:
        self.url = url.rstrip("/")
        self._token = token

    def _command(self, *args: str) -> Any:
        request = urllib.request.Request(
            self.url,
            data=json.dumps(args).encode(),
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.load(response)["result"]

    def words(self, dictionary_id: str) -> list[str]:
        return self._members(KEY_PREFIX + dictionary_id)

    def removed(self, dictionary_id: str) -> list[str]:
        return self._members(REMOVED_PREFIX + dictionary_id)

    def add(self, dictionary_id: str, words: Iterable[str]) -> None:
        self._move(words, REMOVED_PREFIX + dictionary_id, KEY_PREFIX + dictionary_id)

    def remove(self, dictionary_id: str, words: Iterable[str]) -> None:
        self._move(words, KEY_PREFIX + dictionary_id, REMOVED_PREFIX + dictionary_id)

    def _members(self, key: str) -> list[str]:
        try:
            return _clean(self._command("SMEMBERS", key) or [])
        except (OSError, ValueError, KeyError):
            log.exception("could not read %s", key)
            return []

    def _move(self, words: Iterable[str], source: str, target: str) -> None:
        new = _clean(words)
        if not new:
            return
        try:
            self._command("SADD", target, *new)
            self._command("SREM", source, *new)
        except (OSError, ValueError, KeyError):
            log.exception("could not save %s to %s", ", ".join(new), target)


def shared_words_from_env(env: Mapping[str, str] | None = None) -> RedisWords | None:
    env = os.environ if env is None else env
    for url_name, token_name in ENV_NAMES:
        # connecting a database in Vercel can put a chosen prefix on the names (STORAGE_KV_...)
        prefixed = sorted(k for k in env if k.endswith("_" + url_name))
        for name in [url_name, *prefixed]:
            prefix = name[: -len(url_name)]
            url, token = env.get(name), env.get(prefix + token_name)
            if url and token:
                return RedisWords(url, token)
    return None
