"""Learned words shared by everyone using a hosted deploy, kept in Redis.

The server's disk is read-only there, so forced words go to an Upstash Redis database (added to
a Vercel project from its Storage tab), one set per word list. It is spoken to over Upstash's
HTTPS API, which needs no client library.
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
        try:
            return _clean(self._command("SMEMBERS", KEY_PREFIX + dictionary_id) or [])
        except (OSError, ValueError, KeyError):
            log.exception("could not read the shared word list")
            return []

    def add(self, dictionary_id: str, words: Iterable[str]) -> None:
        new = _clean(words)
        if not new:
            return
        try:
            self._command("SADD", KEY_PREFIX + dictionary_id, *new)
        except (OSError, ValueError, KeyError):
            log.exception("could not save %s to the shared word list", ", ".join(new))


def shared_words_from_env(env: Mapping[str, str] | None = None) -> RedisWords | None:
    env = os.environ if env is None else env
    for url_name, token_name in ENV_NAMES:
        url, token = env.get(url_name), env.get(token_name)
        if url and token:
            return RedisWords(url, token)
    return None
