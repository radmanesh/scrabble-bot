"""Who may change the word list: whoever knows the passcode.

A hosted deploy shares one word list between everyone, so forcing a word into it or removing one
needs the passcode set in WWF_PASSCODE; with none set there, nobody can. Run on your own computer
it is yours, and no passcode is needed unless you set one.

A browser enters the passcode once, on the Settings page, and keeps a cookie derived from it, so
changing the passcode locks every browser again. Wrong guesses are not rate limited: use a long
passcode.
"""

from __future__ import annotations

import hashlib
import hmac

from fastapi import Request, Response

from wwf.api.app import services as get_services
from wwf.api.services import Settings

COOKIE = "wwf_words"
MAX_AGE_S = 365 * 24 * 3600


def _token(passcode: str) -> str:
    return hmac.new(passcode.encode(), b"wwf-word-list", hashlib.sha256).hexdigest()


def needed(settings: Settings) -> bool:
    return settings.browser_storage or bool(settings.passcode)


def may_change_words(request: Request) -> bool:
    settings = get_services(request).settings
    if not needed(settings):
        return True
    if not settings.passcode:
        return False
    given = request.cookies.get(COOKIE, "")
    return hmac.compare_digest(given.encode(), _token(settings.passcode).encode())


def matches(settings: Settings, entered: str) -> bool:
    if not settings.passcode:
        return False
    return hmac.compare_digest(_token(entered.strip()), _token(settings.passcode))


def remember(request: Request, response: Response) -> None:
    settings = get_services(request).settings
    assert settings.passcode
    response.set_cookie(
        COOKIE,
        _token(settings.passcode),
        max_age=MAX_AGE_S,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
    )


def forget(response: Response) -> None:
    response.delete_cookie(COOKIE)
