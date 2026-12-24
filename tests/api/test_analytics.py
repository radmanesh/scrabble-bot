"""Google Analytics is optional, and is only ever offered behind the consent banner."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.api.helpers import FakeReader, new_game
from wwf.api.app import create_app
from wwf.api.services import Settings, ga_measurement_id

GA_ID = "G-TEST000000"


@pytest.fixture
def tracked(games_dir: Path, reader: FakeReader) -> TestClient:
    settings = Settings(games_dir=games_dir, ga_measurement_id=GA_ID)
    return TestClient(create_app(settings, recognizer=reader))


def test_pages_have_no_analytics_by_default(client: TestClient) -> None:
    gid = new_game(client)
    for path in ("/", "/options", f"/game/{gid}"):
        html = client.get(path).text
        assert "consent" not in html and "silktide" not in html and "google" not in html
        assert "cookie-settings" not in html


def test_pages_load_the_banner_but_never_google_directly(tracked: TestClient) -> None:
    gid = new_game(tracked)
    for path in ("/", "/options", f"/game/{gid}"):
        html = tracked.get(path).text
        assert f'<script src="/static/consent.js" data-ga-id="{GA_ID}" defer>' in html
        assert html.index("silktide-consent-manager.js") < html.index("/static/consent.js")
        assert 'id="cookie-settings" hidden' in html
        # Google is only named by consent.js, which asks for it after the visitor accepts.
        assert "googletagmanager" not in html and "gtag" not in html


def test_the_banner_files_are_served(tracked: TestClient) -> None:
    for name in ("consent.js", "vendor/silktide/silktide-consent-manager.js",
                 "vendor/silktide/silktide-consent-manager.css"):  # fmt: skip
        assert tracked.get(f"/static/{name}").status_code == 200


@pytest.mark.parametrize(
    "value", ["", "  ", "UA-12345-1", "G-abc", 'G-AB12"><script>', "G-AB12CD34EF extra", None]
)
def test_a_malformed_id_turns_analytics_off(value: str | None) -> None:
    assert ga_measurement_id(value) is None


def test_a_real_looking_id_is_kept() -> None:
    assert ga_measurement_id(" G-AB12CD34EF ") == "G-AB12CD34EF"


def test_a_malformed_id_in_settings_never_reaches_the_page(
    games_dir: Path, reader: FakeReader
) -> None:
    settings = Settings(games_dir=games_dir, ga_measurement_id='G-AB12"><script>')
    html = TestClient(create_app(settings, recognizer=reader)).get("/").text
    assert "consent.js" not in html and "G-AB12" not in html
