"""Vercel entry point: the same app as `wwf-serve`, as a module-level `app`."""

import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
# The server keeps nothing: each user's games stay in their browser. Forced words are shared
# through Redis when the project has a database connected (see docs/usage.md).
os.environ.setdefault("WWF_STORAGE", "browser")

from wwf.api.app import create_app  # noqa: E402

app = create_app()
