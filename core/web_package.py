"""Packages an animation for browsers that have no Python server.

``portrait-data.js`` is loaded with a plain <script> tag, so it also works when
``index.html`` is opened straight from disk (where fetch() is not allowed).
"""
from __future__ import annotations

import base64
import gzip
from pathlib import Path

import config

from .animation_engine import Animation


def data_script(anim: Animation) -> str:
    packed = gzip.compress(anim.encode(), compresslevel=6, mtime=0)
    return 'window.PORTRAIT_DATA = "' + base64.b64encode(packed).decode("ascii") + '";\n'


def write_data_js(anim: Animation, path: Path) -> Path:
    path.write_text(data_script(anim), encoding="ascii")
    return path


def export_html(anim: Animation, path: Path) -> Path:
    """One self-contained HTML file: player, renderer, music and portrait data."""
    page = (config.BASE_DIR / "index.html").read_text(encoding="utf-8")
    for name in ("canvas_renderer.js", "music.js"):
        code = (config.BASE_DIR / "static" / "js" / name).read_text(encoding="utf-8")
        page = page.replace(f'<script src="static/js/{name}"></script>', "<script>\n" + code + "</script>")
    # the exported file carries its own picture openly (the page then just asks for a tap, no code)
    page = page.replace('<script src="portrait-data.locked.js"></script>',
                        "<script>\n" + data_script(anim) + "</script>")
    path.write_text(page, encoding="utf-8")
    return path
