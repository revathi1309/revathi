"""Vectorised rasterisation of character grids, including the reveal effect."""
from __future__ import annotations

import numpy as np

REVEAL_SETTLE = 0.45  # seconds a character needs to fall into place


def render(glyph: np.ndarray, grey: np.ndarray, atlas_alpha: np.ndarray) -> np.ndarray:
    """(rows, cols) grids -> greyscale image of shape (rows*cell_h, cols*cell_w)."""
    rows, cols = glyph.shape
    _, ch, cw = atlas_alpha.shape
    out = np.empty((rows * ch, cols * cw), np.uint8)
    for r in range(rows):  # one row at a time keeps memory low at ultra quality
        tiles = atlas_alpha[glyph[r]].astype(np.uint16) * grey[r].astype(np.uint16)[:, None, None]
        tiles = ((tiles + 127) // 255).astype(np.uint8)
        out[r * ch:(r + 1) * ch] = tiles.transpose(1, 0, 2).reshape(ch, cols * cw)
    return out


def reveal_plan(rows: int, cols: int, duration: float, cell_w: int, cell_h: int, seed: int = 7) -> dict:
    """When each cell appears (top to bottom, ragged edge) and where it flies in from."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, rows)[:, None]
    col_wave = np.interp(np.arange(cols), np.linspace(0, cols, 14), rng.uniform(-1, 1, 14))
    jitter = duration / 4.5  # short reveals need proportionally less randomness
    start = (y * max(duration - REVEAL_SETTLE - 0.46 * jitter, 0.1)
             + jitter * (0.14 * col_wave[None, :] + rng.random((rows, cols)) * 0.32))
    start = np.clip(start, 0, duration - REVEAL_SETTLE)
    dx = np.clip(np.rint(rng.normal(0, 1.6, (rows, cols)) * cell_w), -127, 127).astype(np.int8)
    dy = np.clip(np.rint(rng.uniform(0.3, 3.0, (rows, cols)) * cell_h), -127, 127).astype(np.int8)
    return {"start_ms": np.rint(start * 1000).astype(np.uint16), "dx": dx, "dy": dy}


def render_reveal(glyph, grey, atlas_alpha, plan: dict, t: float) -> np.ndarray:
    """Frame of the reveal at ``t`` seconds. The JavaScript renderer mirrors this."""
    _, ch, cw = atlas_alpha.shape
    progress = np.clip((t - plan["start_ms"] / 1000.0) / REVEAL_SETTLE, 0, 1)
    settled = progress >= 1
    out = render(np.where(settled, glyph, 0).astype(np.uint8), np.where(settled, grey, 0).astype(np.uint8),
                 atlas_alpha)
    moving = np.nonzero((progress > 0) & ~settled & (glyph > 0))
    if moving[0].size == 0:
        return out
    p = progress[moving]
    rest = (1 - p) ** 2
    h, w = out.shape
    x = np.clip(moving[1] * cw + np.rint(plan["dx"][moving] * rest).astype(int), 0, w - cw)
    y = np.clip(moving[0] * ch + np.rint(plan["dy"][moving] * rest).astype(int), 0, h - ch)
    level = np.minimum(grey[moving] * (0.35 + 0.65 * p) + 70 * (1 - p), 255)
    tiles = (atlas_alpha[glyph[moving]] * (level[:, None, None] / 255.0)).astype(np.uint8)
    yy = y[:, None, None] + np.arange(ch)[None, :, None]
    xx = x[:, None, None] + np.arange(cw)[None, None, :]
    np.maximum.at(out, (yy, xx), tiles)
    return out


def to_text(glyph: np.ndarray, chars: str) -> str:
    table = np.array(list(chars))
    return "\n".join("".join(row).rstrip() for row in table[glyph]) + "\n"
