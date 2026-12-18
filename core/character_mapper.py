"""Glyph atlas and brightness -> character mapping."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

SUPERSAMPLE = 4
LEVELS = 18  # glyph changes only when brightness crosses 1/18: keeps motion calm
VARIANTS = 8
DIRECTION_CHARS = "-/|\\"  # strand angle 0, 45, 90, 135 degrees


def find_font() -> str | None:
    custom = sorted(config.FONT_DIR.glob("*.tt[fc]"))
    for path in [*map(str, custom), *config.FONT_CANDIDATES]:
        if Path(path).exists():
            return path
    return None


@lru_cache(maxsize=4)
def _font(px: int):
    path = find_font()
    return ImageFont.truetype(path, px) if path else ImageFont.load_default(px)


class GlyphAtlas:
    """Antialiased, supersampled glyphs rendered once per cell size.

    ``alpha`` has shape (glyphs, cell_h, cell_w); index 0 is always blank.
    """

    def __init__(self, palette: str, cell_w: int, cell_h: int, char_size: float = 1.0, spacing: float = 1.0,
                 glow: float = 0.9):
        chars = [" "]
        for c in palette + DIRECTION_CHARS:
            if c not in chars:
                chars.append(c)
        self.chars = "".join(chars)
        self.cell_w, self.cell_h = cell_w, cell_h
        self.alpha = np.stack([self._glow(self._render(c, char_size / spacing), glow) for c in self.chars])

        coverage = self.alpha.reshape(len(self.chars), -1).mean(1) / 255.0
        ramp = [self.chars.index(c) for c in dict.fromkeys(palette) if c != " "]
        top = max(coverage[i] for i in ramp)
        self.coverage = np.clip(coverage / max(top, 1e-6), 0, 1).astype(np.float32)
        self.lut = self._build_lut(ramp)
        self.direction_ids = np.array([self.chars.index(c) for c in DIRECTION_CHARS], np.uint8)

    def _render(self, char: str, scale: float) -> np.ndarray:
        big_w, big_h = self.cell_w * SUPERSAMPLE, self.cell_h * SUPERSAMPLE
        if char == " ":
            return np.zeros((self.cell_h, self.cell_w), np.uint8)
        # font size chosen so that a monospace advance roughly fills the cell
        px = max(6, round(min(big_w / 0.55, big_h / 0.86) * scale))
        image = Image.new("L", (big_w, big_h), 0)
        ImageDraw.Draw(image).text((big_w / 2, big_h / 2), char, fill=255, font=_font(px), anchor="mm")
        small = cv2.resize(np.array(image), (self.cell_w, self.cell_h), interpolation=cv2.INTER_AREA)
        # thicken thin antialiased strokes so small text stays luminous
        return np.round(np.power(small / 255.0, 0.72) * 255).astype(np.uint8)

    def _glow(self, glyph: np.ndarray, strength: float) -> np.ndarray:
        """Bake a soft halo into the glyph so bright areas luminesce."""
        g = glyph.astype(np.float32)
        halo = cv2.GaussianBlur(g, (0, 0), max(0.6, self.cell_w * 0.16), borderType=cv2.BORDER_CONSTANT)
        return np.clip(g + strength * halo, 0, 255).astype(np.uint8)

    def _build_lut(self, ramp: list[int]) -> np.ndarray:
        """lut[level, variant] -> glyph id; several glyphs share each tone for texture."""
        cov = self.coverage
        lut = np.zeros((LEVELS, VARIANTS), np.uint8)
        for level in range(1, LEVELS):
            target = (level / (LEVELS - 1)) ** 0.55
            order = sorted(ramp, key=lambda i: abs(cov[i] - target))
            close = [i for i in order if abs(cov[i] - target) <= 0.09][:4] or order[:1]
            lut[level] = [close[v % len(close)] for v in range(VARIANTS)]
        return lut


def cell_hash(rows: int, cols: int, salt: int) -> np.ndarray:
    """Fixed per-cell random numbers: the same cell always picks the same variant."""
    return np.random.default_rng(1000 + salt).random((rows, cols)).astype(np.float32)


class CharacterMapper:
    def __init__(self, atlas: GlyphAtlas, rows: int, cols: int, intensity: float = 1.0):
        self.atlas = atlas
        self.rows, self.cols = rows, cols
        self.intensity = intensity
        self.variant = (cell_hash(rows, cols, 1) * VARIANTS).astype(np.intp)
        self.direction_pick = cell_hash(rows, cols, 2) < 0.62

    def map(self, tone: np.ndarray, direction: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Map a (rows, cols) tone grid to glyph ids and grey values.

        ``direction`` holds 0..3 for cells that should follow a hair strand, -1 elsewhere.
        """
        tone = np.clip(tone, 0, 1)
        level = np.rint(tone * (LEVELS - 1)).astype(np.intp)
        glyph = self.atlas.lut[level, self.variant]
        if direction is not None:
            use = (direction >= 0) & self.direction_pick & (tone > 0.13) & (tone < 0.72)
            glyph = np.where(use, self.atlas.direction_ids[np.maximum(direction, 0)], glyph)
        # glyph coverage gives part of the brightness, grey level gives the rest
        cov = np.maximum(self.atlas.coverage[glyph], 0.12)
        grey = np.clip(np.power(tone, 0.9) / np.power(cov, 0.8), 0, 1) * 255 * self.intensity
        grey = np.clip(np.rint(grey), 0, 255).astype(np.uint8)
        grey = (grey // 4) * 4  # tiny steps are invisible but compress far better
        blank = (glyph == 0) | (tone < 0.028)
        glyph = np.where(blank, 0, glyph).astype(np.uint8)
        grey[blank] = 0
        return glyph, grey
