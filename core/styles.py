"""Optional looks for the browser player: photo colours and one-word typography."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .character_mapper import find_font

PALETTE_SIZE = 64
CONDENSED_FONTS = [r"C:\Windows\Fonts\impact.ttf", r"C:\Windows\Fonts\ARIALNB.TTF",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"]


# ---------- typography ----------
@lru_cache(maxsize=8)
def _font(px: int):
    path = next((p for p in CONDENSED_FONTS if Path(p).exists()), find_font())
    return ImageFont.truetype(path, px) if path else ImageFont.load_default(px)


def text_mask(width: int, height: int, word: str, line: int) -> np.ndarray:
    """The canvas filled with rows of one repeated word (uint8 coverage)."""
    word = (word.strip() or "Revathi").upper()
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(5)
    sizes = [line, round(line * 1.3), line, round(line * 1.6)]  # varied rows look typeset
    y, row = 0, 0
    while y < height:
        px = sizes[row % len(sizes)]
        font = _font(px)
        unit = word + " "
        step = max(1.0, font.getlength(unit))
        text = unit * (int((width + step) / step) + 2)
        x = -float(rng.uniform(0, step))  # words must not line up in columns
        draw.text((x, y + px * 0.52), text, fill=255, font=font, anchor="lm")
        y += round(px * 0.98)
        row += 1
    return np.array(image)


# ---------- colour ----------
def _multipliers(bgr: np.ndarray, saturation: float = 1.25) -> np.ndarray:
    """Turn colours into "tints" (RGB factors) that are multiplied by cell brightness."""
    rgb = bgr[..., ::-1].astype(np.float32) / 255
    peak = np.maximum(rgb.max(-1, keepdims=True), 1e-3)
    hue = rgb / peak
    hue = np.clip(1 - (1 - hue) * saturation, 0, 1)
    luma = hue @ np.array([0.299, 0.587, 0.114], np.float32)
    # dark-looking hues (red, teal) are lifted so they stay visible on black
    gain = np.clip(0.95 / np.maximum(luma, 0.2), 1.0, 1.75)
    return hue * gain[..., None]


def _fill(colour: np.ndarray, weight: np.ndarray) -> np.ndarray:
    known = weight > 0.25
    out = colour / np.maximum(weight, 1e-4)[..., None]
    if known.any() and not known.all():
        iy, ix = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
        out = out[iy, ix]
    return np.clip(out, 0, 255)


class CellColours:
    """Per-cell colour for any hair position: body colour under, hair colour over."""

    def __init__(self, bgr: np.ndarray, person: np.ndarray, hair: np.ndarray, grid: tuple):
        img = bgr.astype(np.float32)

        def layer(weight):
            w = weight.astype(np.float32)
            colour = cv2.resize(img * w[..., None], grid, interpolation=cv2.INTER_AREA)
            return _fill(colour, cv2.resize(w, grid, interpolation=cv2.INTER_AREA))

        body = layer(person * (1 - hair) > 0.6)
        strands = layer(hair > 0.8)
        # hair is nearly black, so its own hue is noisy: blend towards a warm brown
        brown = np.array([78, 120, 170], np.float32)  # BGR
        strands = 0.45 * strands / np.maximum(strands.max(-1, keepdims=True), 1) * 170 + 0.55 * brown
        self.body = _multipliers(body)
        self.hair = _multipliers(strands.astype(np.float32), saturation=1.0)

        samples = np.concatenate([self.body.reshape(-1, 3), self.hair.reshape(-1, 3),
                                  ((self.body + self.hair) / 2).reshape(-1, 3)]).astype(np.float32)
        cv2.setRNGSeed(3)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)
        _, _, centres = cv2.kmeans(samples, PALETTE_SIZE, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
        self.palette = centres
        # nearest palette entry for every point of a 24^3 colour cube
        axis = np.linspace(0, 1.75, 24, dtype=np.float32)
        cube = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
        dist = ((cube[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
        self.lookup = dist.argmin(1).astype(np.uint8).reshape(24, 24, 24)

    def index(self, hair_alpha: np.ndarray) -> np.ndarray:
        """Palette index per cell, given the hair coverage of every cell."""
        a = np.clip(hair_alpha, 0, 1)[..., None]
        tint = self.body * (1 - a) + self.hair * a
        q = np.clip(np.rint(tint / 1.75 * 23), 0, 23).astype(np.intp)
        return self.lookup[q[..., 0], q[..., 1], q[..., 2]]

    def palette_u16(self) -> np.ndarray:
        """Tints scaled by 256 for the browser (values may exceed 256)."""
        return np.rint(self.palette * 256).astype(np.uint16)
