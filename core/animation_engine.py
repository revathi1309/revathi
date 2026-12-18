"""Combines tone maps, the wind field and character mapping into an animation."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import Settings

from . import ascii_renderer
from .character_mapper import CharacterMapper, GlyphAtlas
from .hair_mask import build_mattes
from .image_processor import orientation_field, resize_float, tone_map
from .segmentation import Segmentation
from .styles import CellColours, text_mask
from .wind_simulation import WindField

CELL_ASPECT = 1.45  # character height / width
SAMPLES_PER_CELL = 5  # tone-map pixels per character column
WIND_RAMP_SECONDS = 1.6


@dataclass
class Layout:
    cols: int
    rows: int
    cell_w: int
    cell_h: int
    work: tuple  # (width, height) of the tone map

    @property
    def size(self) -> tuple:
        return self.cols * self.cell_w, self.rows * self.cell_h


def make_layout(width: int, height: int, s: Settings) -> Layout:
    """Character grid with the photograph's aspect ratio."""
    cell_w = max(4, round(s.output_width / s.columns * s.char_spacing))
    cell_h = max(6, round(cell_w * CELL_ASPECT))
    cols = max(40, round(s.output_width / cell_w))
    rows = max(20, round(cols * cell_w * height / width / cell_h))
    work_w = min(cols * SAMPLES_PER_CELL, 1600)
    return Layout(cols, rows, cell_w, cell_h, (work_w, round(work_w * height / width)))


@dataclass
class Animation:
    settings: Settings
    layout: Layout
    atlas: GlyphAtlas
    base_glyph: np.ndarray
    base_grey: np.ndarray
    cells: np.ndarray  # flat indices of cells that ever differ from the base
    ramp_glyph: np.ndarray  # (frames, cells): wind fading in after the reveal
    ramp_grey: np.ndarray
    loop_glyph: np.ndarray  # (frames, cells): the seamless loop
    loop_grey: np.ndarray
    plan: dict
    extras: dict  # colour and typography data for the browser player
    warnings: list = field(default_factory=list)

    @property
    def fps(self) -> int:
        return self.settings.fps

    def grid(self, index: int, ramp: bool = False) -> tuple[np.ndarray, np.ndarray]:
        glyph, grey = self.base_glyph.copy(), self.base_grey.copy()
        source_g, source_v = (self.ramp_glyph, self.ramp_grey) if ramp else (self.loop_glyph, self.loop_grey)
        if len(source_g):
            i = index % len(source_g)
            glyph.ravel()[self.cells] = source_g[i]
            grey.ravel()[self.cells] = source_v[i]
        return glyph, grey

    def image(self, glyph, grey) -> np.ndarray:
        return ascii_renderer.render(glyph, grey, self.atlas.alpha)

    def encode(self) -> bytes:
        """Binary package for the browser: 4-byte header length, JSON header, arrays."""
        arrays = [
            ("atlas", self.atlas.alpha), ("baseGlyph", self.base_glyph), ("baseGrey", self.base_grey),
            ("cells", self.cells.astype(np.uint32)),
            ("rampGlyph", self.ramp_glyph), ("rampGrey", self.ramp_grey),
            ("loopGlyph", self.loop_glyph), ("loopGrey", self.loop_grey),
            ("start", self.plan["start_ms"]), ("dx", self.plan["dx"]), ("dy", self.plan["dy"]),
            *self.extras.items(),
        ]
        header = {
            "cols": self.layout.cols, "rows": self.layout.rows,
            "cellW": self.layout.cell_w, "cellH": self.layout.cell_h,
            "glyphs": len(self.atlas.chars), "fps": self.fps,
            "rampFrames": len(self.ramp_glyph), "loopFrames": len(self.loop_glyph),
            "revealDuration": self.settings.reveal_duration,
            "settle": ascii_renderer.REVEAL_SETTLE, "arrays": [],
            "coverage": [round(float(c), 4) for c in self.atlas.coverage],
            "toneW": self.extras["tone"].shape[1], "toneH": self.extras["tone"].shape[0],
        }
        blobs, offset = [], 0
        for name, array in arrays:
            raw = np.ascontiguousarray(array).tobytes()
            header["arrays"].append({"name": name, "dtype": array.dtype.name, "offset": offset,
                                     "length": int(array.size)})
            pad = (-len(raw)) % 4
            blobs.append(raw + b"\0" * pad)
            offset += len(raw) + pad
        head = json.dumps(header).encode()
        head += b" " * ((-len(head)) % 4)
        return struct.pack("<I", len(head)) + head + b"".join(blobs)


class PortraitAnimator:
    """Static layers are prepared once; only the hair is recomputed per frame."""

    def __init__(self, bgr: np.ndarray, seg: Segmentation, s: Settings, add=None, remove=None,
                 mattes: dict | None = None):
        self.s = s
        self.layout = make_layout(bgr.shape[1], bgr.shape[0], s)
        size = self.layout.work
        grid = (self.layout.cols, self.layout.rows)

        self.mattes = mattes or build_mattes(bgr, seg.masks, add, remove)
        self.tone = tone_map(bgr, seg.masks, self.mattes, size, s)
        self.alpha = resize_float(self.mattes["hair"], size)
        self.protect = resize_float(self.mattes["protect"], size)
        self.protect[self.protect > 0.97] = 1.0  # face pixels are copied exactly

        def small(mask):
            return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

        face = small(seg["face"])
        plate = self._clean_plate(small(seg["body"] | seg["face"] | seg["neck"]))
        # never brighter than the portrait allows, so hair + plate can rebuild it exactly
        limit = self.tone / np.maximum(1 - self.alpha, 1e-3)
        self.plate = np.minimum(plate, limit).astype(np.float32)
        # premultiplied hair, chosen so that the frame at rest equals the portrait exactly
        self.hair_colour = np.clip(self.tone - self.plate * (1 - self.alpha), 0, 1) * (self.alpha > 0.02)
        self.alpha = np.where(self.alpha > 0.02, self.alpha, 0).astype(np.float32)

        self.atlas = GlyphAtlas(s.palette_chars(), self.layout.cell_w, self.layout.cell_h,
                                s.char_size, s.char_spacing, s.glow)
        self.mapper = CharacterMapper(self.atlas, self.layout.rows, self.layout.cols, s.intensity)

        cell = size[0] / self.layout.cols
        self.orient, coherence = orientation_field(self.tone, cell)
        self.coherence = coherence * self.alpha
        self.wind = WindField(self.alpha, self.protect, face, s)
        self.grid_size = grid

        # cells that belong to the face/neck/jewellery are never touched
        self.locked = resize_float(self.protect, grid) > 0.5

        self.base_glyph, self.base_grey = self._map(self.tone, self.orient, self.coherence)
        self.colours = CellColours(bgr, self.mattes["person"], self.mattes["hair"], grid)
        self.base_colour = self.colours.index(resize_float(self.alpha, grid))

    def _clean_plate(self, body: np.ndarray) -> np.ndarray:
        """The portrait with the hair lifted away: black sky, filled-in clothing."""
        h, w = body.shape
        hair = self.alpha > 0.02
        k = max(3, int(w * 0.09) | 1)
        behind = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        # below the shoulders everything between the two body edges is clothing
        shoulder = int(h * 0.66)
        for y in range(shoulder, h):
            xs = np.nonzero(body[y])[0]
            if xs.size:
                behind[y, xs[0]:xs[-1] + 1] = True
        half = (max(2, w // 2), max(2, h // 2))
        known = np.clip(self.tone * 255, 0, 255).astype(np.uint8)
        known[~(body & ~hair)] = 0
        source = cv2.resize(known, half, interpolation=cv2.INTER_AREA)
        holes = cv2.resize((hair | ~body).astype(np.uint8), half, interpolation=cv2.INTER_NEAREST)
        filled = cv2.inpaint(source, holes, 5, cv2.INPAINT_TELEA)
        filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        plate = np.where(hair, np.where(behind, filled * 0.92, 0), self.tone)
        return plate.astype(np.float32)

    def _map(self, tone, orient, coherence) -> tuple[np.ndarray, np.ndarray]:
        cells = resize_float(tone, self.grid_size)
        direction = None
        if self.s.directional_hair:
            vec = resize_float(orient, self.grid_size)
            coh = resize_float(coherence, self.grid_size)
            angle = np.degrees(np.arctan2(vec[..., 1], vec[..., 0])) / 2  # image coords
            # image y points down, so a positive angle looks like "\"
            sector = np.mod(np.rint(-angle / 45.0), 4).astype(np.int8)
            direction = np.where(coh > 0.3, sector, -1)
        return self.mapper.map(cells, direction)

    def hair_frame(self, u: float, envelope: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Tone map and hair alpha at loop phase ``u``. Only hair pixels are warped."""
        mx, my = self.wind.remap(u, envelope)

        def warp(a, interp=cv2.INTER_LINEAR):
            return cv2.remap(a, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        alpha = warp(self.alpha)
        frame = self.plate * (1 - alpha) + warp(self.hair_colour, cv2.INTER_CUBIC)
        frame = np.clip(frame, 0, 1)
        frame = frame * (1 - self.protect) + self.tone * self.protect
        self._last_maps = (mx, my, alpha)
        return frame, alpha

    def frame_grid(self, u: float, envelope: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        frame, alpha = self.hair_frame(u, envelope)
        mx, my, _ = self._last_maps
        orient = cv2.remap(self.orient, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        coherence = cv2.remap(self.coherence, mx, my, cv2.INTER_LINEAR)
        glyph, grey = self._map(frame, orient, coherence)

        # Cells the hair neither occupies now nor at rest keep their exact characters.
        here = resize_float(alpha, self.grid_size)
        rest = resize_float(self.alpha, self.grid_size)
        still = self.locked | ((here < 0.02) & (rest < 0.02))
        self._last_colour = np.where(still, self.base_colour, self.colours.index(here))
        return np.where(still, self.base_glyph, glyph), np.where(still, self.base_grey, grey)

    def build(self, progress=lambda fraction, message: None, warnings=()) -> Animation:
        s = self.s
        animate = s.hair_enabled and float(self.alpha.sum()) > 50
        n_loop = max(2, round(s.duration * s.fps)) if animate else 0
        n_ramp = round(WIND_RAMP_SECONDS * s.fps) if animate else 0

        frames, colours = [], []
        for i in range(n_ramp + n_loop):
            if i < n_ramp:  # phase chosen so the ramp flows straight into loop frame 0
                t = i / n_ramp
                frames.append(self.frame_grid(((i - n_ramp) / n_loop) % 1.0, t * t * (3 - 2 * t)))
            else:
                frames.append(self.frame_grid((i - n_ramp) / n_loop))
            colours.append(self._last_colour)
            if i % 6 == 0:
                progress(i / (n_ramp + n_loop), "Simulating wind and typing frames")

        dynamic = np.zeros(self.base_glyph.shape, bool)
        for glyph, grey in frames:
            dynamic |= (glyph != self.base_glyph) | (grey != self.base_grey)
        for colour in colours:
            dynamic |= colour != self.base_colour
        cells = np.flatnonzero(dynamic)

        def stack(items, channel):
            if not items:
                return np.zeros((0, cells.size), np.uint8)
            return np.stack([f[channel].ravel()[cells] for f in items]).astype(np.uint8)

        plan = ascii_renderer.reveal_plan(self.layout.rows, self.layout.cols, s.reveal_duration,
                                          self.layout.cell_w, self.layout.cell_h)

        def colour_stack(items):
            if not items:
                return np.zeros((0, cells.size), np.uint8)
            return np.stack([c.ravel()[cells] for c in items]).astype(np.uint8)

        width, height = self.layout.size
        extras = {
            "tone": np.rint(self.tone * 255).astype(np.uint8),
            "textMask": text_mask(width, height, s.word, max(14, round(height / 96))),
            "tints": self.colours.palette_u16(),
            "baseColour": self.base_colour,
            "rampColour": colour_stack(colours[:n_ramp]),
            "loopColour": colour_stack(colours[n_ramp:]),
        }
        return Animation(s, self.layout, self.atlas, self.base_glyph, self.base_grey, cells,
                         stack(frames[:n_ramp], 0), stack(frames[:n_ramp], 1),
                         stack(frames[n_ramp:], 0), stack(frames[n_ramp:], 1), plan, extras, list(warnings))
