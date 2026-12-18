"""PNG, TXT, GIF and MP4 export."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import ascii_renderer
from .animation_engine import Animation
from .character_mapper import GlyphAtlas

BLACK_LEAD = 0.5  # seconds of empty canvas before the reveal
FADE_OUT = 0.7


def export_png(anim: Animation, path: Path, scale: int = 2) -> Path:
    """High-resolution still: glyphs are re-rendered, not upscaled."""
    s, lay = anim.settings, anim.layout
    scale = max(1, min(scale, 6000 // max(lay.size)))
    atlas = GlyphAtlas(s.palette_chars(), lay.cell_w * scale, lay.cell_h * scale, s.char_size, s.char_spacing, s.glow)
    image = ascii_renderer.render(anim.base_glyph, anim.base_grey, atlas.alpha)
    Image.fromarray(image).save(path, compress_level=6)
    return path


def export_txt(anim: Animation, path: Path) -> Path:
    path.write_text(ascii_renderer.to_text(anim.base_glyph, anim.atlas.chars), encoding="utf-8")
    return path


def frames(anim: Animation, fps: float, include_reveal: bool, loops: int = 1, fade_out: bool = False):
    """Yield greyscale frames of the whole sequence at ``fps``."""
    source_fps = anim.fps
    n_loop, n_ramp = len(anim.loop_glyph), len(anim.ramp_glyph)
    if include_reveal:
        blank = np.zeros((anim.layout.size[1], anim.layout.size[0]), np.uint8)
        for _ in range(round(BLACK_LEAD * fps)):
            yield blank
        for i in range(round(anim.settings.reveal_duration * fps)):
            yield ascii_renderer.render_reveal(anim.base_glyph, anim.base_grey, anim.atlas.alpha,
                                               anim.plan, i / fps)
        for i in range(round(n_ramp / source_fps * fps)):
            yield anim.image(*anim.grid(int(i * source_fps / fps), ramp=True))
    if n_loop:
        count = max(1, round(n_loop / source_fps * fps))
    else:
        count = max(1, round(anim.settings.duration * fps))
    last = None
    for loop in range(loops):
        for i in range(count):
            # spread the frames evenly over the loop so that it still closes exactly
            last = anim.image(*anim.grid(int(i * max(n_loop, 1) / count)))
            yield last
    if fade_out and include_reveal and last is not None:
        steps = round(FADE_OUT * fps)
        for i in range(1, steps + 1):
            yield (last * (1 - i / steps)).astype(np.uint8)


def _count_frames(anim: Animation, fps: float, include_reveal: bool, loops: int, fade_out: bool) -> int:
    n_loop = len(anim.loop_glyph)
    body = max(1, round(n_loop / anim.fps * fps)) if n_loop else max(1, round(anim.settings.duration * fps))
    total = body * loops
    if include_reveal:
        total += round(BLACK_LEAD * fps) + round(anim.settings.reveal_duration * fps)
        total += round(len(anim.ramp_glyph) / anim.fps * fps)
        total += round(FADE_OUT * fps) if fade_out else 0
    return total


def _resize(frame: np.ndarray, size: tuple) -> np.ndarray:
    if (frame.shape[1], frame.shape[0]) == size:
        return frame
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _target_size(anim: Animation, width: int) -> tuple:
    w, h = anim.layout.size
    width = min(width, w)
    return width - width % 2, round(h * width / w / 2) * 2


def export_gif(anim: Animation, path: Path, width: int = 900, fps: int = 15, include_reveal: bool = True,
               progress=lambda fraction, message: None) -> Path:
    fps = max(5, min(fps, 25))
    delay = max(2, round(100 / fps))  # GIF delays are whole hundredths of a second
    fps = 100 / delay
    size = _target_size(anim, width)
    total = _count_frames(anim, fps, include_reveal, 1, True)
    levels = 24
    palette = [v for i in range(256) for v in [round(min(i, levels - 1) * 255 / (levels - 1))] * 3]

    def images():
        for i, frame in enumerate(frames(anim, fps, include_reveal, 1, fade_out=True)):
            if i % 5 == 0:
                progress(i / total, "Encoding GIF")
            small = _resize(frame, size)
            indexed = ((small.astype(np.uint16) * (levels - 1) + 127) // 255).astype(np.uint8)
            image = Image.frombytes("P", size, indexed.tobytes())
            image.putpalette(palette)
            yield image

    sequence = images()
    first = next(sequence)
    first.save(path, save_all=True, append_images=sequence, duration=delay * 10, loop=0,
               optimize=False, disposal=1)
    return path


def export_mp4(anim: Animation, path: Path, width: int = 1440, fps: int = 30, loops: int = 2,
               include_reveal: bool = True, progress=lambda fraction, message: None) -> Path:
    fps = max(10, min(fps, 60))
    size = _target_size(anim, width)
    total = _count_frames(anim, fps, include_reveal, loops, False)
    sequence = frames(anim, fps, include_reveal, loops)
    try:
        import imageio_ffmpeg
    except ImportError:
        return _export_mp4_opencv(sequence, path, size, fps, total, progress)

    writer = imageio_ffmpeg.write_frames(
        str(path), size, pix_fmt_in="gray", pix_fmt_out="yuv420p", fps=fps, codec="libx264",
        macro_block_size=2, output_params=["-crf", "19", "-preset", "medium", "-movflags", "+faststart"])
    writer.send(None)
    try:
        for i, frame in enumerate(sequence):
            writer.send(np.ascontiguousarray(_resize(frame, size)))
            if i % 10 == 0:
                progress(i / total, "Encoding MP4")
    finally:
        writer.close()
    return path


def _export_mp4_opencv(sequence, path, size, fps, total, progress) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("MP4 export is unavailable. Install it with: pip install imageio-ffmpeg")
    try:
        for i, frame in enumerate(sequence):
            writer.write(cv2.cvtColor(_resize(frame, size), cv2.COLOR_GRAY2BGR))
            if i % 10 == 0:
                progress(i / total, "Encoding MP4")
    finally:
        writer.release()
    return path
