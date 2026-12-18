"""Photograph loading: EXIF orientation, alpha flattening and size limiting."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config

from . import cutout


class ImageLoadError(ValueError):
    pass


def load_image(source: str | Path | bytes, max_side: int = config.MAX_SOURCE_SIDE) -> np.ndarray:
    """Return a BGR uint8 array with the original aspect ratio preserved."""
    try:
        handle = io.BytesIO(source) if isinstance(source, bytes) else source
        with Image.open(handle) as im:
            if im.width * im.height > 60_000_000:
                raise ImageLoadError("The photograph is larger than 60 megapixels. Please resize it.")
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                flat = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                im = Image.alpha_composite(flat, rgba)
            rgb = np.array(im.convert("RGB"))
    except ImageLoadError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageLoadError("That file is not a readable image (use JPG, PNG or WebP).") from exc

    h, w = rgb.shape[:2]
    if min(h, w) < 200:
        raise ImageLoadError("The photograph is too small: each side needs at least 200 pixels.")
    scale = max_side / max(h, w)
    if scale < 1:
        rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cutout.clean(bgr, config.REMOVE_HALO) if cutout.is_cutout(bgr) else bgr
