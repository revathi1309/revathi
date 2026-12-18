"""Turns the photograph into a "tone map": how bright each spot of the artwork is."""
from __future__ import annotations

import cv2
import numpy as np

from config import Settings


def resize_float(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    interp = cv2.INTER_AREA if size[0] < img.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(img.astype(np.float32), size, interpolation=interp)


def _stretch(lum: np.ndarray, region: np.ndarray, lo_pct: float, hi_pct: float) -> np.ndarray:
    values = lum[region]
    if values.size < 50:
        return lum
    lo, hi = np.percentile(values, (lo_pct, hi_pct))
    return np.clip((lum - lo) / max(hi - lo, 0.05), 0, 1)


def _soft(mask: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)


def local_contrast(lum: np.ndarray, sigma: float) -> np.ndarray:
    mean = cv2.GaussianBlur(lum, (0, 0), sigma)
    var = cv2.GaussianBlur((lum - mean) ** 2, (0, 0), sigma)
    return (lum - mean) / (np.sqrt(var) + 0.04)


def tone_map(bgr: np.ndarray, masks: dict, mattes: dict, size: tuple[int, int], s: Settings) -> np.ndarray:
    """Float image in [0, 1] of ``size`` (width, height); background is exactly 0."""
    w, h = size
    img = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    lum = gray.astype(np.float32) / 255
    lum = 0.55 * lum + 0.45 * clahe.astype(np.float32) / 255

    def region(name):
        return cv2.resize(masks[name].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

    hair_a = resize_float(mattes["hair"], size)
    person_a = resize_float(mattes["person"], size)
    face = region("face") | region("ears")
    cell = w / s.columns  # pixels per character

    # --- clothing and everything else
    body = _stretch(lum, (person_a > 0.5) & (hair_a < 0.3) & ~face, 1, 99.3)
    tone = 0.03 + 0.88 * np.power(body, 1.08)

    # --- face: open up the shadows, keep highlights from clipping
    face_t = _stretch(lum, face, 0.8, 99.6)
    face_t = 0.015 + 0.93 * np.power(face_t, 1.45)
    face_soft = _soft(face, cell * 0.8)
    tone = tone * (1 - face_soft) + face_t * face_soft

    # --- eyes, brows, lips: extra local contrast so they survive the grid
    features = region("features")
    if features.any():
        k = 2 * max(1, int(cell)) + 1
        zone = _soft(cv2.dilate(features.astype(np.uint8), np.ones((k, k), np.uint8)), cell)
        punch = local_contrast(lum, cell * 2.2)
        tone += zone * np.clip(punch * 0.13, -0.26, 0.16) * s.detail

    # --- hair: dark, but every strand highlight stays visible
    hair_t = _stretch(lum, hair_a > 0.6, 2, 99.3)
    strands = np.clip(local_contrast(lum, cell * 1.2), -2, 2)
    hair_t = 0.07 + 0.66 * np.power(hair_t, 1.05) + 0.085 * strands * s.detail
    hair_w = np.clip(hair_a * 1.15, 0, 1) * (1 - _soft(face, cell * 0.4))
    tone = tone * (1 - hair_w) + np.clip(hair_t, 0.03, 1) * hair_w

    # --- global detail enhancement (unsharp mask at character scale)
    blur = cv2.GaussianBlur(tone, (0, 0), cell * 0.9)
    tone = tone + (tone - blur) * 0.55 * s.detail

    # --- user controls
    tone = np.clip((tone - 0.45) * s.contrast + 0.45 + s.brightness, 0, 1)
    tone = np.power(tone, 1.0 / s.gamma)
    return (tone * np.clip(person_a, 0, 1)).astype(np.float32)


def orientation_field(tone: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Dominant strand direction from the structure tensor.

    Returns the doubled angle as a 2-channel (cos, sin) image, which can be
    interpolated safely, and a coherence map in [0, 1].
    """
    gx = cv2.Scharr(tone, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(tone, cv2.CV_32F, 0, 1)
    sigma = max(1.0, cell * 1.3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    diff, cross = jxx - jyy, 2 * jxy
    mag = np.sqrt(diff * diff + cross * cross)
    coherence = mag / (jxx + jyy + 1e-6)
    # strands run perpendicular to the dominant gradient: negate the doubled angle
    double = np.dstack((-diff / (mag + 1e-6), -cross / (mag + 1e-6))).astype(np.float32)
    return double, coherence.astype(np.float32)
