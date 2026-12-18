"""Soft alpha mattes for hair and the person, plus manual corrections."""
from __future__ import annotations

import cv2
import numpy as np

from . import cutout


def _kernel(radius: int) -> np.ndarray:
    size = 2 * max(1, int(radius)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _local_mean(img: np.ndarray, weight: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalised Gaussian average of ``img`` over the pixels selected by ``weight``."""
    num = cv2.GaussianBlur(img * weight[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)[..., None], den


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    size = (2 * radius + 1, 2 * radius + 1)
    mean = lambda a: cv2.boxFilter(a, cv2.CV_32F, size)  # noqa: E731
    mg, ms = mean(guide), mean(src)
    a = (mean(guide * src) - mg * ms) / (mean(guide * guide) - mg * mg + eps)
    b = ms - a * mg
    return mean(a) * guide + mean(b)


def matte(bgr: np.ndarray, mask: np.ndarray, band: int) -> np.ndarray:
    """Soft alpha for ``mask``.

    Inside a narrow band around the boundary every pixel is projected onto the
    line between the local foreground and local background colours, which
    recovers loose strands and removes background that leaked into the mask.
    """
    img = bgr.astype(np.float32) / 255.0
    m = mask.astype(np.uint8)
    sure_fg = cv2.erode(m, _kernel(band // 2))
    near = cv2.dilate(m, _kernel(band))
    sure_bg = 1 - near
    unknown = (near > 0) & (sure_fg == 0)

    fg, fg_w = _local_mean(img, sure_fg.astype(np.float32), band * 1.5)
    bg, bg_w = _local_mean(img, sure_bg.astype(np.float32), band * 1.5)
    diff = fg - bg
    dist2 = (diff * diff).sum(-1)
    alpha_colour = np.clip(((img - bg) * diff).sum(-1) / np.maximum(dist2, 1e-6), 0, 1)

    hard = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(0.8, band / 8))
    # Trust colour only where both sides are known and clearly different.
    trust = np.clip((np.sqrt(dist2) - 0.08) / 0.22, 0, 1) * ((fg_w > 0.02) & (bg_w > 0.02))
    alpha = np.where(unknown, trust * alpha_colour + (1 - trust) * hard, sure_fg.astype(np.float32))

    guide = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    refined = guided_filter(guide, alpha.astype(np.float32), max(2, band // 4), 1e-4)
    alpha = np.where(unknown, 0.5 * alpha + 0.5 * refined, alpha)
    return np.clip(alpha, 0, 1).astype(np.float32)


def apply_corrections(hair: np.ndarray, add: np.ndarray | None, remove: np.ndarray | None) -> np.ndarray:
    out = hair.copy()
    if add is not None:
        out |= add
    if remove is not None:
        out &= ~remove
    return out


def build_mattes(bgr: np.ndarray, masks: dict, add=None, remove=None) -> dict:
    """Return float mattes: ``hair``, ``person`` and ``protect`` (never moves)."""
    h, w = bgr.shape[:2]
    band = max(6, round(w * 0.011))
    solid = masks["face"] | masks["ears"] | masks["earrings"]
    hair_hard = apply_corrections(masks["hair"], add, remove)

    # pixels the user painted as hair override the face protection
    locked = solid if add is None else solid & ~add
    hair = matte(bgr, hair_hard, band)
    hair[locked] = 0
    person_hard = (masks["person"] | hair_hard)
    if remove is not None:
        person_hard = person_hard | (remove & masks["person"])
    person = np.maximum(matte(bgr, person_hard, band), hair)
    hair = np.minimum(hair, person)
    if cutout.is_cutout(bgr):  # nothing exists where the background was already removed
        gone = cv2.GaussianBlur(cutout.background(bgr).astype(np.float32), (0, 0), 0.8)
        hair, person = hair * (1 - gone), person * (1 - gone)
    if remove is not None:
        hair[remove] = 0
    if add is not None:
        hair[add] = 1
        person[add] = 1

    # Static regions: face, ears, earrings, necklace and neck.
    protect = solid | masks["necklace"] | masks["neck"]
    protect = cv2.dilate(protect.astype(np.uint8), _kernel(max(1, w // 600)))
    protect[cv2.dilate(masks["earrings"].astype(np.uint8), _kernel(w // 200)) > 0] = 1
    if add is not None:
        protect[add] = 0  # the user explicitly called these pixels hair
    protect = cv2.GaussianBlur(protect.astype(np.float32), (0, 0), max(0.8, w / 900))
    protect[locked] = 1
    return {"hair": hair, "person": person, "protect": np.clip(protect, 0, 1)}
