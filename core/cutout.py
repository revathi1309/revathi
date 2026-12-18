"""Support for photographs whose background has already been removed (to black).

Background-removal tools tend to leave a smooth, hazy halo around hair and a few
bright specks on the outline. Real hair has fine texture and the halo does not,
so flat, dull pixels reachable from the black background are removed.
"""
from __future__ import annotations

import cv2
import numpy as np

BLACK = 14  # a channel maximum below this counts as removed background


def is_cutout(bgr: np.ndarray) -> bool:
    """True when both upper corners and most of the upper sides are black.

    The middle of the top edge is ignored: hair often touches it.
    """
    h, w = bgr.shape[:2]
    patches = [bgr[: h // 8, : w // 8], bgr[: h // 8, -(w // 8):],
               bgr[: h // 2, :4], bgr[: h // 2, -4:]]
    return all(float((p.max(2) < BLACK).mean()) > 0.95 for p in patches)


def _connected_to_border(region: np.ndarray) -> np.ndarray:
    """Pixels of ``region`` that reach the top or the sides of the picture."""
    _, labels = cv2.connectedComponents(region.astype(np.uint8), connectivity=4)
    h = region.shape[0]
    edge = np.concatenate([labels[0], labels[: h // 2, 0], labels[: h // 2, -1]])
    ids = np.unique(edge)
    return np.isin(labels, ids[ids > 0])


def background(bgr: np.ndarray) -> np.ndarray:
    """Removed background: black areas connected to the border."""
    return _connected_to_border(bgr.max(2) < BLACK)


def clean(bgr: np.ndarray, remove_halo: bool = True) -> np.ndarray:
    """Paint the halo and outline specks black."""
    w = bgr.shape[1]
    black = bgr.max(2) < BLACK
    grey = cv2.cvtColor(cv2.medianBlur(bgr, 3), cv2.COLOR_BGR2GRAY).astype(np.float32)
    # averages use figure pixels only, so the step down to black is not "texture"
    solid = (~black).astype(np.float32)

    def blur(a, sigma):
        return cv2.GaussianBlur(a * solid, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(solid, (0, 0), sigma), 1e-3)

    texture = blur(np.abs(grey - blur(grey, 1.6)), 3.5)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    depth = cv2.distanceTransform((~black).astype(np.uint8), cv2.DIST_L2, 5)

    # the haze is a dull mid-dark grey: darker pixels are the inside of the hair
    value, saturation = hsv[..., 2], hsv[..., 1]
    flat = (texture < 2.8) & (value > 30) & (value < 135) & (saturation < 130) & (depth < 0.07 * w)
    rim = (depth < 4) & (value < 150)
    halo = _connected_to_border(black | flat | rim) & ~black

    # drop the crumbs left outside the silhouette, keep the main figure
    fg = (~black & ~halo).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    crumbs = np.isin(labels, np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < bgr.shape[0] * w // 1500))
    remove = (halo | crumbs | ((fg == 0) & (depth < 0.07 * w) & halo)) & ~black

    if not remove_halo:  # keep every flyaway strand; only fix the colour spill below
        remove[:] = False

    # feathered edge, so the hair outline does not look clipped
    keep = 1 - cv2.GaussianBlur(remove.astype(np.float32), (0, 0), max(1.0, w / 600))
    keep[remove] = 0
    out = bgr.astype(np.float32) * keep[..., None]
    out = np.rint(out).astype(np.uint8)

    # bright green spill left on the outline by a removed green backdrop
    b, g, r = (out[..., i].astype(np.int16) for i in range(3))
    spill = (depth < 0.012 * w) & (g > 100) & (g > np.maximum(b, r) * 3 // 2)
    out[..., 1] = np.where(spill, np.maximum(b, r), g).astype(np.uint8)
    return out
