"""Human parsing.

Two pretrained SegFormer models are combined because neither is enough alone:

* a CelebAMask-HQ face parser (run on a head crop) gives skin, eyes, brows,
  lips, ears, earrings, necklace and neck;
* a clothes / human parser (run on the whole photo) follows long hair far below
  the head and labels clothing and arms.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

import config

log = logging.getLogger(__name__)

_MODELS: dict = {}
_LOCK = threading.Lock()

# face-parsing label ids
FP_FEATURES = (2, 3, 4, 5, 6, 7, 10, 11, 12)
FP_FACE = (1,) + FP_FEATURES
FP_EARS, FP_HAIR, FP_EARRING, FP_NECKLACE, FP_NECK, FP_CLOTH = (8, 9), 13, 15, 16, 17, 18
# clothes parser label ids
CP_HAIR, CP_FACE = 2, 11
CP_CLOTHES = (1, 4, 5, 6, 7, 8, 9, 10, 16, 17)
CP_LIMBS = (12, 13, 14, 15)

MASK_NAMES = ("hair", "face", "features", "ears", "earrings", "necklace", "neck", "cloth", "body", "person")


@dataclass
class Segmentation:
    """Boolean masks at the photograph's resolution."""

    masks: dict
    method: str
    warnings: list = field(default_factory=list)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.masks[name]


def _load(name: str):
    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    with _LOCK:
        if name not in _MODELS:
            processor = SegformerImageProcessor.from_pretrained(name)
            model = SegformerForSemanticSegmentation.from_pretrained(name).eval()
            _MODELS[name] = (processor, model)
    torch.set_grad_enabled(False)
    return _MODELS[name]


def _infer(name: str, rgb: np.ndarray, size: int) -> np.ndarray:
    import torch

    processor, model = _load(name)
    inputs = processor(images=rgb, size={"height": size, "width": size}, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        h, w = rgb.shape[:2]
        # Upsample at a bounded size, then enlarge the label map: far less memory.
        scale = min(1.0, 1024 / max(h, w))
        logits = torch.nn.functional.interpolate(
            logits, size=(round(h * scale), round(w * scale)), mode="bilinear", align_corners=False
        )
        labels = logits.argmax(1)[0].numpy().astype(np.uint8)
    return cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)


def _head_box(coarse: np.ndarray) -> tuple[int, int, int, int]:
    """Square crop around the face, generous enough for the face parser."""
    h, w = coarse.shape
    face = (coarse == CP_FACE).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(face)
    if count < 2:
        return 0, 0, w, h
    x, y, fw, fh = stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]), :4]
    side = int(max(fw, fh) * 2.6)
    cx, cy = x + fw // 2, y + int(fh * 0.75)
    return max(0, cx - side // 2), max(0, cy - side // 2), min(w, cx + side // 2), min(h, cy + side // 2)


def _face_boxes(coarse: np.ndarray) -> list:
    """One crop per person.

    Faces that touch arrive as a single blob, so it is eroded step by step until
    it falls apart into two comparably large pieces.
    """
    h, w = coarse.shape
    face = (coarse == CP_FACE).astype(np.uint8)
    for fraction in (0.0, 0.02, 0.035, 0.05):
        radius = int(fraction * w)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        eroded = cv2.erode(face, kernel)
        count, _, stats, _ = cv2.connectedComponentsWithStats(eroded)
        parts = [stats[i] for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 0.2 * eroded.sum()]
        if len(parts) >= 2:
            boxes = []
            for x, y, fw, fh, _ in parts:
                side = int((max(fw, fh) + 2 * radius) * 1.7)
                cx, cy = x + fw // 2, y + fh // 2
                boxes.append((max(0, cx - side // 2), max(0, cy - side // 2),
                              min(w, cx + side // 2), min(h, cy + side // 2)))
            return boxes
    return [_head_box(coarse)]


def segment_with_models(bgr: np.ndarray) -> Segmentation:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    coarse = _infer(config.CLOTHES_MODEL, rgb, 768)
    crops = []
    for x0, y0, x1, y1 in _face_boxes(coarse):
        fine = np.zeros(coarse.shape, np.uint8)
        fine[y0:y1, x0:x1] = _infer(config.FACE_MODEL, rgb[y0:y1, x0:x1], 512)
        crops.append(fine)

    def fp(*ids):
        return np.logical_or.reduce([np.isin(fine, ids) for fine in crops])

    def cp(*ids):
        return np.isin(coarse, ids)

    face = fp(*FP_FACE)
    features = fp(*FP_FEATURES)
    ears = fp(*FP_EARS)
    earrings = fp(FP_EARRING)
    necklace = fp(FP_NECKLACE)
    neck = fp(FP_NECK) & ~cp(CP_HAIR)

    # the face parser sometimes calls a beard "hair": not where a face is known to be
    hair = (cp(CP_HAIR) | (fp(FP_HAIR) & ~cp(CP_FACE))) & ~(face | ears | earrings | necklace)
    hair &= ~(neck & ~cp(CP_HAIR))
    cloth = (cp(*CP_CLOTHES) | (fp(FP_CLOTH) & (coarse != 0))) & ~hair & ~face
    person = (coarse != 0) | face | ears | earrings | hair
    body = person & ~hair & ~face & ~ears & ~earrings

    masks = dict(hair=hair, face=face, features=features, ears=ears, earrings=earrings,
                 necklace=necklace, neck=neck, cloth=cloth, body=body, person=person)
    result = Segmentation(masks, "SegFormer face parsing + human parsing")
    if hair.mean() < 0.005:
        result.warnings.append("Very little hair was detected. Add it with the hair mask editor.")
    if face.mean() < 0.005:
        result.warnings.append("No clear face was detected; face protection may be incomplete.")
    return result


def segment_fallback(bgr: np.ndarray) -> Segmentation:
    """Rough colour-based segmentation for when the models cannot be loaded."""
    h, w = bgr.shape[:2]
    scale = 480 / max(h, w)
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    mask = np.zeros((sh, sw), np.uint8)
    cv2.grabCut(small, mask, (int(sw * .05), int(sh * .03), int(sw * .9), int(sh * .96)),
                np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    person = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    person = cv2.resize(person.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycc, (50, 135, 80), (255, 180, 130)) > 0
    upper = np.zeros((h, w), bool)
    upper[: int(h * .65), int(w * .15): int(w * .85)] = True
    face = skin & person & upper
    face[int(h * .55):] = False
    dark = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < 70
    hair = cv2.morphologyEx((dark & person & ~face).astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8)) > 0
    empty = np.zeros((h, w), bool)
    masks = dict(hair=hair, face=face, features=empty, ears=empty, earrings=empty, necklace=empty,
                 neck=empty, cloth=person & ~hair & ~face, body=person & ~hair & ~face, person=person)
    return Segmentation(masks, "colour fallback (GrabCut)", [
        "The pretrained models could not be loaded, so segmentation is approximate. "
        "Please check the hair mask and correct it in the editor."])


def segment(bgr: np.ndarray) -> Segmentation:
    try:
        return segment_with_models(bgr)
    except Exception:  # missing packages, no network on first run, out of memory ...
        log.exception("Model segmentation failed; using the fallback")
        return segment_fallback(bgr)
