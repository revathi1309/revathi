import cv2
import numpy as np

from core import cutout
from core.hair_mask import build_mattes


def test_manual_corrections_change_the_matte(portrait):
    bgr, seg = portrait
    add, remove = np.zeros(bgr.shape[:2], bool), np.zeros(bgr.shape[:2], bool)
    add[40:70, 20:50] = True  # paint hair onto empty background
    remove[400:480, 150:220] = True  # take some hair away
    auto = build_mattes(bgr, seg.masks)
    edited = build_mattes(bgr, seg.masks, add, remove)
    assert auto["hair"][add].max() == 0 and edited["hair"][add].min() == 1
    assert auto["hair"][remove].mean() > 0.9 and edited["hair"][remove].max() == 0
    assert edited["person"][add].min() == 1


def test_removed_background_halo_is_cleaned():
    rng = np.random.default_rng(1)
    bgr = np.zeros((600, 600, 3), np.uint8)
    bgr[200:400, 200:250] = 60  # flat haze left by a background remover
    bgr[200:400, 250:400] = rng.integers(30, 110, (200, 150, 1), dtype=np.uint8)  # textured hair
    assert cutout.is_cutout(bgr)
    cleaned = cutout.clean(bgr)
    assert cleaned[220:380, 205:235].max() == 0
    assert (cleaned[220:380, 270:380].max(2) > 0).mean() > 0.95
    assert not cutout.is_cutout(np.full((300, 300, 3), 120, np.uint8))


def test_reference_hair_is_found_and_excludes_face(reference):
    bgr, seg = reference
    h, w = bgr.shape[:2]
    mattes = build_mattes(bgr, seg.masks)
    hair, protect = mattes["hair"], mattes["protect"]

    assert 0.08 < (hair > 0.5).mean() < 0.4
    assert np.nonzero((hair > 0.5).any(1))[0].max() > 0.70 * h, "the waist-length hair must be included"
    for name in ("face", "earrings"):
        assert seg[name].any(), name
        assert (hair[seg[name]] > 0.3).mean() < 0.01, f"hair overlaps {name}"
        assert protect[seg[name]].mean() > 0.95
    assert hair[: h // 4, : w // 10].max() < 0.05, "background must not be treated as hair"
    assert mattes["person"][: h // 4, : w // 10].max() < 0.05


def test_reference_features_are_detected(reference):
    _, seg = reference
    for name in ("features", "neck", "cloth", "ears"):
        assert seg[name].sum() > 200, name
    count, _ = cv2.connectedComponents(seg["earrings"].astype(np.uint8))
    assert count - 1 >= 2
