import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from core.animation_engine import PortraitAnimator  # noqa: E402
from core.segmentation import MASK_NAMES, Segmentation  # noqa: E402

FAST = {"output_width": 720, "columns": 120, "duration": 2, "fps": 12, "reveal_duration": 1.5}


def synthetic_portrait():
    """A drawn head with hanging hair, so most tests need no neural network."""
    import cv2

    h, w = 640, 600
    bgr = np.full((h, w, 3), (60, 130, 60), np.uint8)
    hair, face, body = (np.zeros((h, w), np.uint8) for _ in range(3))
    cv2.ellipse(hair, (300, 230), (150, 170), 0, 0, 360, 1, -1)
    cv2.rectangle(hair, (150, 230), (450, 520), 1, -1)
    cv2.ellipse(face, (300, 250), (85, 115), 0, 0, 360, 1, -1)
    cv2.rectangle(body, (90, 460), (510, 640), 1, -1)
    cv2.rectangle(body, (265, 340), (335, 470), 1, -1)
    hair[(face > 0) | ((body > 0) & (np.arange(w)[None, :] > 200) & (np.arange(w)[None, :] < 400))] = 0
    bgr[body > 0] = (40, 30, 180)
    stripes = (40 + 35 * np.sin(np.arange(w) / 3.0)).astype(np.uint8)
    bgr[hair > 0] = np.repeat(stripes[None, :, None], h, 0).repeat(3, 2)[hair > 0]
    bgr[face > 0] = (110, 150, 200)
    for x in (265, 335):
        cv2.circle(bgr, (x, 225), 10, (20, 20, 20), -1)
    cv2.ellipse(bgr, (300, 310), (30, 9), 0, 0, 360, (60, 60, 150), -1)

    masks = {name: np.zeros((h, w), bool) for name in MASK_NAMES}
    masks["hair"], masks["face"] = hair > 0, face > 0
    masks["body"] = masks["cloth"] = (body > 0) & (face == 0) & (hair == 0)
    masks["person"] = masks["hair"] | masks["face"] | masks["body"]
    return bgr, Segmentation(masks, "synthetic")


@pytest.fixture(scope="session")
def portrait():
    return synthetic_portrait()


@pytest.fixture(scope="session")
def animator(portrait):
    return PortraitAnimator(*portrait, config.Settings.from_dict(FAST))


@pytest.fixture(scope="session")
def animation(animator):
    return animator.build()


@pytest.fixture(scope="session")
def reference():
    """The real photograph with real model segmentation (skipped if unavailable)."""
    from core.image_loader import load_image
    from core.segmentation import segment_with_models

    if not config.REFERENCE_PHOTO.exists():
        pytest.skip("reference photograph is not present")
    bgr = load_image(config.REFERENCE_PHOTO)
    try:
        seg = segment_with_models(bgr)
    except (ImportError, OSError) as exc:
        pytest.skip(f"pretrained models unavailable: {exc}")
    return bgr, seg
