import io

import numpy as np
import pytest
from PIL import Image

import config
from core import ascii_renderer
from core.character_mapper import CharacterMapper, GlyphAtlas
from core.image_loader import ImageLoadError, load_image


def encoded(width, height, fmt="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 100, 50)).save(buffer, fmt)
    return buffer.getvalue()


def test_loader_keeps_aspect_ratio_and_limits_size():
    image = load_image(encoded(3000, 1500, "JPEG"), max_side=1200)
    assert image.shape == (600, 1200, 3)


@pytest.mark.parametrize("data", [b"not an image", encoded(50, 50)])
def test_loader_rejects_bad_input(data):
    with pytest.raises(ImageLoadError):
        load_image(data)


def test_grid_keeps_the_photo_aspect_ratio(portrait, animator):
    bgr, _ = portrait
    width, height = animator.layout.size
    assert width / height == pytest.approx(bgr.shape[1] / bgr.shape[0], rel=0.02)


def test_background_is_pure_black(animator):
    assert animator.tone[:20, :20].max() == 0
    assert animator.base_grey[:3, :3].max() == 0


def test_brighter_tone_gives_brighter_cells():
    atlas = GlyphAtlas(config.PALETTES["reference"], 7, 10)
    mapper = CharacterMapper(atlas, 20, 20)
    means = []
    for level in (0.0, 0.1, 0.3, 0.6, 0.9):
        glyph, grey = mapper.map(np.full((20, 20), level, np.float32))
        means.append(ascii_renderer.render(glyph, grey, atlas.alpha).mean())
    assert means[0] == 0
    assert all(a < b for a, b in zip(means, means[1:]))


def test_mapping_is_stable(animator):
    again = animator._map(animator.tone, animator.orient, animator.coherence)
    assert np.array_equal(again[0], animator.base_glyph)
    assert np.array_equal(again[1], animator.base_grey)


def test_settings_are_validated():
    s = config.Settings.from_dict({"columns": 10_000, "gamma": "nan", "fps": "abc", "hair_enabled": "false",
                                   "palette": "custom", "custom_palette": "    ", "unknown": 1})
    assert s.columns == config.LIMITS["columns"][1]
    assert s.gamma == 1.0 and s.fps == 30 and s.hair_enabled is False
    assert s.palette_chars() == config.PALETTES["reference"]
