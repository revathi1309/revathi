import numpy as np

import config
from core import ascii_renderer
from core.animation_engine import PortraitAnimator

from conftest import FAST


def jacobian(wind, u):
    dx, dy = wind.displacement(u)
    x, y = wind.xx - dx, wind.yy - dy
    return np.gradient(x, axis=1) * np.gradient(y, axis=0) - np.gradient(x, axis=0) * np.gradient(y, axis=1)


def test_frame_at_rest_equals_the_portrait(animator):
    frame, _ = animator.hair_frame(0.3, envelope=0.0)
    assert np.abs(frame - animator.tone).max() < 1e-3


def test_wind_is_periodic(animator):
    a, b = animator.wind.displacement(0.0), animator.wind.displacement(1.0)
    assert np.abs(a[0] - b[0]).max() < 0.02 and np.abs(a[1] - b[1]).max() < 0.02


def test_roots_stay_still_and_ends_move(animator):
    hair = animator.alpha > 0.5
    ys = np.nonzero(hair)[0]
    top, bottom = ys.min(), ys.max()
    band = (bottom - top) // 6
    moves = np.stack([np.hypot(*animator.wind.displacement(u)) for u in np.linspace(0, 1, 16, endpoint=False)])
    spread = moves.max(0) - moves.min(0)
    roots = spread[top:top + band][hair[top:top + band]].mean()
    ends = spread[bottom - band:bottom][hair[bottom - band:bottom]].mean()
    assert ends > 4 * roots and ends > 2


def test_sections_move_independently(animator):
    hair = animator.alpha > 0.5
    traces = []
    _, xs = np.nonzero(hair)
    y = int(animator.wind.h * 0.7)
    for x in (np.percentile(xs, 10), np.percentile(xs, 90)):
        x = int(x)
        traces.append([animator.wind.displacement(u)[0][y, x] for u in np.linspace(0, 1, 24, endpoint=False)])
    assert np.corrcoef(traces)[0, 1] < 0.9


def test_warp_never_folds(animator):
    hair = animator.alpha > 0.3
    for u in np.linspace(0, 1, 12, endpoint=False):
        assert jacobian(animator.wind, u)[hair].min() > 0.25


def test_face_cells_never_change(animator, animation):
    locked = animator.locked
    assert locked.sum() > 100
    for i in range(len(animation.loop_glyph)):
        glyph, grey = animation.grid(i)
        assert np.array_equal(glyph[locked], animation.base_glyph[locked])
        assert np.array_equal(grey[locked], animation.base_grey[locked])


def test_hair_actually_moves_but_cells_outside_it_do_not(animator, animation):
    assert animation.cells.size > 100
    still = animator.alpha == 0
    import cv2

    far = cv2.erode(still.astype(np.uint8), np.ones((81, 81), np.uint8))
    far = cv2.resize(far, animator.grid_size, interpolation=cv2.INTER_NEAREST) > 0
    assert not np.isin(animation.cells, np.flatnonzero(far)).any()


def test_loop_has_no_visible_seam(animation):
    images = [animation.image(*animation.grid(i)).astype(np.float32) for i in range(len(animation.loop_glyph))]
    steps = [np.abs(images[i] - images[i - 1]).mean() for i in range(len(images))]
    assert steps[0] <= 1.5 * np.percentile(steps, 90)  # steps[0] is last -> first
    assert np.mean(steps) > 0.02


def test_wind_fades_in_from_the_still_portrait(animation):
    base = animation.image(animation.base_glyph, animation.base_grey).astype(np.float32)
    first = animation.image(*animation.grid(0, ramp=True)).astype(np.float32)
    assert np.abs(first - base).mean() < 0.3


def test_reveal_starts_black_and_ends_complete(animation):
    args = (animation.base_glyph, animation.base_grey, animation.atlas.alpha, animation.plan)
    assert ascii_renderer.render_reveal(*args, 0.0).max() == 0
    duration = animation.settings.reveal_duration
    half = ascii_renderer.render_reveal(*args, duration * 0.4)
    rows = np.nonzero(half.any(1))[0]
    assert rows.max() < 0.85 * half.shape[0], "reveal must progress from the top"
    complete = animation.image(animation.base_glyph, animation.base_grey)
    assert np.array_equal(ascii_renderer.render_reveal(*args, duration + 0.01), complete)


def test_hair_animation_can_be_disabled(portrait):
    anim = PortraitAnimator(*portrait, config.Settings.from_dict({**FAST, "hair_enabled": False})).build()
    assert anim.cells.size == 0 and len(anim.loop_glyph) == 0


def test_reference_photo_face_is_stable(reference):
    animator = PortraitAnimator(*reference, config.Settings.from_dict({"quality": "preview"}))
    face = animator.protect > 0.99
    for u in (0.0, 0.33, 0.71):
        frame, _ = animator.hair_frame(u)
        assert np.abs(frame - animator.tone)[face].max() < 1e-3
        assert jacobian(animator.wind, u)[animator.alpha > 0.3].min() > 0.25
