"""Wind displacement field for hair.

The field is defined on the tone-map grid and is exactly periodic in the loop
phase ``u`` in [0, 1): every temporal frequency is a whole number of cycles.

* Movement is weighted by the distance travelled *along the hair* from the
  roots (geodesic distance), so the scalp is still and the ends move most.
* Overlapping strand sections have their own phase, frequency and amplitude.
* Waves travel from root to tip; fine ripples add secondary strand motion.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from config import Settings

TAU = 2 * np.pi
BASE_PERIOD = 3.0  # seconds for one primary wave at speed 1


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def geodesic_from_roots(mask: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Shortest path length inside ``mask`` from ``seeds``; -1 where unreachable."""
    h, w = mask.shape
    index = np.full((h, w), -1, np.int64)
    n = int(mask.sum())
    index[mask] = np.arange(n)
    rows, cols, costs = [], [], []
    for dy, dx, cost in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)):
        a = index[max(0, -dy): h - max(0, dy), max(0, -dx): w - max(0, dx)]
        b = index[max(0, dy): h + min(0, dy), max(0, dx): w + min(0, dx)]
        ok = (a >= 0) & (b >= 0)
        rows.append(a[ok])
        cols.append(b[ok])
        costs.append(np.full(int(ok.sum()), cost))
    result = np.full((h, w), -1.0, np.float32)
    starts = index[seeds & mask]
    if n == 0 or starts.size == 0:
        return result
    graph = coo_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    dist = dijkstra(graph.tocsr(), directed=False, indices=starts, min_only=True)
    result[mask] = np.where(np.isfinite(dist), dist, -1)
    return result


def _fill_from_nearest(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    if known.all() or not known.any():
        return values
    iy, ix = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return values[iy, ix]


class WindField:
    def __init__(self, hair: np.ndarray, protect: np.ndarray, face: np.ndarray, s: Settings, seed: int = 11):
        self.s = s
        self.h, self.w = hair.shape
        h, w = self.h, self.w
        rng = np.random.default_rng(seed)
        solid_hair = hair > 0.35
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        if face.any():
            fy, fx = np.nonzero(face)
            face_top, face_bottom, centre = float(fy.min()), float(fy.max()), float(fx.mean())
        else:
            ys = np.nonzero(solid_hair)[0]
            face_top = float(ys.min()) if ys.size else h * 0.1
            face_bottom, centre = face_top + h * 0.3, w / 2
        face_h = max(face_bottom - face_top, h * 0.05)
        anchor_y = face_top + 0.30 * face_h

        # --- distance from the roots, computed on a small grid
        scale = min(1.0, 240 / w)
        small = (max(2, round(w * scale)), max(2, round(h * scale)))
        m = cv2.resize(solid_hair.astype(np.uint8), small, interpolation=cv2.INTER_NEAREST) > 0
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        seeds = m.copy()
        seeds[int(anchor_y * scale):] = False
        if not seeds.any() and m.any():
            top = np.nonzero(m)[0].min()
            seeds[top: top + 4] = m[top: top + 4]
        dist = geodesic_from_roots(m, seeds)
        dist = _fill_from_nearest(dist, dist >= 0) if (dist >= 0).any() else np.zeros_like(dist)
        dist = cv2.resize(np.maximum(dist, 0), (w, h), interpolation=cv2.INTER_LINEAR) / scale

        lowest = np.nonzero(solid_hair)[0].max() if solid_hair.any() else h - 1
        down = np.clip((yy - anchor_y) / max(lowest - anchor_y, 1), 0, 1)
        reach = max(float(np.percentile(dist[solid_hair], 98)) if solid_hair.any() else h, 1.0)
        along = np.clip(dist / reach, 0, 1)
        root = _smoothstep((0.45 * along + 0.55 * down - 0.02) / 0.88)

        # loose strands on the silhouette are freer than the dense interior
        inside = cv2.distanceTransform(solid_hair.astype(np.uint8), cv2.DIST_L2, 3)
        outer = 1 - np.clip(inside / (0.045 * w), 0, 1)
        flyaway = 0.14 * outer * _smoothstep((yy - face_top + 0.25 * face_h) / face_h)
        weight = np.clip(np.power(root, 1.15) * (0.85 + 0.3 * outer) + flyaway * (1 - root), 0, 1)

        # damp hair hugging the face and neck, then make the field continuous
        away = cv2.distanceTransform((protect < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        weight *= 0.3 + 0.7 * _smoothstep(away / (0.055 * w))
        known = hair > 0.05
        weight = _fill_from_nearest(weight, known)
        dist = _fill_from_nearest(dist, known)
        sigma = 0.022 * w
        weight = cv2.GaussianBlur(weight.astype(np.float32), (0, 0), sigma)
        dist = cv2.GaussianBlur(dist.astype(np.float32), (0, 0), sigma)
        self.xx, self.yy = xx, yy

        # The displacement is smooth, so it is evaluated on a coarse grid and
        # enlarged: many times faster than working per pixel.
        step = max(1.0, w / 300)
        self.low = (max(2, round(w / step)), max(2, round(h / step)))
        shrink = lambda a: cv2.resize(a, self.low, interpolation=cv2.INTER_AREA)  # noqa: E731
        self.weight = weight
        self.low_weight, self.low_dist = shrink(weight), shrink(dist)
        low_xx, low_yy = shrink(xx), shrink(yy)

        # --- strand sections: soft bands that follow the hair downwards
        spread = low_xx - centre - 0.02 * w * np.sin(low_yy / (0.11 * h))
        centres = np.linspace(-0.36, 0.36, 9) * w
        bases = np.stack([np.exp(-((spread - c) / (0.075 * w)) ** 2) for c in centres]).astype(np.float32)
        self.bases = bases / np.maximum(bases.sum(0, keepdims=True), 1e-6)

        n = len(centres)
        self.primary = max(1, round(s.duration * s.wind_speed / BASE_PERIOD))
        # neighbours differ, but not so much that the hair between them folds
        self.sec_phase = np.arange(n) * 1.25 + rng.uniform(-0.5, 0.5, n)
        self.sec_amp = rng.uniform(0.75, 1.25, n)
        self.sec_cycles = self.primary + (np.arange(n) % 3 == 1)
        self.sec_length = rng.uniform(0.30, 0.40, n) * h
        # fine strand noise: smooth in space, two phases blended
        def noise(cell):
            gw, gh = int(w / cell) + 3, int(h / (cell * 3)) + 3
            grid = rng.uniform(0, 4.0, (gh, gw)).astype(np.float32)
            return cv2.resize(grid, self.low, interpolation=cv2.INTER_CUBIC)

        self.ripple_phase = noise(0.07 * w)
        self.ripple_phase2 = noise(0.11 * w)
        self.travel = (low_xx * np.cos(np.radians(s.wind_direction))
                       - low_yy * np.sin(np.radians(s.wind_direction))).astype(np.float32) / w

        theta = np.radians(s.wind_direction)
        self.dir = (float(np.cos(theta)), float(-np.sin(theta)))  # image y points down

    def displacement(self, u: float, envelope: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """(dx, dy) in pixels at loop phase ``u``."""
        s, w = self.s, self.w
        weight = self.low_weight * np.float32(envelope)
        dist = self.low_dist
        k = self.primary

        wave = np.zeros_like(dist)
        for i, basis in enumerate(self.bases):
            run = dist * np.float32(TAU / self.sec_length[i])
            phase = np.float32((TAU * self.sec_cycles[i] * u + self.sec_phase[i]) % TAU) - run
            harmonic = np.float32((TAU * 2 * k * u + 1.7 * self.sec_phase[i]) % TAU) - 1.6 * run
            wave += basis * np.float32(self.sec_amp[i]) * (np.sin(phase) + 0.2 * np.sin(harmonic))

        # gusts sweep across the picture in the wind direction
        gust = (0.68 + 0.24 * np.sin(np.float32(TAU * max(1, k // 2) * u) - 3.5 * self.travel)
                + 0.10 * np.sin(np.float32((TAU * k * u + 1.9) % TAU) - 6.0 * self.travel))

        ripple = (np.sin(np.float32(TAU * (2 * k + 1) * u % TAU) + self.ripple_phase
                         - dist * np.float32(TAU / (0.085 * self.h)))
                  + 0.6 * np.sin(np.float32(TAU * (k + 2) * u % TAU) + self.ripple_phase2
                                 - dist * np.float32(TAU / (0.13 * self.h))))

        sway = np.float32(s.wave_amplitude * 0.0095 * w) * weight * wave * (0.6 + 0.4 * gust)
        push = np.float32(s.wind_strength * 0.019 * w) * np.power(weight, 1.4) * gust
        fine = np.float32(s.strand_motion * 0.0027 * w) * np.power(weight, 1.5) * ripple

        dx = push * np.float32(self.dir[0]) + sway + fine
        dy = push * np.float32(self.dir[1]) - np.float32(0.18 * abs(self.dir[0])) * np.abs(sway) \
            + 0.18 * sway + 0.3 * fine
        full = (self.w, self.h)
        return (cv2.resize(dx, full, interpolation=cv2.INTER_LINEAR),
                cv2.resize(dy, full, interpolation=cv2.INTER_LINEAR))

    def remap(self, u: float, envelope: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Backward maps for ``cv2.remap``."""
        dx, dy = self.displacement(u, envelope)
        return self.xx - dx, self.yy - dy
