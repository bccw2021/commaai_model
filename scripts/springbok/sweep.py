"""Paired ground-plane texture matching with multiple depths and lateral offsets."""

from functools import lru_cache

import cv2
import numpy as np

from .motion import CAL, DT, HEIGHT


@lru_cache(None)
def grid(camera):
    f, cy = CAL[camera]
    dist = 6.5 + np.arange(145, dtype=np.float32)[:, None] * 0.125
    side = (np.arange(192, dtype=np.float32)[None] - 95.5) * 0.04
    return dist, side, 256 + f * side / dist, np.broadcast_to(cy + f * HEIGHT / dist, (len(dist), 192)).copy()


def warp(y, cam, rot):
    dist, side, u, v = grid(cam)
    if rot is not None:
        # Rotate the previous view to the current axes. Translation is searched below.
        f, _ = CAL[cam]
        a, b = rot
        u = u + f * ((1 + (side / dist) ** 2) * a + (side * HEIGHT / dist**2) * b)
        v = v + f * ((1 + (HEIGHT / dist) ** 2) * b + (side * HEIGHT / dist**2) * a)
    y = y.astype(np.float32)
    high = y - cv2.GaussianBlur(y, (13, 13), 2.4)
    high = high / np.sqrt(cv2.GaussianBlur(high**2, (13, 13), 2.4) + 2.0)
    return cv2.remap(high, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def match(a, b):
    # 73 forward displacement hypotheses in [0,9] m, 25 small lateral shifts.
    stacks = []
    for i, j in [(0, 33), (33, 72)]:
        for l, r in [(31, 96), (96, 161)]:
            im = a[i : j + 72, l - 12 : r + 12]
            patch = b[i:j, l:r]
            response = cv2.matchTemplate(im, patch, cv2.TM_CCOEFF_NORMED)
            if patch.std() < 0.025:
                response.fill(0)
            stacks.append(response.max(1))
    return np.stack(stacks)


def features(prev, now, flow):
    rot = np.array([flow[4], flow[1]], np.float32) * DT
    return np.concatenate([match(warp(prev[j], j, rot), warp(now[j], j, None)) for j in range(2)])


def sequence(y, flow):
    return np.stack([features(a, b, f) for a, b, f in zip(y[:-1], y[1:], flow, strict=True)])
