"""Image-only motion measurements from calibrated, adjacent 5 Hz camera views."""

import cv2
import numpy as np

CAL = ((910.0, 47.6), (455.0, 151.8))
DT = 0.2
HEIGHT = 1.35


def luma(packed):
    return (
        packed[..., :4, :, :]
        .reshape(*packed.shape[:-3], 2, 2, 128, 256)
        .swapaxes(-4, -2)
        .swapaxes(-1, -2)
        .reshape(*packed.shape[:-3], 256, 512)
    )


def tracks(prev, now, cam):
    f, cy = CAL[cam]
    # Grid tracks include faint pavement texture. Track backwards to avoid border loss.
    v, u = np.mgrid[8:249:10, 8:505:10]
    pts = np.stack([u, v], -1).reshape(-1, 2).astype(np.float32)
    cfg = dict(winSize=(19, 19), maxLevel=3, criteria=(3, 18, 0.02), minEigThreshold=1.0e-5)
    q, good, err = cv2.calcOpticalFlowPyrLK(now, prev, pts, None, **cfg)
    p, back, _ = cv2.calcOpticalFlowPyrLK(prev, now, q, None, **cfg)
    keep = (good[:, 0] > 0) & (back[:, 0] > 0) & (err[:, 0] < 28) & (np.linalg.norm(p - pts, axis=1) < 2.5)
    keep &= (q[:, 0] > 1) & (q[:, 0] < 510) & (q[:, 1] > 1) & (q[:, 1] < 254)
    return np.concatenate(((pts[keep] - [256.0, cy]) / f, (q[keep] - pts[keep]) / f), axis=1)


def rotation(t):
    # For rotation-compensated forward translation, each flow line passes through the principal point.
    x, y, du, dv = t.T
    r = np.maximum(np.hypot(x, y), 0.01)
    a = np.stack([y / r, -x / r], axis=1)
    z = (y * du - x * dv) / r
    wt = np.ones_like(z)
    for _ in range(6):
        b = a.T * wt
        rot = np.linalg.solve(b @ a + np.eye(2) * 0.1, b @ z)
        wt = 1 / (1 + ((a @ rot - z) / 0.0025) ** 2)
    return rot


def statistics(t, rot):
    x, y, du, dv = t.T
    yaw, pitch = rot
    rad2 = np.maximum(x * x + y * y, 0.0004)
    # Inverse plane projection estimates translation in metres per second, assuming a level road.
    ratio = ((yaw - du) * x + (pitch - dv) * y) / rad2
    vel = HEIGHT / DT * ratio / (1 - ratio).clip(0.2, 2) / y.clip(0.012)
    error = np.abs((du - yaw) * y - (dv - pitch) * x) / np.sqrt(rad2)
    valid = (y > 0.022) & (error < 0.007) & (vel >= -8) & (vel <= 55)
    ground = valid & (np.abs(x) < 3.2 * y)
    # Use several road strips, so the learner can reject moving traffic and off-road tracks.
    features = []
    for ok in [ground, valid, ground & (y < 0.065), ground & (y >= 0.065), valid & (x < 0), valid & (x >= 0)]:
        val = vel[ok]
        feat = np.percentile(val, [10, 25, 50, 75, 90]) if len(val) else np.zeros(5)
        features.extend([len(val) / 100, *feat])
    for val in (ratio, du, dv):
        features.extend(np.percentile(val, [10, 25, 50, 75, 90]) if len(val) else np.zeros(5))
    return features


def features(prev, now):
    t = [tracks(prev[j], now[j], j) for j in range(2)]
    rot = rotation(np.concatenate(t))
    r = np.concatenate([rot, rotation(t[0]), rotation(t[1])]) / DT
    return np.concatenate([r, statistics(t[0], rot), statistics(t[1], rot)]).astype(np.float32)


def sequence(frames):
    return np.stack([features(a, b) for a, b in zip(frames[:-1], frames[1:], strict=True)])
