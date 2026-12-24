"""Derive 10 s, 33 x 15 plans from the localizer. The camera cache is already calibrated."""

import json

import numpy as np
from safetensors.numpy import load_file
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from segment import REVISION, TIMES, Segment
from springbok import IMAGES, LABELS, OUT, SPLIT


def compute(name):
    s = Segment(name)
    info = load_file(s.path / "localizer.safetensors")
    states = s.states.copy()
    for k in (10, 19):
        states[:, k : k + 3] = gaussian_filter1d(states[:, k : k + 3], 2, axis=0, radius=5, mode="nearest")
    # Maintain continuity of quaternion signs for interpolation.
    q = states[:, 3:7]
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))[:, None]
    ids = np.arange(0, 1000, 4)
    t = s.t[ids, None] + TIMES[None]
    assert t.max() <= s.t[-1]
    hi = np.searchsorted(s.t, t).clip(1, len(s.t) - 1)
    f = ((t - s.t[hi - 1]) / (s.t[hi] - s.t[hi - 1]))[..., None]
    u = states[hi - 1] * (1 - f) + states[hi] * f
    world = (
        Rotation.from_quat(u[:, :, 3:7].reshape(-1, 4), scalar_first=True).as_matrix().reshape(250, 33, 3, 3)
        @ s.calib
    )
    rel = world[:, :1].swapaxes(-1, -2) @ world
    plan = np.concatenate(
        (
            (u[:, :, :3] - u[:, :1, :3]) @ world[:, 0],
            np.einsum("bti,btij->btj", u[:, :, 7:10], world),
            u[:, :, 19:22] @ s.calib,
            Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_euler("xyz").reshape(250, 33, 3),
            u[:, :, 10:13] @ s.calib,
        ),
        axis=-1,
    ).astype("float32")
    prior = np.load(IMAGES / f"{name}.xyz.npy")
    np.testing.assert_allclose(plan[:, :, :3], prior, atol=1e-5)
    frames = np.load(IMAGES / f"{name}.npy", mmap_mode="r")
    assert frames.shape == (250, 2, 6, 128, 256) and frames.dtype == np.uint8
    assert np.isfinite(plan).all()
    np.savez(LABELS / f"{name}.npz", plan=plan, calib=info["wide_from_device_euler"].astype(np.float32))
    return plan


if __name__ == "__main__":
    assert REVISION == SPLIT["revision"]
    train = np.stack([compute(n) for n in SPLIT["train"]])
    val = np.stack([compute(n) for n in SPLIT["val"]])
    # Robust numerical scales from the training portion only.
    mean = train.mean((0, 1), dtype=np.float64).astype("float32")
    floor = np.array(
        [0.1, 0.08, 0.05, 0.3, 0.1, 0.1, 0.2, 0.2, 0.2, 0.01, 0.01, 0.02, 0.02, 0.02, 0.02], dtype=np.float32
    )
    scale = np.maximum(train.std((0, 1), dtype=np.float64).astype("float32"), floor)
    np.savez(LABELS / "stats.npz", mean=mean, scale=scale)
    report = dict(
        split=SPLIT,
        train_shape=train.shape,
        val_shape=val.shape,
        xyz_matches=True,
        mean_speed_mps=float(mean[0, 3]),
        max_abs=np.abs(train).max((0, 1, 2)).tolist(),
    )
    (OUT / "labels.json").write_text(json.dumps(report, indent=2))
    print(train.shape, val.shape, report["max_abs"])
