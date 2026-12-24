"""Calibrated dual-camera reader. Coordinates are forward, right, down in metres."""

import os
from pathlib import Path

import av
import cv2
import numpy as np
from openpilot.selfdrive.modeld.constants import ModelConstants
from safetensors.numpy import load_file
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
REVISION = "aeb406feb114e2e230e3e4caab3ac635e04e3fee"
HF_HOME = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
HUB = Path(os.environ.get("HF_HUB_CACHE", HF_HOME / "hub")).expanduser()
CACHE = HUB / "datasets--commaai--comma5k" / "snapshots" / REVISION / "data"
REQUIRED = ("fcamera.hevc", "ecamera.hevc", "frame_info.safetensors", "localizer.safetensors")

DEFAULT = "2333e255f1de1fe83ea5975b24a3cc67"
TIMES = np.asarray(ModelConstants.T_IDXS)
# openpilot/common/transformations/{camera,model}.py at v1.0
VIEW = np.eye(3)[[1, 2, 0]]
TARGET = np.array(
    [[[910.0, 0, 256], [0, 910, 47.6], [0, 0, 1]], [[455.0, 0, 256], [0, 455, 151.8], [0, 0, 1]]]
)


class Segment:
    def __init__(self, name=DEFAULT, *, source=None):
        roots = (source,) if source is not None else (ROOT / "data", CACHE)
        for base in roots:
            self.path = base / name
            if all((self.path / file).is_file() for file in REQUIRED):
                break
        else:
            raise FileNotFoundError(f"Incomplete segment {name} in {roots}")
        info = load_file(self.path / "frame_info.safetensors")
        loc = load_file(self.path / "localizer.safetensors")
        self.t = loc["frame_t"]
        self.states = loc["frame_states"]
        self.skew_ms = float(np.max(abs(info["fcamera/t"] - info["ecamera/t"])) * 1000)
        if not np.isfinite(self.skew_ms) or self.skew_ms > 10:
            raise ValueError(f"dual camera skew {self.skew_ms:.3f} ms")
        if not np.isfinite(self.t).all() or np.max(abs(self.t - info["fcamera/t"])) > 0.01:
            raise ValueError("localization timestamps do not match narrow camera")
        if not np.allclose(np.diff(self.t), 0.05, atol=0.002):
            jitter = np.max(abs(np.diff(self.t) - 0.05)) * 1000
            raise ValueError(f"peak frame interval deviation {jitter:.3f} ms")
        self.size = tuple(int(info["fcamera/" + k].item()) for k in ("width", "height"))
        focals = {(1344, 760): (1141.5, 425.25), (1928, 1208): (2648.0, 567.0)}[self.size]
        self.calib = Rotation.from_euler("xyz", loc["rpy"]).as_matrix()
        self.camera = []
        for f in focals:
            k = np.array([[f, 0, self.size[0] / 2], [0, f, self.size[1] / 2], [0, 0, 1.0]])
            self.camera.append(k @ VIEW @ self.calib)
        self.warps = np.array(self.camera) @ np.linalg.inv(TARGET @ VIEW)

    def reference(self, i, seconds=TIMES):
        s = self.states
        if self.t[i] + seconds[-1] > self.t[-1]:
            raise ValueError("future outside recording")
        xyz = np.stack([np.interp(self.t[i] + seconds, self.t, axis) for axis in s[:, :3].T], axis=-1)
        ecef_from_device = Rotation.from_quat(s[i, 3:7], scalar_first=True).as_matrix()
        return (xyz - s[i, :3]) @ ecef_from_device @ self.calib

    def frames(self, count):
        if not 0 < count <= len(self.t):
            raise ValueError(count)
        with av.open(str(self.path / "fcamera.hevc")) as a, av.open(str(self.path / "ecamera.hevc")) as b:
            for stream in (a, b):
                stream.streams.video[0].thread_count = 3
            f, e = a.decode(video=0), b.decode(video=0)
            for i in range(count):
                pair = next(f, None), next(e, None)
                if any(x is None or (x.width, x.height) != self.size for x in pair):
                    raise RuntimeError(f"incomplete camera pair at {i}")
                yield i, pair

    def rgb_pair(self, pair):
        return np.concatenate(
            [
                cv2.warpPerspective(
                    x.to_ndarray(format="rgb24"),
                    m @ np.diag([2.0, 2.0, 1.0]),
                    (256, 128),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                for x, m in zip(pair, self.warps)
            ],
            axis=-1,
        )

    def pack(self, pair):
        # Sample Y and both chroma planes directly at their native resolution.
        result = np.empty((2, 6, 128, 256), np.uint8)
        for j, (x, m) in enumerate(zip(pair, self.warps)):
            uv = np.diag([0.5, 0.5, 1.0]) @ m @ np.diag([2.0, 2.0, 1.0])
            for k, p in enumerate(x.reformat(format="yuv420p").planes):
                plane = np.ndarray((p.height, p.width), np.uint8, buffer=p, strides=(p.line_size, 1))
                img = cv2.warpPerspective(
                    plane,
                    uv if k else m,
                    (256, 128) if k else (512, 256),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                if k:
                    result[j, 3 + k] = img
                else:
                    for n in range(4):
                        result[j, n] = img[n % 2 :: 2, n // 2 :: 2]
        return result
