"""Replay a real comma5k segment with the v1.0 streaming graph."""

import argparse
import base64
import hashlib
import json
import pickle
import time

import numpy as np
import onnxruntime as ort
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from segment import DEFAULT, ROOT, TIMES, Segment

MODEL = ROOT / "models/driving_supercombo.onnx"
SHA = "962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548"


def run(segment, frames, provider, dest):
    s = Segment(segment)
    if hashlib.file_digest(MODEL.open("rb"), "sha256").hexdigest() != SHA:
        raise ValueError("unexpected v1.0 ONNX digest")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(MODEL), sess_options=opts, providers=[provider + "ExecutionProvider"])
    if sess.get_providers()[0] != provider + "ExecutionProvider":
        raise RuntimeError(f"Failed to load {provider}")
    meta = sess.get_modelmeta().custom_metadata_map
    slices = pickle.loads(base64.b64decode(meta["output_slices"]))
    parser = Parser()
    inputs = {
        x.name: np.zeros(x.shape, np.uint8 if "uint8" in x.type else np.float32) for x in sess.get_inputs()
    }
    inputs["traffic_convention"][:] = [1.0, 0.0]
    inputs["action_t"][:] = [0.3, 0.5]
    outputs = [x.name for x in sess.get_outputs()]
    plans, actions, refs, ms, speeds = [], [], [], [], []
    print(segment, provider, meta["model_checkpoint"])
    start = time.perf_counter()
    for i, pair in s.frames(frames):
        inputs["new_img"] = s.pack(pair)
        tick = time.perf_counter()
        out = dict(zip(outputs, sess.run(None, inputs), strict=True))
        ms.append(1000 * (time.perf_counter() - tick))
        for key in inputs:
            if key.startswith("state_"):
                inputs[key] = out["next_" + key]
        raw = out["outputs"]
        if not np.isfinite(raw).all():
            raise ArithmeticError(i)
        decoded = parser.parse_outputs({k: raw[:, v].copy() for k, v in slices.items()})
        plans.append(decoded["plan"][0])
        actions.append(decoded["action"][0, :2])
        speeds.append(np.linalg.norm(s.states[i, 7:10]))
        refs.append(s.reference(i))
    elapsed = time.perf_counter() - start
    outdir = ROOT / "evidence" / dest
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        outdir / "plans.npz",
        plan=plans,
        reference=refs,
        action=actions,
        times=TIMES,
        speed=speeds,
        latency_ms=ms,
        ts=s.t[:frames] - s.t[0],
    )
    warmup = 132
    pred = np.stack(plans)[warmup:]
    ref = np.stack(refs)[warmup:]
    errors = np.linalg.norm(pred[:, :, :2] - ref[:, :, :2], axis=-1)
    speeds = np.asarray(speeds)[warmup:]
    steady = np.asarray(ms[warmup:])
    report = dict(
        segment=segment,
        sha256=SHA,
        checkpoint=meta["model_checkpoint"],
        providers=sess.get_providers(),
        frames=frames,
        skew_ms=s.skew_ms,
        traffic_convention=[1, 0],
        action_t_s=[0.3, 0.5],
        warmup=warmup,
        replay_fps=frames / elapsed,
        first_ms=ms[0],
        ort_ms_mean=steady.mean(),
        ort_ms_p50=np.median(steady),
        ort_ms_p95=np.percentile(steady, 95),
        speed_mae_mps=np.mean(abs(pred[:, 0, 3] - speeds)),
        mean_xy_error_to_5s_m=errors[:, TIMES <= 5].mean(),
        mean_xy_error_at_2_5s_m=errors[:, 16].mean(),
    )
    (outdir / "inference.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--segment", default=DEFAULT)
    p.add_argument("--frames", type=int, default=960, choices=range(133, 999), metavar="133..998")
    p.add_argument("--provider", default="CUDA", choices=["CUDA", "CPU"])
    p.add_argument("--out", default="drive")
    args = p.parse_args()
    run(args.segment, args.frames, args.provider, args.out)
