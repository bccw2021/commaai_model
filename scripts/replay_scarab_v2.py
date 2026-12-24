"""Independent full-rate CUDA rollouts of the untouched ONNX and native Scarab-V2."""

import json
import time

import numpy as np
import torch
from build_scarab_v2 import OUT, SHA, SOURCE
from cache_scarab_v2 import CACHE, SPLIT, N
from train_pilot import metrics
from verify_scarab_v2 import difference, load_verified, session

V1 = SPLIT.parent
STATES = ("state_img_q", "state_desire_q", "state_feat_q")


def capture(net):
    # Fixed buffers for replay. Never feed the official states to Scarab-V2.
    x = net.inputs()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            net(**x)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = net(**x)
        for k in STATES:
            x[k].copy_(y["next_" + k])
    return graph, x, y


def evaluate(names, torch_raw, ort_raw, latency, queues):
    val = np.load(V1 / "predictions.npz")
    assert names == list(val["names"])
    ids = val["frame_ids"][::5]
    assert np.array_equal(ids, np.arange(40, 981, 20))
    truth = val["truth"][:, ::5]
    spec = json.loads((OUT / "build.json").read_text())["slices"]

    def xy(raw):
        start = spec["plan"][0]
        return raw[..., start : start + 495].reshape(len(names), N, 33, 15)[..., :2]

    pts, ref = xy(torch_raw), xy(ort_raw)
    previous = []
    for j, name in enumerate(names):
        meta = json.loads((V1 / "official" / name / "inference.json").read_text())
        assert meta["sha256"] == SHA and meta["frames"] == N
        with np.load(V1 / "official" / name / "plans.npz") as f:
            np.testing.assert_allclose(f["reference"][ids, :, :2], truth[j], atol=1e-4)
            previous.append(f["plan"][:, :, :2])

    def score(a, b):
        return metrics(a.reshape(-1, 33, 2), b.reshape(-1, 33, 2))

    def errors(a, b):
        return dict(
            v2_vs_onnx=score(a[:, ids], b[:, ids]),
            v2_vs_truth=score(a[:, ids], truth),
            onnx_vs_truth=score(b[:, ids], truth),
            v1_vs_truth=score(val["pred"][:, ::5], truth),
        )

    lat = latency[:, 132:].flatten()
    report = dict(
        device=torch.cuda.get_device_name(),
        onnx_sha256=SHA,
        model="Scarab-V2",
        segments=names,
        frames=len(names) * N,
        windows=int(len(names) * len(ids)),
        tensor_shape=list(torch_raw.shape),
        raw=difference(torch_raw, ort_raw),
        slices={k: difference(torch_raw[..., a:b], ort_raw[..., a:b]) for k, (a, b) in spec.items()},
        states=queues,
        metrics=errors(pts, ref),
        all_frames_v2_vs_onnx=score(pts, ref),
        previous_onnx_max_xy_delta_m=float(abs(ref - np.array(previous)).max()),
        by_segment={
            name: dict(
                v2_vs_onnx=score(pts[j, ids], ref[j, ids]),
                v2_vs_truth=score(pts[j, ids], truth[j]),
                onnx_vs_truth=score(ref[j, ids], truth[j]),
            )
            for j, name in enumerate(names)
        },
        torch_cuda_graph_ms=dict(
            p50=float(np.median(lat)), p95=float(np.percentile(lat, 95)), mean=float(lat.mean())
        ),
    )
    (OUT / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["raw"], report["metrics"], report["torch_cuda_graph_ms"], queues)
    assert np.isfinite(torch_raw).all() and np.isfinite(ort_raw).all()
    assert queues["image_exact"] and queues["desire_exact"]
    assert report["raw"]["relative_l2"] < 0.01 and report["metrics"]["v2_vs_onnx"]["ade5_m"] < 0.1


@torch.inference_mode()
def main():
    net = load_verified().cuda()
    names = json.loads(SPLIT.read_text())["val"]
    sess = session(str(SOURCE), True)
    output_names = [t.name for t in sess.get_outputs()]
    graph, x, y = capture(net)
    torch_raw = np.empty((len(names), N, 2580), np.float32)
    ort_raw = np.empty_like(torch_raw)
    latency = np.zeros((len(names), N))
    queues = dict(image_exact=True, desire_exact=True, feature_max_abs=0.0, frames_checked=0)
    start = time.monotonic()
    for j, name in enumerate(names):
        frames = np.load(CACHE / f"{name}.npy", mmap_mode="c")
        for k in STATES:
            x[k].zero_()
        baseline = {k: v.cpu().numpy() for k, v in x.items()}
        data = torch.from_numpy(frames).cuda()
        raw = torch.empty((N, 2580), device="cuda")
        events = []
        for i in range(N):
            baseline["new_img"] = frames[i]
            pred = dict(zip(output_names, sess.run(None, baseline), strict=True))
            ort_raw[j, i] = pred["outputs"][0]
            for k in STATES:
                baseline[k] = pred["next_" + k]
            x["new_img"].copy_(data[i])
            if i in (0, 132, N - 1):
                eager = net(**x)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            events.append((a, b))
            raw[i].copy_(y["outputs"][0])
            if i in (0, 132, N - 1):
                for key in y:
                    torch.testing.assert_close(y[key], eager[key], rtol=0, atol=0)
            # Full queues are shifted copies. Check every inserted image, desire and feature.
            queues["image_exact"] &= np.array_equal(
                x["state_img_q"][:, -1].cpu().numpy(), baseline["state_img_q"][:, -1]
            )
            queues["desire_exact"] &= np.array_equal(
                x["state_desire_q"][-1].cpu().numpy(), baseline["state_desire_q"][-1]
            )
            queues["feature_max_abs"] = max(
                queues["feature_max_abs"],
                float(abs(x["state_feat_q"][-1].cpu().numpy() - baseline["state_feat_q"][-1]).max()),
            )
            queues["frames_checked"] += 1
        torch_raw[j] = raw.cpu().numpy()
        latency[j] = [a.elapsed_time(b) for a, b in events]
        print(
            j + 1,
            name,
            round(time.monotonic() - start, 2),
            difference(torch_raw[j], ort_raw[j])["relative_l2"],
        )
    np.savez(OUT / "streams.npz", names=names, scarab_v2=torch_raw, onnx=ort_raw, latency_ms=latency)
    evaluate(names, torch_raw, ort_raw, latency, queues)


if __name__ == "__main__":
    main()
