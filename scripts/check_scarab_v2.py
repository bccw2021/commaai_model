"""Local regression checks for the pinned graph, both numerical audits and the replay."""

import csv
import hashlib
import json

import numpy as np
import onnx
import torch
from build_scarab_v2 import CKPT, OUT, PKG, ROOT, SHA, source_model
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from scarab_v2 import ScarabV2


def read(file):
    return json.loads((OUT / file).read_text())


@torch.inference_mode()
def main():
    original = source_model().graph
    pointer = ROOT / "third_party/openpilot/openpilot/selfdrive/modeld/models/driving_supercombo.onnx"
    if pointer.stat().st_size < 512:
        assert "oid sha256:" + SHA in pointer.read_text().splitlines()
    info = read("build.json")
    assert (
        info["onnx_sha256"] == SHA
        and info["safetensors_sha256"] == hashlib.sha256(CKPT.read_bytes()).hexdigest()
    )
    net = ScarabV2()
    keys = net.state_dict()

    with (OUT / "weights.csv").open() as f:
        for row, w in zip(csv.DictReader(f), original.initializer, strict=True):
            src = onnx.numpy_helper.to_array(w)
            loaded = keys.pop(row["state_dict"]).numpy()
            assert w.name == row["onnx"] and src.dtype == loaded.dtype and src.shape == loaded.shape
            assert src.tobytes() == loaded.tobytes()
    assert not keys and sum(p.numel() for p in net.parameters()) == info["trainable_elements"]
    lines = (PKG / "graph.py").read_text().splitlines()
    names = []
    with (OUT / "nodes.csv").open() as f:
        for i, (row, n) in enumerate(zip(csv.DictReader(f), original.node, strict=True)):
            assert row["op"] == n.op_type and row["node"] == str(i)
            assert row["inputs"].split() == list(n.input) and row["outputs"].split() == list(n.output)
            assert lines[int(row["python_line"]) - 1].endswith(f"# {i:03d} {n.op_type}")
            names.extend(n.output)
    assert len(set(names)) == 451
    summary = dict(nodes=len(original.node), tensors=len(names), initializers=len(original.initializer))
    for mode, tol, out_tol in [("fp32_cpu", 2e-5, 1e-5), ("fp16_cuda", 0.02, 0.005)]:
        with (OUT / f"layers_{mode}.csv").open() as f:
            rows = list(csv.DictReader(f))
        cases = ["frame_0", "frame_132", "frame_133", "synthetic_state"]
        assert [(r["case"], r["tensor"]) for r in rows] == [(c, n) for c in cases for n in names]
        assert all(float(r["normalized_rms"]) < tol for r in rows)
        assert all(
            r["exact"] == "True" for r in rows if r["tensor"] in ("next_state_img_q", "next_state_desire_q")
        )
        err = max(float(r["relative_l2"]) for r in rows if r["tensor"] == "outputs")
        assert err < out_tol
        summary[mode] = dict(
            comparisons=len(rows),
            max_output_relative_l2=err,
            normalized_rms_limit=tol,
            output_relative_l2_limit=out_tol,
        )
    result = read("replay.json")
    with np.load(OUT / "streams.npz") as streams:
        actual = streams["scarab_v2"]
        expected = streams["onnx"]
        assert list(streams["names"]) == result["segments"]
    assert expected.shape == actual.shape == (8, 981, 2580)
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    rel = np.linalg.norm((actual - expected).astype(np.float64)) / np.linalg.norm(expected.astype(np.float64))
    assert rel < 0.01 and abs(rel - result["raw"]["relative_l2"]) < 1e-10
    assert result["states"]["image_exact"] and result["states"]["desire_exact"]
    assert result["states"]["frames_checked"] == 7848 and result["states"]["feature_max_abs"] < 0.05
    assert result["metrics"]["v2_vs_onnx"]["ade5_m"] < 0.1
    # Independently use the upstream parser on all matched outputs.
    batch = actual[:, 40::20].reshape(-1, 2580)
    decoded = Parser().parse_outputs({k: batch[:, sl].copy() for k, sl in net.slices.items()})
    np.testing.assert_array_equal(decoded["plan"], net.plan(torch.from_numpy(batch)).numpy())
    grad = read("gradients.json")
    assert grad["finite"] and grad["connected"] == grad["nonzero"] == 317 and grad["past_feature_grad_l2"] > 0
    exp = read("plan_training.json")
    alt = CKPT.parent / "experiments" / exp["experiment"]
    assert exp["base_sha256"] == info["safetensors_sha256"]
    assert hashlib.sha256(alt.read_bytes()).hexdigest() == exp["experiment_sha256"]
    assert exp["dense_sparse_equal"] and exp["train_samples"] == 744 and exp["validation_samples"] == 384
    assert not set(exp["training_segments"]) & set(exp["validation_segments"])
    changed = []
    for k, w in ScarabV2(alt).state_dict().items():
        if not torch.equal(net.get_parameter(k) if k in net.spec["parameters"] else net.get_buffer(k), w):
            changed.append(k)
    assert sorted(changed) == ["off_policy.temporal_hydra.final_layer.plan." + k for k in ("bias", "weight")]
    summary.update(frames=7848, parser_matches=len(batch), changed_experiment_keys=changed, passed=True)
    (OUT / "checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
