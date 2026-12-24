"""Audit every PyTorch tensor against ONNX Runtime. Never change the source model on disk."""

import argparse
import csv
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch
from build_scarab_v2 import CKPT, OUT, SHA, source_model
from cache_scarab_v2 import CACHE, SPLIT
from scarab_v2 import ScarabV2


def session(source, cuda, *, debug=False):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.log_severity_level = 3
    if debug:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    provider = ("CUDA" if cuda else "CPU") + "ExecutionProvider"
    sess = ort.InferenceSession(source, sess_options=opts, providers=[provider])
    if sess.get_providers()[0] != provider:
        raise RuntimeError(provider)
    return sess


def instrument(model, promote):
    g = model.graph
    if promote:
        # Audit the math without half-rounding, on a separate in-memory graph.
        for w in g.initializer:
            if w.data_type == onnx.TensorProto.FLOAT16:
                w.CopyFrom(
                    onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(w).astype(np.float32), w.name)
                )
        for t in [*g.value_info, *g.output]:
            if t.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
                t.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
        for n in g.node:
            if n.op_type == "Cast":
                for a in n.attribute:
                    if a.name == "to" and a.i == onnx.TensorProto.FLOAT16:
                        a.i = onnx.TensorProto.FLOAT
    infos = {t.name: t for t in g.value_info}
    outputs = {t.name for t in g.output}
    for n in g.node:
        for k in n.output:
            if k not in outputs:
                g.output.append(infos[k])
    assert len(g.output) == 451
    onnx.checker.check_model(model)
    return model.SerializeToString()


def load_verified():
    build = json.loads((OUT / "build.json").read_text())
    assert (
        build["onnx_sha256"] == SHA
        and hashlib.sha256(CKPT.read_bytes()).hexdigest() == build["safetensors_sha256"]
    )
    net = ScarabV2()
    state = net.state_dict()
    with (OUT / "weights.csv").open() as f:
        for row in csv.DictReader(f):
            v = state.pop(row["state_dict"]).numpy()
            assert hashlib.sha256(v.tobytes()).hexdigest() == row["sha256"]
            assert str(v.dtype) == row["dtype"] and str(v.shape) == row["shape"]
    assert not state
    return net.eval()


def cases(net):
    name = json.loads(SPLIT.read_text())["val"][0]
    images = np.load(CACHE / f"{name}.npy", mmap_mode="r")
    x = net.inputs()
    device = x["new_img"].device
    for i in range(134):
        x["new_img"].copy_(torch.from_numpy(images[i].copy()))
        x["desire"].zero_()
        if i in (39, 82, 127, 133):
            x["desire"][1 + i % 6] = 1
        if i == 133:
            x["traffic_convention"][:] = torch.tensor([[0.0, 1.0]], device=device)
            x["action_t"][:] = torch.tensor([[0.125, 0.425]], device=device)
        if i in (0, 132, 133):
            yield f"frame_{i}", x
        net.advance(x, net(**x))
    rng = np.random.default_rng(19)
    for k in ("state_feat_q", "state_desire_q", "desire"):
        x[k].copy_(torch.tensor(rng.standard_normal(tuple(x[k].shape)), device=device))
    yield "synthetic_state", x


def difference(actual, ref):
    if actual.shape != ref.shape or actual.dtype != ref.dtype:
        raise AssertionError((actual.shape, actual.dtype, ref.shape, ref.dtype))
    # -inf in attention masks is intentional and must match exactly.
    finite = np.isfinite(ref)
    if (
        np.isnan(ref).any()
        or not np.array_equal(ref[~finite], actual[~finite])
        or not np.isfinite(actual[finite]).all()
    ):
        raise ArithmeticError("non-finite mismatch")
    r = ref[finite].astype(np.float64)
    d = abs(actual[finite].astype(np.float64) - r)
    rms = np.sqrt(np.mean(d**2))
    scale = np.sqrt(np.mean(r**2))
    return dict(
        max_abs=float(d.max()),
        mae=float(d.mean()),
        rms=float(rms),
        relative_l2=float(rms / max(scale, 1e-12)),
        normalized_rms=float(rms / max(1.0, scale)),
        exact=bool((d == 0).all()),
        masked=int((~finite).sum()),
    )


@torch.inference_mode()
def audit(cuda):
    net = load_verified()
    mode = "fp16_cuda" if cuda else "fp32_cpu"
    if cuda:
        net.cuda()
    else:
        net.float()
    m = source_model()
    sess = session(instrument(m, not cuda), cuda, debug=True)
    names = [t.name for t in sess.get_outputs()]
    rows = []
    for case, x in cases(net):
        values = sess.run(None, {k: v.cpu().numpy() for k, v in x.items()})
        ref = dict(zip(names, values, strict=True))
        trace = {}
        output = net(**x, trace=trace)
        assert set(trace) == set(ref) and all(trace[k] is v for k, v in output.items())
        for i, n in enumerate(m.graph.node):
            for k in n.output:
                stats = difference(trace[k].cpu().numpy(), ref[k])
                rows.append(dict(case=case, node=i, op=n.op_type, tensor=k, **stats))
        print(mode, case, next(r for r in reversed(rows) if r["tensor"] == "outputs"))
    with (OUT / f"layers_{mode}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        mode=mode,
        provider=sess.get_providers()[0],
        torch=torch.__version__,
        ort=ort.__version__,
        nodes=len(m.graph.node),
        tensors=len(names),
        cases=len(rows) // len(names),
        checked=len(rows),
        exact=sum(r["exact"] for r in rows),
        worst_normalized_rms=max(rows, key=lambda r: r["normalized_rms"]),
        worst_abs=max(rows, key=lambda r: r["max_abs"]),
        outputs=[r for r in rows if r["tensor"] in net.spec["outputs"]],
    )
    print(summary["worst_normalized_rms"], summary["worst_abs"])
    (OUT / f"layers_{mode}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cuda", action="store_true")
    audit(p.parse_args().cuda)
