"""Generate a native PyTorch implementation and losslessly extract the pinned v1.0 tensors."""

import base64
import csv
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models/driving_supercombo.onnx"
SHA = "962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548"
PKG = ROOT / "scripts/scarab_v2"
CKPT = ROOT / "checkpoints/scarab-v2/Scarab-V2.safetensors"
OUT = ROOT / "evidence/scarab-v2"

# Half-open regions. Partition only at node boundaries, without folding any operations.
SECTIONS = {
    0: "stream_inputs",
    22: "vision",
    137: "append_features",
    139: "point_policy",
    164: "history",
    171: "off_condition",
    206: "off_transformer_0",
    235: "off_transformer_1",
    264: "off_transformer_2",
    293: "off_transformer_3",
    322: "off_heads",
    356: "on_condition",
    389: "on_transformer_0",
    418: "residual_action",
    432: "pack_outputs",
}


def source_model():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected ONNX graph. Only the pinned openpilot 1.0 graph is supported.")
    model = onnx.load_from_string(raw)
    onnx.checker.check_model(model)
    assert (
        len(model.graph.node) == 440
        and len(model.graph.initializer) == 351
        and model.opset_import[0].version == 20
    )
    return model


def spec(t):
    kind = t.type.tensor_type
    return (
        str(onnx.helper.tensor_dtype_to_np_dtype(kind.elem_type)),
        tuple(d.dim_value for d in kind.shape.dim),
    )


def state_key(name, array, users):
    if name.startswith("model."):
        key = ".".join("n" + p if p.isdigit() else p for p in name.split(".")[1:])
        return key, key.endswith((".weight", ".bias", ".weight_bias", ".gamma"))
    if array.dtype == np.float16 and array.ndim >= 2:
        branch = "off_policy" if users[0] < 356 else "on_policy"
        # The graph stores A @ W matrices in [in,out] order, already transposed.
        if name.startswith("view_"):
            return f"{branch}.temporal_summarizer.position_{name}", True
        return f"{branch}.temporal_summarizer.matrices.{name}", True
    return "constants." + name, False


def expression(n, x, init, shapes):
    """Translate only the exact operator signatures in this immutable export."""
    op = n.op_type
    a = {p.name: onnx.helper.get_attribute_value(p) for p in n.attribute}

    def ints(i):
        return tuple(init[n.input[i]].flatten().tolist())

    v = x[0]
    axis = a.get("axis")
    if op in ("Add", "Sub", "Mul", "Div", "MatMul"):
        symbol = {"Add": "+", "Sub": "-", "Mul": "*", "Div": "/", "MatMul": "@"}[op]
        return f"{v} {symbol} {x[1]}"
    if op == "Conv":
        pad = tuple(a["pads"])
        assert pad[:2] == pad[2:] and a["auto_pad"] == b"NOTSET"
        return (
            f"F.conv2d({', '.join(x)}, stride={tuple(a['strides'])}, padding={pad[:2]}, "
            f"dilation={tuple(a['dilations'])}, groups={a['group']})"
        )
    if op == "Gemm":
        assert a == dict(transA=0, transB=1, alpha=1, beta=1)
        return f"F.linear({', '.join(x)})"
    if op == "LayerNormalization":
        assert axis == -1 and a["stash_type"] == 1
        return f"F.layer_norm({v}, {init[n.input[1]].shape}, {x[1]}, {x[2]}, eps={a['epsilon']})"
    if op == "Gelu":
        return f"F.gelu({v}, approximate={a['approximate'].decode()!r})"
    if op in ("Sigmoid", "Relu"):
        return f"torch.{op.lower()}({v})"
    if op == "Where":
        return f"torch.where({', '.join(x)})"
    if op == "Softmax":
        return f"torch.softmax({v}, dim={axis})"
    if op == "Transpose":
        return f"{v}.permute({tuple(a['perm'])})"
    if op in ("ReduceMean", "ReduceMax"):
        method = "mean" if op == "ReduceMean" else "amax"
        return f"{v}.{method}(dim={ints(1)}, keepdim={bool(a['keepdims'])})"
    if op == "Cast":
        dtype = {1: "torch.float32", 10: "self.vision._mean.dtype"}[a["to"]]
        return f"{v}.to({dtype})"
    if op == "Slice":
        (start,), (end,), (dim,), (step,) = map(ints, range(1, 5))
        assert step > 0 and dim >= 0
        stop = "" if end == 2**63 - 1 else str(end)
        return f"{v}[{':, ' * dim}{start}:{stop}:{step}]"
    if op in ("Unsqueeze", "Squeeze"):
        (dim,) = ints(1)
        return f"{v}.{op.lower()}({dim})"
    if op == "Concat":
        return f"torch.cat(({', '.join(x)}), dim={axis})"
    if op == "Gather":
        idx = init[n.input[1]]
        if idx.ndim == 0:
            return f"{v}.select({axis}, {idx.item()})"
        assert idx.ndim == 1
        return f"torch.index_select({v}, {axis}, {x[1]})"
    if op == "GatherND":
        assert a["batch_dims"] == 0 and init[n.input[1]].shape == (9, 1)
        return f"{v}[{x[1]}[:, 0]]"
    if op == "Split":
        parts = a["num_outputs"]
        assert len(x) == 1 and shapes[n.input[0]][1][axis] % parts == 0
        return f"torch.chunk({v}, {parts}, dim={axis})"
    if op == "Reshape":
        assert 0 not in ints(1)
        return f"{v}.reshape({ints(1)})"
    if op == "Expand":
        shape = np.broadcast_shapes(shapes[n.input[0]][1], ints(1))
        assert shape == shapes[n.output[0]][1]
        return f"{v}.expand({shape})"
    raise NotImplementedError(op)


def generate(g, keys, init, shapes):
    inputs = [t.name for t in g.input]
    outputs = [t.name for t in g.output]

    def ref(k):
        return "self." + keys[k] if k in keys else "v_" + k

    def refs(names):
        return ", ".join(map(ref, names))

    head = [
        '"""Scarab-V2. Generated by build_scarab_v2.py from ONNX opset 20. Do not edit."""',
        "import torch",
        "from torch.nn import functional as F",
        "",
        f"def forward(self, {', '.join(inputs)}, *, trace=None):",
    ]
    for k in inputs:
        head.append(f"    {ref(k)} = {k}")
    body = []
    records = []
    bounds = [*SECTIONS, len(g.node)]
    for start, end in zip(bounds, bounds[1:]):
        nodes = g.node[start:end]
        region = SECTIONS[start]
        made = [k for n in nodes for k in n.output]
        args = list(dict.fromkeys(k for n in nodes for k in n.input if k not in keys and k not in made))
        needed = set(outputs) | {k for n in g.node[end:] for k in n.input}
        results = [k for k in made if k in needed]
        head.append(f"    {refs(results)} = _{region}(self, trace, {refs(args)})")
        body.extend(["", "", f"def _{region}(self, trace, {refs(args)}):"])
        for i, n in enumerate(nodes, start):
            code = expression(n, [ref(k) for k in n.input], init, shapes)
            body.append(f"    {refs(n.output)} = {code}  # {i:03d} {n.op_type}")
            body.append("    if trace is not None:")
            for k in n.output:
                body.append(f"        trace[{k!r}] = {ref(k)}")
            records.append(
                [
                    i,
                    region,
                    n.name,
                    n.op_type,
                    " ".join(n.input),
                    " ".join(n.output),
                    " | ".join(f"{shapes[k][0]} {shapes[k][1]}" for k in n.output),
                    None,
                ]
            )
        body.append(f"    return {refs(results)}")
    head.append("    return {" + ", ".join(f"{k!r}: {ref(k)}" for k in outputs) + "}")
    lines = head + body
    # Track the actual generated assignment lines after inserting all function calls.
    line_numbers = [i for i, line in enumerate(lines, 1) if "  # " in line]
    for row, num in zip(records, line_numbers, strict=True):
        row[-1] = num
    text = "\n".join(lines) + "\n"
    compile(text, "graph.py", "exec")
    (PKG / "graph.py").write_text(text)
    with (OUT / "nodes.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["node", "section", "onnx_name", "op", "inputs", "outputs", "spec", "python_line"])
        writer.writerows(records)
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    model = source_model()
    g = model.graph
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    shapes = {t.name: spec(t) for t in [*g.input, *g.value_info, *g.output]}
    users = defaultdict(list)
    for i, n in enumerate(g.node):
        for k in n.input:
            users[k].append(i)
    keys, params, weights = {}, [], {}
    audit = []
    for k, v in init.items():
        key, learn = state_key(k, v, users[k])
        assert key not in weights and users[k]
        keys[k] = key
        weights[key] = v
        if learn:
            params.append(key)
        audit.append(
            [
                k,
                key,
                learn,
                str(v.dtype),
                v.shape,
                v.size,
                " ".join(map(str, users[k])),
                hashlib.sha256(v.tobytes()).hexdigest(),
            ]
        )
    code_sha = generate(g, keys, init, shapes)
    meta = {p.key: p.value for p in model.metadata_props}
    # source_model() checks the complete file digest before reading serialized metadata.
    slices = pickle.loads(base64.b64decode(meta["output_slices"]))
    info = dict(
        name="Scarab-V2",
        onnx_sha256=SHA,
        graph_sha256=code_sha,
        model_checkpoint=meta["model_checkpoint"],
        inputs={t.name: spec(t) for t in g.input},
        outputs={t.name: spec(t) for t in g.output},
        slices={k: [v.start, v.stop] for k, v in slices.items()},
        parameters=params,
    )
    save_file(weights, str(CKPT), metadata={"spec": json.dumps(info)})
    reloaded = load_file(str(CKPT))
    for k, v in weights.items():
        other = reloaded[k]
        if other.shape != v.shape or other.dtype != v.dtype or other.tobytes() != v.tobytes():
            raise ValueError(k)
    with (OUT / "weights.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["onnx", "state_dict", "trainable", "dtype", "shape", "elements", "nodes", "sha256"])
        writer.writerows(audit)
    info.update(
        nodes=len(g.node),
        types=Counter(n.op_type for n in g.node),
        tensors=sum(len(n.output) for n in g.node),
        verified_initializers=len(reloaded),
        trainable_tensors=len(params),
        trainable_elements=sum(weights[k].size for k in params),
        buffer_elements=sum(v.size for k, v in weights.items() if k not in params),
        safetensors_sha256=hashlib.sha256(CKPT.read_bytes()).hexdigest(),
    )
    del info["parameters"]
    (OUT / "build.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
