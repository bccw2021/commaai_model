"""Separate supervised experiment. Keep the official-weight replica untouched."""

import hashlib
import json

import numpy as np
import torch
from build_scarab_v2 import CKPT, OUT
from cache_scarab_v2 import SPLIT
from prepare_train import PACKED
from safetensors.torch import save_file
from scarab_v2 import ScarabV2
from torch.nn import functional as F
from train_pilot import SEED, metrics
from verify_scarab_v2 import load_verified

EXPERIMENT = CKPT.parent / "experiments/plan-xy.safetensors"


@torch.no_grad()
def collect(net, names, ends, baseline=None):
    """Only multiples of four affect these endpoints at zero desire. Check against dense replay."""
    x = net.inputs()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            net(**x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    trace = {}
    with torch.cuda.graph(graph):
        out = net(**x, trace=trace)
        # Node 7 reads f-4 and f. Nodes 15 and 167 use f-32, f-28, ..., f-4 plus f.
        x["state_img_q"][:, 1].copy_(x["new_img"])
        x["state_feat_q"].copy_(torch.roll(x["state_feat_q"], -4, 0))
        x["state_feat_q"][-4].copy_(out["next_state_feat_q"][-1])
    raw, feat, truth = [], [], []
    for j, (name, ids) in enumerate(zip(names, ends, strict=True)):
        images = torch.from_numpy(np.load(PACKED / f"{name}.npy", mmap_mode="c")).cuda()
        labels = np.load(PACKED / f"{name}.xyz.npy")
        x["state_img_q"].zero_()
        x["state_feat_q"].zero_()
        ix = set(ids)
        for i in range(max(ids) + 1):
            x["new_img"].copy_(images[i])
            graph.replay()
            if i in ix:
                feat.append(trace["add_30"].clone())
                raw.append(out["outputs"].clone())
                truth.append(labels[i, :, :2])
    result = torch.cat(raw)
    if baseline is not None:
        np.testing.assert_array_equal(result.cpu().numpy(), baseline.reshape(-1, 2580))
    return torch.cat(feat), result, torch.from_numpy(np.stack(truth)).cuda()


def main():
    torch.manual_seed(SEED)
    split = json.loads(SPLIT.read_text())
    train, val = split["train"], split["val"]
    assert len(train) == 31 and len(val) == 8 and not set(train) & set(val)
    rng = np.random.default_rng(SEED + 1)
    train_ids = [np.arange(10, 250, 10) + rng.integers(0, 10) for _ in train]
    val_ids = [np.arange(10, 246, 5) for _ in val]
    net = load_verified().cuda().requires_grad_(False)
    with np.load(OUT / "streams.npz") as f:
        assert list(f["names"]) == val
        baseline = f["scarab_v2"][:, 40::20]
    _, before, gt = collect(net, val, val_ids, baseline)
    print("dense and sparse agree at all 384 validation endpoints")
    feat, _, target = collect(net, train, train_ids)
    # Only nodes 328 and 353 remain after caching the frozen representation (node 327).
    hydra = net.off_policy.temporal_hydra
    head = hydra.final_layer.plan
    scale = hydra.scale_layer.plan.scale.float()
    head.requires_grad_(True).float()
    feat = feat.float()

    def predict(f):
        z = F.linear(f, head.weight, head.bias) * scale
        return z[:, :495].reshape(-1, 33, 15)[:, :, :2]

    def objective(f, truth):
        return F.smooth_l1_loss(predict(f)[:, 1:], truth[:, 1:], beta=1.0)

    lr = 1e-5
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    initial = objective(feat, target).item()
    order = np.arange(len(feat))
    rng.shuffle(order)
    history = []
    for ids in order.reshape(-1, 8):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(feat[ids], target[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append(loss.item())
    final = objective(feat, target).item()
    head.requires_grad_(False).half()
    EXPERIMENT.parent.mkdir(exist_ok=True, parents=True)
    spec = dict(
        net.spec,
        name="Scarab-V2 / plan XY experiment",
        base_sha256=hashlib.sha256(CKPT.read_bytes()).hexdigest(),
    )
    save_file(net.state_dict(), str(EXPERIMENT), metadata={"spec": json.dumps(spec)})
    restored = ScarabV2(EXPERIMENT).cuda().eval()
    _, after, ref = collect(restored, val, val_ids)
    assert torch.equal(ref, gt)
    changed = (before != after).any(dim=0).nonzero().ravel().cpu().tolist()
    allowed = {net.slices["plan"].start + 15 * i + axis for i in range(1, 33) for axis in range(2)}
    assert changed and set(changed) <= allowed

    def score(outputs):
        return metrics(net.plan(outputs)[:, :, :2].cpu().numpy(), gt.cpu().numpy())

    report = dict(
        experiment=str(EXPERIMENT.name),
        base_sha256=spec["base_sha256"],
        experiment_sha256=hashlib.sha256(EXPERIMENT.read_bytes()).hexdigest(),
        training_segments=train,
        validation_segments=val,
        train_frame_ids_20hz=[(ids * 4).tolist() for ids in train_ids],
        train_samples=len(target),
        validation_samples=len(gt),
        batch=8,
        steps=len(history),
        seed=SEED,
        optimized="off_policy.temporal_hydra.final_layer.plan (XY means only)",
        lr=lr,
        initial_loss=initial,
        final_loss=final,
        step_losses=history,
        before=score(before),
        after_reload=score(after),
        changed_output_columns=changed,
        dense_sparse_equal=True,
    )
    (OUT / "plan_training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(initial, final, report["before"], report["after_reload"], len(changed))
    load_verified()


if __name__ == "__main__":
    main()
