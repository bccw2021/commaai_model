"""Bundle the trained streaming policies, reload them and evaluate each over all held-out frames."""

import json

import numpy as np
import torch
from cache_scarab_v2 import CACHE, N
from comma_repro import CKPT, OUT, SPLIT, digest, report
from comma_repro.student import OnPolicy, restore_student
from replay_scarab_v2 import STATES, capture
from safetensors.torch import save_file
from scarab_v2 import ScarabV2
from train_pilot import metrics
from train_scarab_stages import parity
from train_springbok import Data


def export(net, filename, source):
    meta = dict(net.spec, name=filename, model_checkpoint=source)
    path = CKPT / (filename + ".safetensors")
    temp = path.with_suffix(".tmp")
    save_file(
        {k: v.cpu().contiguous() for k, v in net.state_dict().items()},
        str(temp),
        metadata={"spec": json.dumps(meta, sort_keys=True)},
    )
    temp.replace(path)
    reloaded = ScarabV2(path).cuda().eval()
    assert set(net.state_dict()) == set(reloaded.state_dict())
    for k, w in reloaded.state_dict().items():
        assert torch.equal(net.state_dict()[k], w), k
    return reloaded, digest(path)


def replay(net):
    graph, x, y = capture(net)
    raw = torch.empty((len(SPLIT["val"]), N, 2580), device="cuda")
    for j, n in enumerate(SPLIT["val"]):
        for k in STATES:
            x[k].zero_()
        data = torch.from_numpy(np.load(CACHE / (n + ".npy"), mmap_mode="c")).cuda()
        assert len(data) == N
        for i in range(N):
            x["new_img"].copy_(data[i])
            if i in (0, N - 1):
                eager = net(**x)
            graph.replay()
            raw[j, i].copy_(y["outputs"][0])
            if i in (0, N - 1):
                for key in y:
                    torch.testing.assert_close(y[key], eager[key], rtol=0, atol=0)
    assert torch.isfinite(raw).all()
    return raw.cpu().numpy()


def sample(raw, ids):
    pred = raw[:, ids].reshape(-1, 2580)
    return pred[:, 917:1412].reshape(-1, 33, 15), pred[:, 2062:2064]


def score(p, a, y, b):
    return dict(
        **metrics(p[..., :2], y[..., :2]),
        action_mae=np.abs(a - b).mean(0).tolist(),
        speed_mae=float(abs(p[:, 0, 3] - y[:, 0, 3]).mean()),
    )


@torch.no_grad()
def main():
    rl = json.loads((OUT / "rollouts.json").read_text())
    base = digest(CKPT / "scarab-mid.pt")
    assert rl["base"]["scarab"] == base
    state = torch.load(CKPT / "scarab-final.pt", weights_only=True, map_location="cpu")
    assert state["source"] == rl["world"] and state["base"] == base and state["kd"] == rl["final_kd"]
    student = restore_student("mid")
    actor = OnPolicy(student)
    actor.load_state_dict(state["actor"])
    student.base.on_policy.load_state_dict(actor.on_policy.state_dict())
    ref = np.load(OUT / "scarab-mid.npz")
    ids = ref["ids"]
    assert list(ref["names"]) == SPLIT["val"]
    np.testing.assert_array_equal(ids, np.arange(40, N, 20))
    truth, target = ref["truth"], ref["action_target"]
    prior = np.load(OUT.parent / "scarab-v2/streams.npz")
    assert list(prior["names"]) == SPLIT["val"]
    scores = {}
    by_segment = {}
    results = dict(truth=truth, action_target=target, ids=ids, names=ref["names"])

    def evaluate(key, raw):
        p, a = sample(raw, ids)
        scores[key] = score(p, a, truth, target)
        by_segment[key] = {}
        for j, n in enumerate(SPLIT["val"]):
            s = slice(j * len(ids), (j + 1) * len(ids))
            by_segment[key][n] = score(p[s], a[s], truth[s], target[s])
        results[key + "_plan"] = p
        results[key + "_action"] = a
        print(key, scores[key])

    for key in ("onnx", "scarab_v2"):
        evaluate(key, prior[key])
    check = parity(student, Data("val").batch(np.array([60]))[0])
    print("merged parity", check)
    hashes = {}
    source = {"base_sha256": base, "actor_sha256": digest(CKPT / "scarab-final.pt")}
    for key, model, fn, src in [
        ("final_fp32", student.base, "Scarab-trained-fp32", source),
        ("final_fp16", student.base, "Scarab-trained", source),
        (
            "control_fp16",
            restore_student("control").base,
            "Scarab-control",
            {"base_sha256": digest(CKPT / "scarab-control.pt")},
        ),
    ]:
        if key.endswith("fp16"):
            model.half()
        net, hashes[fn] = export(model, fn, src)
        evaluate(key, replay(net))
    diff = metrics(results["final_fp32_plan"][..., :2], ref["plan"][..., :2])
    assert diff["ade5_m"] < 0.01, diff
    np.savez(OUT / "evaluation.npz", **results)
    report(
        "evaluation.json",
        dict(
            device=torch.cuda.get_device_name(),
            frames_per_model=N * len(SPLIT["val"]),
            windows=len(truth),
            sha256=hashes,
            scores=scores,
            by_segment=by_segment,
            parity=check,
            stream_vs_window=diff,
            source=source,
            world=rl["world"],
        ),
    )
    print("stream vs window", diff)


if __name__ == "__main__":
    main()
