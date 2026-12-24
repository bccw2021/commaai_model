"""Independent Springbok reload and held-out evaluation starting at the calibrated camera pixels."""

import json
import time

import numpy as np
import torch
from springbok import IMAGES, SPLIT
from springbok import OUT as PRIOR
from springbok.model import pair_frames
from springbok.teacher import BASE, CKPT, OUT, load_teacher, report, sha
from train_springbok import END
from train_teacher import data, evaluate, scores


def summarize(pred):
    return scores(*[pred[k] for k in ("pred", "action", "truth", "action_truth")])


@torch.no_grad()
def replay(net, ds):
    f, y = ds
    start = time.monotonic()
    net.eval()
    parts = []
    for i, n in enumerate(SPLIT["val"]):
        frames = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            chunks = [
                net.vision(pair_frames(x))
                for x in (frames[None, t : min(250, t + 81)] for t in range(0, 249, 80))
            ]
        feats = torch.cat(chunks, 1)[0]
        cached = f[i * 250 + 1 : (i + 1) * 250]
        assert feats.shape == cached.shape == (249, 34, 512)
        torch.testing.assert_close(feats[:, 32:], cached[:, 32:], rtol=0, atol=0)
        torch.testing.assert_close(feats[:, :32], cached[:, :32], rtol=0, atol=0)
        parts.append(torch.cat([torch.zeros_like(feats[:1]), feats]))
        print("replay", i, n, round(time.monotonic() - start, 2))
    actual = torch.cat(parts)
    metrics, outputs = evaluate(net, (actual, y), SPLIT["val"])
    # Destroy future pixels, exercising both motion estimation and the full visual trunk.
    items = pair_frames(frames[None, 50:61])
    corrupt = items.clone()
    corrupt[:, 5:] = 255 - corrupt[:, 5:]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = net(items)
        b = net(corrupt)
    keys = ("plan", "action", "plan_logb", "action_logb", "embedding")
    early = max((a[k][:, :5] - b[k][:, :5]).abs().max().item() for k in keys)
    late = (a["plan"][:, 5:] - b["plan"][:, 5:]).abs().max().item()
    assert early == 0 and late > 0
    return (
        metrics,
        outputs,
        dict(
            pairs=len(parts) * 249,
            raw_motion_exact=True,
            raw_visual_exact=True,
            future_perturbation_early=early,
            future_perturbation_late=late,
            seconds=time.monotonic() - start,
        ),
    )


@torch.no_grad()
def main():
    sel = json.loads((OUT / "selection.json").read_text())
    assert set(sel["fit"] + sel["dev"]) == set(SPLIT["train"]) and not set(sel["fit"]) & set(sel["dev"])
    assert sha(BASE / "best.pt") == sel["source"]
    ds = data(SPLIT["val"])
    prior = np.load(PRIOR / "predictions.npz")
    temporal = np.load(PRIOR / "temporal-predictions.npz")
    scores_all = dict(base=summarize(prior), temporal=summarize(temporal))
    print("old", scores_all)
    report_data = dict(sha256={}, scores=scores_all)
    for tag, fn in [("motion", "best.pt"), ("visual", "visual.pt")]:
        net, metadata = load_teacher(CKPT / fn)
        assert metadata["train"] == SPLIT["train"] and metadata["history"][-1]["epoch"] == sel["epochs"][tag]
        assert metadata["steps_per_epoch"] == 31
        report_data["sha256"][tag] = sha(CKPT / fn)
        stats, pred = evaluate(net, ds, SPLIT["val"])
        print("holdout", tag, stats)
        assert list(pred["names"]) == list(prior["names"]) == SPLIT["val"]
        for k in ("truth", "action_truth", "frame_ids"):
            np.testing.assert_allclose(pred[k], prior[k], atol=1e-6)
        scores_all[tag] = stats
        np.savez(OUT / (tag + ".npz"), **pred)
        if tag == "motion":
            kin, raw = evaluate(net, ds, SPLIT["val"], True)
            scores_all["kinematic"] = kin
            np.savez(OUT / "kinematic.npz", **raw)
            print("kinematic", kin)
            direct, raw_outputs, check = replay(net, ds)
            assert stats == direct
            for k in ("pred", "action"):
                np.testing.assert_array_equal(raw_outputs[k], pred[k])
            report_data["replay"] = check
        del net
    stats = json.loads((PRIOR.parent / "comma-repro/evaluation.json").read_text())
    scores_all["scarab_v2"] = stats["scores"]["scarab_v2"]
    by_clip = {}
    for key, r in [("base", prior), ("temporal", temporal)] + [
        (k, np.load(OUT / f"{k}.npz")) for k in ("visual", "motion", "kinematic")
    ]:
        by_clip[key] = {}
        for j, n in enumerate(SPLIT["val"]):
            chunk = slice(j * len(END), (j + 1) * len(END))
            by_clip[key][n] = summarize({k: r[k][chunk] for k in ("pred", "truth", "action", "action_truth")})
    report_data["segments"] = by_clip
    report_data["improved"] = {
        k: sum(by_clip["motion"][n]["ade5_m"] < v["ade5_m"] for n, v in table.items())
        for k, table in by_clip.items()
        if k != "motion"
    }
    print("improved", report_data["improved"])
    report("evaluation.json", report_data)


if __name__ == "__main__":
    main()
