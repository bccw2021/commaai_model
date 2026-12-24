"""CPU verification of the joint training artifacts, checkpoints, split, parity and replay outputs."""

import numpy as np
import torch
from springbok import CKPT as BASE
from springbok import LABELS, SPLIT
from springbok.model import pair_frames
from springbok.teacher import sha
from springbok_joint import CKPT, OUT, read, report
from springbok_visual import CKPT as VISUAL
from springbok_visual import V2, flip
from springbok_visual import read as previous
from train_joint import mirror, mirror_images
from train_pilot import metrics
from train_springbok import END


def check_flip():
    # Reflection is an involution on camera packing, pose, ordered lines and lead candidates.
    x = torch.arange(2 * 2 * 6 * 4 * 8).view(1, 2, 2, 6, 4, 8)
    assert torch.equal(pair_frames(mirror_images(x)), flip(pair_frames(x)))
    assert torch.equal(x, mirror_images(mirror_images(x)))
    y = torch.arange(33 * 15).view(1, 1, 33, 15)
    w = {
        k: torch.arange(n).view(1, 1, n)
        for k, n in (("geometry", 396), ("lane", 8), ("prob", 3), ("lead", 72))
    }
    m = torch.tensor([[[10.0, 0.03]]])
    yy, ww, mm = mirror(y, w, m)
    assert yy[0, 0, 0, 14] == -14 and ww["geometry"][0, 0, 0] == -198 and ww["lead"][0, 0, 1] == -1
    yy, ww, mm = mirror(yy, ww, mm)
    assert torch.equal(yy, y) and torch.equal(m, mm) and all(torch.equal(ww[k], v) for k, v in w.items())


def main():
    check_flip()
    train = read("train.json")
    ev, cal, pr, matched = [read(x + ".json") for x in ("evaluation", "calibrated", "probes", "matched")]
    head = read("calibration.json")
    tr, va = SPLIT["train"], SPLIT["val"]
    assert train["spec"]["train"] == head["train"] == matched["train"] == tr
    assert ev["val"] == va and not set(va) & set(tr) and len(tr) == 31 and len(va) == 8
    assert all(min(train[k].values()) > 0 for k in ("driving_grad", "grad", "delta"))
    assert len(train["history"]) == train["spec"]["epochs"] == 4 and train["spec"]["steps"] == 62
    src = train["spec"]["sources"]
    assert src["encoder"] == sha(VISUAL / "encoder-6.pt")
    assert src["base"] == sha(BASE / "best.pt") and src["reference"] == sha(V2)
    assert sha(VISUAL / "spatial.pt") == previous("grid-evaluation.json")["sha256"]
    assert src["weak"] == {n: sha(LABELS / f"{n}-aux.npz") for n in tr}
    h = sha(CKPT / "joint.pt")
    assert h == ev["sha256"] == head["source"] == pr["model"] == read("model.json")["sha256"]
    assert sha(CKPT / "calibrated.pt") == cal["model"] == head["sha256"]
    assert sha(CKPT / "motion-control.pt") == pr["hybrid_sha"] == read("control-reload.json")["sha256"]
    raw = torch.load(CKPT / "joint.pt", mmap=True, map_location="cpu", weights_only=True)
    fitted = torch.load(CKPT / "calibrated.pt", mmap=True, map_location="cpu", weights_only=True)
    assert raw["info"] == train and raw["split"] == fitted["split"] == SPLIT
    assert all(torch.equal(v, fitted["model"]["net." + k]) for k, v in raw["model"].items())
    assert fitted["model"]["weight"][:, 1024:].abs().max() > 0
    with np.load(OUT / "joint.npz") as native, np.load(OUT / "calibrated.npz") as custom:
        assert np.min(custom["action"].std(0)) > 1e-5
        indices = cal["native_action"]
        np.testing.assert_allclose(custom["action"][:, indices], native["action"][:, indices], atol=1e-5)
    assert ev["early"] == cal["early"] == 0 and min(ev["late"], cal["late"]) > 0
    assert matched["raw_vs_cache_ade"] < 0.001
    ref = np.load(OUT / "original.npz")
    stats = dict(ev["policy"])
    stats.update(
        {
            "before-calibrated": matched["previous"],
            "motion-control": pr["hybrid"],
            "calibrated": cal["policy"],
        }
    )
    paths = {}
    for k in (
        "original",
        "joint",
        "repeat_pair",
        "masked",
        "before-calibrated",
        "calibrated",
        "motion-control",
    ):
        path = OUT / f"{k}.npz"
        with np.load(path) as d:
            assert d["names"].tolist() == va and np.array_equal(d["frame_ids"], END * 4)
            assert np.array_equal(d["truth"], ref["truth"]) and np.allclose(
                d["action_truth"], ref["action_truth"]
            )
            assert d["pred"].shape == (384, 33, 15) and d["action"].shape == (384, 2)
            assert all(np.isfinite(d[key]).all() for key in d.files if key != "names")
            scores = metrics(d["pred"][..., :2], d["truth"][..., :2])
            np.testing.assert_allclose([scores[z] for z in scores], [stats[k][z] for z in scores])
        paths[k] = sha(path)
    result = dict(
        params=sum(train["spec"]["params"].values()),
        steps=248,
        joint=h,
        calibrated=cal["model"],
        control=pr["hybrid_sha"],
        windows=len(va) * len(END),
        predictions=paths,
        calibration_preserves_joint=True,
        mirror=True,
        causal=True,
        parents_preserved=True,
    )
    print("verified", result["windows"], "windows", result["params"], "parameters")
    report("checks.json", result)


if __name__ == "__main__":
    main()
