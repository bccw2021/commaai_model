"""Check saved datasets, gradients, training provenance, prediction files and reference alignment on CPU."""

from pathlib import Path

import numpy as np
import torch
from springbok import LABELS, SPLIT
from springbok_joint import CKPT as PREVIOUS
from springbok_joint import read as old
from springbok_match import CACHE, CKPT, OUT, cost, read, sha, write
from springbok_visual import CKPT as VISUAL
from springbok_visual import V2
from springbok_visual import read as vision_info
from train_pilot import metrics
from train_springbok import END


def main():
    c, w, t, model, e, probes = [
        read(f"{name}.json") for name in ("cache", "warm", "train", "model", "evaluation", "probes")
    ]
    tr, va = SPLIT["train"], SPLIT["val"]
    assert c["train"] == w["train"] == t["train"] == probes["train"] == tr
    assert e["validation"] == probes["val"] == va and not set(tr) & set(va) and e["windows"] == 384
    assert c["sha"] == sha(Path(cost.__file__)) and set(c["clips"]) == set(tr)
    assert all(sha(CACHE / f"{n}.cost.npy") == c["clips"][n] for n in tr)
    assert w["sha"] == t["warm"] == sha(CKPT / "warm.pt")
    assert model["sha"] == e["model"] == probes["model"] == sha(CKPT / "match.pt")
    assert sha(PREVIOUS / "joint.pt") == t["base"] == c["joint"] == old("checks.json")["joint"]
    assert sha(PREVIOUS / "calibrated.pt") == old("checks.json")["calibrated"]
    assert sha(VISUAL / "spatial.pt") == vision_info("checks.json")["sha256"]
    src = old("train.json")["spec"]["sources"]
    assert sha(V2) == src["reference"] and all(sha(LABELS / f"{n}-aux.npz") == src["weak"][n] for n in tr)
    assert (
        e["early"] == 0
        and e["late"] > 0
        and max(e["raw_diff"].values()) < 1e-4
        and min(e["action_std"]) > 1e-5
    )
    assert min(t["drive_grad"].values()) > 0 and min(t["grad"].values()) > 0 and min(t["delta"].values()) > 0
    assert len(t["history"]) == t["epochs"] == model["epoch"]
    saved = torch.load(CKPT / "match.pt", weights_only=True, map_location="cpu", mmap=True)
    assert saved["split"] == SPLIT and saved["info"] == t
    assert all(torch.isfinite(x).all() for x in saved["model"].values())
    info = read("history-fit.json")
    final = read("history-eval.json")
    test = read("interventions.json")
    assert info["sha"] == final["model"] == test["model"] == sha(CKPT / "history.pt")
    assert info["model"] == model["sha"] and info["train"] == tr and final["validation"] == va
    assert info["frames"] == 31 * 237 and final["windows"] == 384
    assert final["early"] == 0 and final["late"] > 0 and min(final["action_std"]) > 1e-5
    assert abs(test["scores"]["normal"]["ade5_m"] - final["scores"]["ade5_m"]) < 1e-6
    history = torch.load(CKPT / "history.pt", weights_only=True, map_location="cpu", mmap=True)
    assert history["split"] == SPLIT and history["source"] == model["sha"]
    assert all(torch.equal(v, history["model"]["base." + k]) for k, v in saved["model"].items())
    assert all(torch.isfinite(v).all() for k, v in history["model"].items() if not k.startswith("base."))
    e["scores"]["history"] = final["scores"]
    hashes = {}
    ref = np.load(OUT.parent / "springbok-joint" / "joint.npz")
    for k in ("full", "fixed", "learned", "hidden", "warm", "repeat", "no_learning", "history"):
        file = OUT / f"{k}.npz"
        with np.load(file) as d:
            assert d["names"].tolist() == va and np.array_equal(d["frame_ids"], 4 * END)
            assert d["pred"].shape == (384, 33, 15) and d["action"].shape == (384, 2)
            np.testing.assert_array_equal(d["truth"], ref["truth"])
            np.testing.assert_allclose(d["action_truth"], ref["action_truth"], atol=1e-6)
            assert all(np.isfinite(d[key]).all() for key in d.files if key != "names")
            for key, val in metrics(d["pred"][..., :2], d["truth"][..., :2]).items():
                np.testing.assert_allclose(e["scores"][k][key], val, atol=1e-6)
            if k in ("full", "history"):
                assert d["future"].shape == (384, 32, 16)
                stat = final if k == "history" else e
                np.testing.assert_allclose(d["action"].std(0, ddof=1), stat["action_std"], rtol=1e-5)
        hashes[k] = sha(file)
    cpu = read("unit.json")
    assert cpu["causal"] and cpu["mirror_geometry"] and cpu["finite_blank"] and cpu["max_error_px"] < 0.4
    write(
        "checks.json",
        dict(
            sha=model["sha"],
            history=info["sha"],
            params=sum(t["params"].values()),
            steps=t["epochs"] * t["steps"],
            files=hashes,
            train=31,
            val=8,
            windows=384,
            causal=True,
            gradients=True,
            sources_unchanged=True,
        ),
    )
    print("verified", model["sha"], sum(t["params"].values()))


if __name__ == "__main__":
    main()
