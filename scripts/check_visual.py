"""Offline checks for model lineage, fixed evaluation windows, interventions and segment sensitivity."""

import numpy as np
import torch
from springbok import LABELS
from springbok.teacher import OUT as PRIOR
from springbok_visual import CKPT, OUT, PARENT, SEED, SPLIT, V2, read, sha, write
from train_springbok import END
from train_teacher import scores
from train_visual_encoder import EPOCHS


def verify_weights():
    def load(name):
        return torch.load(CKPT / name, map_location="cpu", mmap=True, weights_only=True)

    vision = load(f"encoder-{EPOCHS}.pt")["vision"]
    state = load("spatial.pt")["model"]
    for name, value in vision.items():
        assert torch.equal(state["teacher.base.vision." + name], value)
    for name, value in load("tuned-grid.pt").items():
        assert torch.equal(state[name], value)
    assert state["weight"][:, :, :495:15].abs().max() > 0


def median_probe(names, truth):
    columns = [3, 6, 14]
    train = np.concatenate([np.load(LABELS / f"{n}.npz")["plan"][1:, 0, columns] for n in names])
    constant = np.median(train, axis=0)
    mae = np.abs(truth[:, 0, columns] - constant).mean(0)
    return {
        k: dict(value=float(c), mae=float(m))
        for k, c, m in zip(["speed", "acceleration", "yaw_rate"], constant, mae, strict=True)
    }


def contrast(before, after):
    # Windows and their future labels overlap. Resample whole clips, preserving each pair.
    diff = np.array(before) - np.array(after)
    idx = np.random.default_rng(SEED).integers(0, len(diff), size=(20000, len(diff)))
    return dict(
        gain=float(diff.mean()),
        relative=float(diff.mean() / np.mean(before)),
        improved=int((diff > 0).sum()),
        clip_gain=diff.tolist(),
        percentile95=np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist(),
        leave_one_out=((diff.sum() - diff) / (len(diff) - 1)).tolist(),
    )


def main():
    enc, meta = read("encoder.json"), read("encoded.json")
    ev, grid = read("evaluation.json"), read("grid-evaluation.json")
    replay, export = read("replay.json"), read("export.json")
    sp, pr = read("spatial.json"), read("probes.json")
    tr, va = SPLIT["train"], SPLIT["val"]
    assert len(tr) == 31 and len(va) == 8 and len(set(tr + va)) == 39
    assert meta["split"] == SPLIT and enc["train"] == tr == read("targets.json")["names"] == export["names"]
    assert enc["guide"] == read("geometry.json")["model"] == sha(V2)
    assert enc["source"] == meta["source"] == grid["source"] == sha(PARENT)
    assert enc["epochs"] == EPOCHS and sum(q["numel"] for q in meta["changed"].values()) == enc["params"]
    assert min(enc["gradients"].values()) > 0 and min(enc["deltas"].values()) > 0
    assert meta["sha256"] == ev["encoder"] == grid["encoder"] == sha(CKPT / f"encoder-{EPOCHS}.pt")
    assert ev["sha256"] == sha(CKPT / "teacher.pt")
    assert grid["sha256"] == replay["sha256"] == export["model"] == sha(CKPT / "spatial.pt")
    verify_weights()
    assert export["sha256"] == sha(OUT / "training-targets.npz")
    with np.load(OUT / "training-targets.npz") as t:
        assert t["names"].tolist() == tr and np.array_equal(t["indices"], np.arange(10, 250))
        assert t["teacher_sha"].item() == grid["sha256"] and t["lag"].tolist() == [0.3, 0.5]
        for k, size in (("plan", (31, 240, 33, 15)), ("action", (31, 240, 2))):
            assert t[k].shape == size and np.isfinite(t[k]).all()
    assert replay["early"] == 0 and replay["late"] > 0 and replay["clips"] == va
    assert replay["windows"] == len(END) * len(va) and replay["pairs"] == 249 * len(va)
    for k, d in replay["results"].items():
        assert d["max_abs"]["plan"] < 1e-3 and d["max_abs"]["action"] < 1e-4
    assert sp["train"] == tr and sp["val"] == va
    for tag in ("base", "tuned"):
        assert sp[tag]["mean"]["single"] == pr[tag]["single"]
    predictions = {"previous": PRIOR / "motion.npz"}
    refs = {
        "masked": ev["scores"]["masked"],
        "base": ev["scores"]["base"],
        "tuned": ev["scores"]["tuned"],
        "road": grid["scores"]["road"],
        "grid-base": grid["scores"]["base"],
        "grid-tuned": grid["scores"]["tuned"],
    }
    predictions.update({k: OUT / f"{k}.npz" for k in refs})
    result = dict(
        sha256=grid["sha256"],
        encoder=grid["encoder"],
        changed=sum(q["changed"] for q in meta["changed"].values()),
        val=va,
        scores={},
        per_clip={},
        comparisons={},
    )
    prior = np.load(predictions["previous"])
    result["median_probe"] = median_probe(tr, prior["truth"])
    for k, path in predictions.items():
        a = np.load(path)
        assert a["names"].tolist() == va and np.array_equal(a["frame_ids"], 4 * END)
        for field in ("truth", "action_truth"):
            np.testing.assert_array_equal(a[field], prior[field])
        arrays = [a[key] for key in ("pred", "action", "truth", "action_truth")]
        assert all(np.isfinite(v).all() and len(v) == len(va) * len(END) for v in arrays)
        measured = scores(*arrays)
        if k in refs:
            for name, v in measured.items():
                np.testing.assert_allclose(v, refs[k][name], rtol=1e-6, atol=1e-6)
        result["scores"][k] = measured
        result["per_clip"][k] = [
            scores(*[v[j : j + len(END)] for v in arrays]) for j in range(0, len(arrays[0]), len(END))
        ]
    for first, last in (
        ("previous", "grid-tuned"),
        ("masked", "road"),
        ("road", "grid-tuned"),
        ("grid-base", "grid-tuned"),
    ):
        values = [[m["ade5_m"] for m in result["per_clip"][k]] for k in (first, last)]
        result["comparisons"][f"{first}_vs_{last}"] = contrast(*values)
    for method in ("mean", "grid"):
        for key in ("speed", "yaw_rate", "acceleration"):
            values = [[m[key]["mae"] for m in sp[k][method]["per_clip"]] for k in ("base", "tuned")]
            result["comparisons"][f"{method}_{key}"] = contrast(*values)
    write("checks.json", result)
    print("verified", result["changed"], "weights changed", grid["sha256"])
    for key, d in result["comparisons"].items():
        print(key, d["gain"], d["improved"], d["percentile95"])


if __name__ == "__main__":
    main()
