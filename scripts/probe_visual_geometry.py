"""Post-training linear probes against a frozen local visual reference. No policy targets or human labels."""

import numpy as np
import torch
from comma_repro.student import Student
from openpilot.selfdrive.modeld.constants import ModelConstants
from probe_visual import apply, fit
from spatial_visual import grid_features, tiles
from springbok import IMAGES
from springbok.model import pair_frames
from springbok_visual import CACHE, CKPT, SPLIT, V2, read, sha, write
from train_springbok import END


def reference_train():
    meta = read("targets.json")
    assert meta["source"] == sha(V2) and meta["names"] == SPLIT["train"]
    pieces = []
    for n in SPLIT["train"]:
        f = CACHE / f"{n}.target.npy"
        assert sha(f) == meta["hashes"][n]
        pieces.append(torch.from_numpy(np.load(f, mmap_mode="c")[0]).cuda())
    return torch.cat(pieces).float()


def reference_val(ref):
    segments = []
    for n in SPLIT["val"]:
        frames = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()
        pairs = pair_frames(frames[None])[0, END - 1]
        _, grid = ref.encode(pairs[:, None])
        segments.append(grid[:, 0].half().float())
    return torch.cat(segments)


def geometry(ref, tokens):
    pieces = []
    for x in tokens.mean(1).split(128):
        lines, prob, edges, _, _ = torch.vmap(ref.point_one)(x)
        a = lines[:, :264].reshape(-1, 4, 33, 2)[:, 1:3, :17, 0]
        b = edges[:, :132].reshape(-1, 2, 33, 2)[:, :, :17, 0]
        pieces.append(torch.cat([a.flatten(1), b.flatten(1), prob[:, 1::2].sigmoid()], -1))
    return torch.cat(pieces)


def score(pred, truth):
    diff = (pred - truth).abs()
    return dict(
        lane=float(diff[:, :34].mean()), edge=float(diff[:, 34:68].mean()), prob=float(diff[:, 68:].mean())
    )


@torch.no_grad()
def main():
    assert read("grid-evaluation.json")["sha256"] == sha(CKPT / "spatial.pt")
    ref = Student().eval().requires_grad_(False).cuda()
    guide = reference_train()
    train = geometry(ref, guide)
    models = {}
    for tag in ("base", "tuned"):
        train_f = tiles(SPLIT["train"], tag)[:, :, 0].flatten(0, 1)
        basis = torch.load(CKPT / f"{tag}-basis.pt", map_location="cuda", weights_only=True)["basis"]
        # Remove average positional structure on the training split before predicting shared features.
        mx, my = train_f.mean(0), guide.mean(0)
        w = fit((train_f - mx).flatten(0, 1), (guide - my).flatten(0, 1))
        models[tag] = dict(
            basis=basis,
            mean=fit(train_f.mean(1), train),
            grid=fit(grid_features(train_f, basis), train),
            mx=mx,
            my=my,
            w=w,
        )
    # Validation reference is for diagnostics only and never cached for training.
    guide = reference_val(ref)
    truth = geometry(ref, guide)
    result = dict(
        model=sha(V2),
        reference="Scarab-V2 point_policy",
        max_x=ModelConstants.X_IDXS[16],
        train=len(train),
        val=len(truth),
        alpha=0.01,
        constant=score(train.mean(0), truth),
    )
    for tag, d in models.items():
        f = tiles(SPLIT["val"], tag)[:, END - 1, 0].flatten(0, 1)
        tgt = guide - d["my"]
        pred = apply(f - d["mx"], d["w"])
        metrics = dict(
            mean=score(apply(f.mean(1), d["mean"]), truth),
            grid=score(apply(grid_features(f, d["basis"]), d["grid"]), truth),
            token_r2=float(1 - (tgt - pred).square().sum() / tgt.square().sum()),
        )
        result[tag] = metrics
    print(result)
    write("geometry.json", result)


if __name__ == "__main__":
    main()
