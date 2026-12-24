"""Compare global pooling to position-preserving descriptors, at the same output width."""

import numpy as np
import torch
from probe_visual import apply, fit, labels, score
from springbok_visual import CACHE, CKPT, SPLIT, read, sha, write
from springbok_visual.spatial import grid_features
from train_springbok import END, save


def tiles(names, tag):
    return torch.stack(
        [torch.from_numpy(np.load(CACHE / f"{n}.{tag}.npy", mmap_mode="c")).cuda() for n in names]
    )


def projection(x):
    # Remove constant position biases before estimating the shared channel subspace.
    mean = x.mean((0, 1, 2))
    flat = (x - mean).flatten(0, -2)
    values, vectors = torch.linalg.eigh(flat.T @ flat / len(flat))
    return vectors[:, -16:].contiguous(), float(values[-16:].sum() / values.sum())


def grid_cache(names, tag, basis):
    return grid_features(tiles(names, tag), basis)


def probes(x, z, train, val):
    a = fit(x[:, :, 0].flatten(0, 1), train.flatten(0, 1))
    single = apply(z[:, :, 0], a)
    sign = train.new_tensor([1, -1, 1, -1, 1, -1])
    b = fit(x.flatten(0, 2), torch.stack([train, train * sign], dim=2).flatten(0, 2))
    avg = (apply(z[:, :, 0], b) + apply(z[:, :, 1], b) * sign) * 0.5
    return dict(
        single=score(single, val),
        reflected=score(avg, val),
        per_clip=[score(p, y) for p, y in zip(single, val, strict=True)],
    )


@torch.no_grad()
def main():
    meta = read("encoded.json")
    assert meta["split"] == SPLIT
    tr, va = SPLIT["train"], SPLIT["val"]
    y = labels(tr)
    truth = labels(va)[:, END - 1]
    report = dict(width=512, alpha=0.01, train=tr, val=va)
    # Freeze channel projections before any evaluation.
    for tag in ("base", "tuned"):
        assert all(sha(CACHE / f"{n}.{tag}.npy") == meta["segments"][n][tag] for n in tr + va)
        basis, frac = projection(tiles(tr, tag))
        file = CKPT / f"{tag}-basis.pt"
        save(file, dict(train=tr, basis=basis.cpu(), source=meta["source" if tag == "base" else "sha256"]))
        report[tag] = dict(variance=frac, sha=sha(file))
    for tag in ("base", "tuned"):
        x, z = tiles(tr, tag), tiles(va, tag)[:, END - 1]
        basis = torch.load(CKPT / f"{tag}-basis.pt", map_location="cuda", weights_only=True)["basis"]
        for key, mapper in [("mean", lambda t: t.mean(-2)), ("grid", lambda t: grid_features(t, basis))]:
            result = probes(mapper(x), mapper(z), y, truth)
            report[tag][key] = result
            print(tag, key, result["single"])
    write("spatial.json", report)


if __name__ == "__main__":
    main()
