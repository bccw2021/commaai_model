"""Fit a regional road readout first and learn the remaining corrections from ConvNeXt."""

import json

import numpy as np
import torch
from fit_visual import fit, measure, motion, windows
from spatial_visual import grid_cache
from springbok.teacher import CACHE as MOTION
from springbok.teacher import code_hashes, load_teacher
from springbok_visual import CKPT, PARENT, SPLIT, read, sha, write
from springbok_visual.model import descriptors
from springbok_visual.spatial import SpatialTeacher, road_features
from train_springbok import save
from train_teacher import history
from train_visual_encoder import EPOCHS


def motion_cache(names):
    for filename, key in (("features", "springbok.motion"), ("sweep", "springbok.sweep")):
        assert json.loads((MOTION / f"{filename}.json").read_text()) == dict(
            split=SPLIT, sha=code_hashes()[key]
        )

    def read_clip(n):
        return np.concatenate(
            [np.load(MOTION / f"{n}.npy"), np.load(MOTION / f"{n}.sweep.npy").reshape(250, -1)], -1
        )

    return torch.from_numpy(np.stack([read_clip(n) for n in names])).cuda()


def inputs(names, train, tag=None, basis=None):
    ids = windows(names, train)
    if tag is None:
        z = motion_cache(names)
        encode = road_features
    else:
        z = grid_cache(names, tag, basis)
        z = torch.cat([torch.zeros_like(z[:, :1]), z], 1)
        encode = descriptors
    z = z.flatten(0, 1)
    return torch.cat([encode(z[history(i)])[:, -1] for i in ids.split(128)])


def correct(p, a, delta):
    return p + delta[:, :495].view(-1, 33, 15), a + delta[:, 495:]


@torch.no_grad()
def main():
    meta = read("encoded.json")
    probes = read("spatial.json")
    path = CKPT / f"encoder-{EPOCHS}.pt"
    assert meta["split"] == SPLIT and meta["sha256"] == sha(path) and meta["source"] == sha(PARENT)
    tr, va = SPLIT["train"], SPLIT["val"]
    net = SpatialTeacher(load_teacher(PARENT)[0]).cuda().eval()
    p, a, gt, y = motion(net, tr, True)
    stats = dict(train=tr, val=va, heads={}, scores={}, encoder=meta["sha256"], source=meta["source"])
    err = torch.cat([(gt - p).flatten(1), y - a], -1)
    road = inputs(tr, True)
    stats["heads"]["road"] = fit(net.road, road, err)
    err = err - net.road.correct(road)
    saved = {}
    for tag in ("base", "tuned"):
        source = CKPT / f"{tag}-basis.pt"
        assert sha(source) == probes[tag]["sha"]
        state = torch.load(source, weights_only=True, map_location="cpu")
        assert state["train"] == tr and state["source"] == meta["source" if tag == "base" else "sha256"]
        net.basis.copy_(state["basis"])
        x = inputs(tr, True, tag, net.basis)
        stats["heads"][tag] = fit(net, x, err)
        saved[tag] = {key: getattr(net, key).clone() for key in ("basis", "mean", "scale", "weight")}
        save(CKPT / f"{tag}-grid.pt", saved[tag])
    net.teacher.base.vision.load_state_dict(
        torch.load(path, weights_only=True, map_location="cpu", mmap=True)["vision"]
    )
    save(
        CKPT / "spatial.pt",
        dict(
            model=net.state_dict(),
            features=code_hashes(),
            split=SPLIT,
            encoder=meta["sha256"],
            source=meta["source"],
        ),
    )
    stats["sha256"] = sha(CKPT / "spatial.pt")
    p, a, gt, y = motion(net, va, False)
    p, a = correct(p, a, net.road.correct(inputs(va, False)))
    stats["scores"]["road"] = measure(p, a, gt, y, "road")
    for tag in ("base", "tuned"):
        for key, value in saved[tag].items():
            getattr(net, key).copy_(value)
        delta = net.correct(inputs(va, False, tag, net.basis))
        stats["scores"][tag] = measure(*correct(p, a, delta), gt, y, "grid-" + tag)
    print(stats["scores"])
    write("grid-evaluation.json", stats)


if __name__ == "__main__":
    main()
