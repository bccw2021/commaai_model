"""Encode calibrated pairs from pixels, including a separate reflection for odd/even readouts."""

import time

import numpy as np
import torch
from springbok import IMAGES, LABELS
from springbok.model import Vision, pair_frames
from springbok_visual import CACHE, CKPT, PARENT, SPLIT, V2, flip, read, sha, write
from train_visual_encoder import EPOCHS, load_encoder


@torch.no_grad()
def encode(net, images):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tiles = [net(x[None])[0].float() for x in images.split(80)]
    f = torch.cat(tiles)
    assert f.shape == (249, 32, 512) and torch.isfinite(f).all()
    return f


@torch.no_grad()
def main():
    ts = time.monotonic()
    file = CKPT / f"encoder-{EPOCHS}.pt"
    state = torch.load(file, weights_only=True, mmap=True, map_location="cpu")
    info = read("encoder.json")
    assert info == state["info"] and info["train"] == SPLIT["train"]
    assert info["guide"] == sha(V2) and info["source"] == sha(PARENT)
    old = load_encoder().eval()
    new = Vision()
    new.load_state_dict(state["vision"], strict=True)
    new = new.to(device="cuda", memory_format=torch.channels_last).eval()
    diff = {}
    for key, w in new.named_parameters():
        ref = old.get_parameter(key)
        group = ".".join(key.split(".")[:3]) if key.startswith("encoder.stages") else key.split(".")[0]
        d = diff.setdefault(group, dict(numel=0, changed=0, tensors=0))
        d["numel"] += w.numel()
        d["changed"] += int((w != ref).sum().item())
        d["tensors"] += 1
    assert all(grp["changed"] > 0 for grp in diff.values())
    meta = dict(source=info["source"], sha256=sha(file), changed=diff, split=SPLIT, segments={})
    print("weights", diff)
    for i, name in enumerate(SPLIT["train"] + SPLIT["val"]):
        imgs = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")).cuda()
        pairs = pair_frames(imgs[None])[0]
        rev = flip(pairs)
        for tag, net in [("base", old), ("tuned", new)]:
            if tag == "base":
                orig = torch.from_numpy(np.load(LABELS / f"{name}.tokens.npy")[1:]).cuda()
                if i == 0 or name in SPLIT["val"]:
                    torch.testing.assert_close(encode(net, pairs), orig, atol=0, rtol=0)
            else:
                orig = encode(net, pairs)
            inverse = encode(net, rev)
            values = torch.stack([orig, inverse], 1)
            path = CACHE / f"{name}.{tag}.npy"
            np.save(path, values.cpu().numpy())
            meta["segments"].setdefault(name, {})[tag] = sha(path)
        print(i + 1, name, round(time.monotonic() - ts, 1))
    meta["seconds"] = time.monotonic() - ts
    write("encoded.json", meta)


if __name__ == "__main__":
    main()
