"""Learn to select matches on 31 clips. Motion priors use only adjacent images and their history."""

from pathlib import Path

import numpy as np
import torch
from springbok import LABELS, SPLIT
from springbok_match import CACHE, CKPT, SEED, cost, read, sha, write
from springbok_match.matcher import Matcher, reflection, supervision
from springbok_visual.model import PARITY
from train_springbok import save


def data():
    meta = read("cache.json")
    names = SPLIT["train"]
    assert meta["train"] == names and not set(names) & set(SPLIT["val"])
    assert meta["sha"] == sha(Path(cost.__file__))
    files = [CACHE / f"{n}.cost.npy" for n in names]
    assert all(sha(f) == meta["clips"][n] for f, n in zip(files, names, strict=True))
    x = torch.from_numpy(np.stack([np.load(f) for f in files])).cuda()
    y = torch.from_numpy(np.stack([np.load(LABELS / f"{n}.npz")["plan"][1:] for n in names])).cuda()
    assert torch.equal(x[:1], reflection(reflection(x[:1])))
    return x.flatten(0, 1), y.flatten(0, 1)


def main():
    torch.manual_seed(SEED)
    x, y = data()
    net = Matcher().cuda()
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.01, fused=True)
    epochs = 12
    indices = torch.cat([torch.arange(0, 240, 10, device="cuda") + j * 249 for j in range(31)])
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.004, total_steps=epochs * 31, pct_start=0.10)
    stats = []
    for epoch in range(epochs):
        values = []
        ix = indices[torch.randperm(len(indices), device="cuda")] + torch.randint(
            10, indices.shape, device="cuda"
        )
        for ids in ix.split(24):
            idx = ids[:, None] + torch.arange(10, device="cuda")
            inp, gt = x[idx], y[idx]
            mask = torch.rand(24, 1, 1, device="cuda") < 0.5
            inp = torch.where(mask, reflection(inp), inp)
            gt = torch.where(mask[..., None], gt * gt.new_tensor(PARITY[:15]), gt)
            opt.zero_grad(set_to_none=True)
            pred = net(inp)
            loss = supervision(pred, gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            values.append(
                torch.stack(
                    [
                        loss.detach(),
                        *(
                            (pred[k].detach() - gt[..., 0, i]).abs().mean()
                            for k, i in [("speed", 3), ("yaw", 14), ("accel", 6)]
                        ),
                    ]
                )
            )
        row = torch.stack(values).mean(0).tolist()
        print(epoch + 1, row)
        stats.append(dict(epoch=epoch + 1, loss=row[0], speed=row[1], yaw=row[2], accel=row[3]))
    path = CKPT / "warm.pt"
    save(path, dict(model=net.state_dict(), train=SPLIT["train"]))
    write("warm.json", dict(train=SPLIT["train"], history=stats, sha=sha(path)))


if __name__ == "__main__":
    main()
