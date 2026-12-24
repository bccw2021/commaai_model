"""Validate a trainable FastViT + causal policy on a fixed real batch. No pretrained weights."""

import json

import numpy as np
import timm
import torch
from segment import ROOT, TIMES, Segment
from torch import nn


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = timm.create_model("fastvit_t12", in_chans=24, num_classes=0, pretrained=False)
        self.project = nn.Linear(self.vision.num_features, 512)
        self.pos = nn.Parameter(torch.randn(1, 10, 512) * 0.01)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    512, 8, dim_feedforward=1024, dropout=0.0, batch_first=True, norm_first=True
                )
                for _ in range(4)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, len(TIMES) * 2))

    def forward(self, x):
        b, t = x.shape[:2]
        tokens = self.project(self.vision(x.flatten(0, 1))).view(b, t, 512) + self.pos
        mask = torch.ones(t, t, device=x.device, dtype=torch.bool).triu(1)
        for block in self.blocks:
            tokens = block(tokens, src_mask=mask, is_causal=True)
        return self.head(tokens[:, -1]).view(b, -1, 2)


def main():
    torch.manual_seed(2026)
    s = Segment()
    ends = [160, 300, 480, 600]
    frames = {
        i: s.pack(pair)
        for i, pair in s.frames(max(ends) + 1)
        if any(0 <= end - i <= 40 and (end - i) % 4 == 0 for end in ends)
    }
    batch = np.stack(
        [
            [
                np.concatenate([frames[i - 4], frames[i]], axis=1).reshape(24, 128, 256)
                for i in range(end - 36, end + 1, 4)
            ]
            for end in ends
        ]
    )
    x = (torch.as_tensor(batch, device="cuda", dtype=torch.float32) - 127.5) / 63.75
    y = torch.as_tensor(np.stack([s.reference(i)[:, :2] for i in ends]), device="cuda", dtype=torch.float32)
    y = y / y.new_tensor([100.0, 10.0])
    model = Probe().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4)
    losses = []
    for step in range(10):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.smooth_l1_loss(model(x), y)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        print(step, loss.item(), grad.item())
    assert losses[-1] < losses[0] and np.isfinite(losses).all()
    result = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        timm=timm.__version__,
        params=sum(p.numel() for p in model.parameters()),
        batch_shape=list(x.shape),
        frame_ids=ends,
        loss=losses,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    (ROOT / "evidence/fastvit_train.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
