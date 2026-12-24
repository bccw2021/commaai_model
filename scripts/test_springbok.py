"""Deterministic component checks that need no GPU or downloads."""

import numpy as np
import torch
from posttrain_springbok import reference
from segment import TIMES
from springbok.loss import action_target, laplace
from springbok.model import Temporal, pair_frames, rgb_target, rgb_to_pack
from springbok.td3 import GAMMA, smoothness, transitions


def main():
    x = torch.arange(3 * 2 * 6).reshape(1, 3, 2, 6, 1, 1)
    frames = pair_frames(x)
    assert frames[0, 1, :, 0, 0].tolist() == list(range(12, 18)) + list(range(24, 30)) + list(
        range(18, 24)
    ) + list(range(30, 36))
    rgb = torch.zeros(1, 6, 128, 256)
    with np.testing.assert_raises(ValueError):
        rgb_to_pack(rgb.permute(0, 2, 3, 1))
    rgb[:, 0] = 1
    rgb[:, 3] = -1
    torch.testing.assert_close(rgb_target(rgb_to_pack(rgb)), rgb, atol=0.012, rtol=0)
    times = torch.tensor(TIMES, dtype=torch.float32)
    gt = torch.zeros(3, 2, 33, 15)
    gt[..., 3] = 20 + times * 2
    gt[..., 6] = 2
    gt[..., 11] = times * 0.03
    gt[..., 14] = 0.03
    lag = torch.tensor([0.35, 0.5]).expand(3, 2, 2)
    torch.testing.assert_close(
        action_target(gt, lag, times), torch.tensor([0.6, 2.0]).expand(3, 2, 2), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(reference(gt[0, 0].numpy()), [21.2 * 0.03, 2], atol=1e-6)
    assert torch.equal(laplace(gt, gt, torch.zeros_like(gt)), torch.zeros_like(gt))
    data = transitions(list(range(19)), list(range(18)), [None] * 3 + [1.0] * 15)
    assert len(data) == 11 and data[0] == (3, 3, sum(GAMMA**i for i in range(5)), 8) and data[-1][-1] == 18
    a = torch.zeros(1, 2)
    assert smoothness(dict(previous=a, speed=torch.ones(1, 1), prev_curve=a[:, :1]), a) == 0
    m = Temporal().eval()
    mask = m.mask
    assert mask[0, :32].all() and not mask[0, 32:].any() and mask[-1].all()
    print("Passed packed camera order, RGB roundtrip, action, forecast, Laplace, TD3, mask")


if __name__ == "__main__":
    main()
