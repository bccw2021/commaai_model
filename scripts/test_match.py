"""Small CPU tests for packed luma, horizontal parity, angular sign, no-future dependence and dead texture."""

import numpy as np
import torch
from springbok import IMAGES, SPLIT
from springbok.motion import luma
from springbok_match import CKPT, write
from springbok_match.cost import gray, rotation, sequence, tracks
from springbok_match.matcher import Matcher, reflection
from train_joint import mirror_images


@torch.no_grad()
def test():
    torch.manual_seed(259)
    frames = torch.from_numpy(np.load(IMAGES / f"{SPLIT['train'][0]}.npy", mmap_mode="c")[:11])[None]
    np.testing.assert_array_equal(gray(frames).numpy(), luma(frames.numpy()))
    assert torch.equal(gray(frames).flip(-1), gray(mirror_images(frames)))
    features = sequence(frames)
    assert torch.equal(reflection(reflection(features)), features)
    net = Matcher().eval()
    net.load_state_dict(torch.load(CKPT / "warm.pt", map_location="cpu", weights_only=True)["model"])
    flipped = net(reflection(features))
    base = net(features)
    # Fixed camera geometry must be odd. The unconstrained temporal MLP need not be equivariant.
    torch.testing.assert_close(
        net(reflection(features), fixed=True)["yaw"], -net(features, fixed=True)["yaw"], atol=5e-6, rtol=0.0
    )
    learned_gap = float((flipped["yaw"] + base["yaw"]).abs().max())
    assert (flipped["yaw"] * base["yaw"]).mean() < 0
    # Shift the current texture left by nine pixels. The displacement in the preceding frame is positive.
    a = torch.rand(2, 256, 512) * 255
    b = a.roll(-9, dims=-1)
    y, p = rotation(tracks(a, b))
    err = float((y * 455 - 9).abs().max())
    assert err < 0.4 and (p * 455).abs().max() < 0.4
    other = frames.clone()
    other[:, 6:] = 0
    reverse = net(sequence(other))
    assert all(torch.equal(base[k][:, :5], reverse[k][:, :5]) for k in base)
    blank = net(sequence(torch.zeros_like(frames)))
    assert all(v.isfinite().all() for v in blank.values())
    print("CPU checks", err)
    write(
        "unit.json",
        dict(
            luma=True,
            mirror_geometry=True,
            warm_mirror_yaw_gap=learned_gap,
            causal=True,
            finite_blank=True,
            shift_px=9,
            max_error_px=err,
        ),
    )


if __name__ == "__main__":
    test()
