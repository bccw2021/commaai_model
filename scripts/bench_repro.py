"""Matched 30-step sampling, using the same recorded pose, noise, history and anchors in each branch."""

import gc

import numpy as np
import torch
from comma_repro import IMAGES, OUT, SEED, SHA, SPLIT, report
from posttrain_springbok import World
from rollout_repro import ContinuedWorld
from springbok.model import rgb_target
from train_world4b import window
from world import sync_time


@torch.inference_mode()
def benchmark(cls):
    sim = cls()
    times, err, images, plans = [], [], [], []
    real = []
    for i, name in enumerate([SPLIT["train"][0], *SPLIT["val"]]):
        torch.manual_seed(SEED + 1000 + i)
        z, pose, idx, y = window(name, 60, 12)
        z = z.to(sim.dtype)
        z[:, -1] = torch.randn_like(z[:, -1])
        pose = pose.to(sim.dtype)
        pose[:, :-1].zero_()
        mask = torch.ones_like(idx)
        mask[:, -1] = 0
        image = torch.from_numpy(np.load(IMAGES / (name + ".npy"), mmap_mode="c")[60:61]).cuda()
        target = rgb_target(image).permute(0, 2, 3, 1)
        start = sync_time()
        output = sim.model.generate(
            latents=z,
            augments_pos_ref_augment=pose[:, :, :3].contiguous(),
            ref_augment_from_augments_euler=pose[:, :, 3:].contiguous(),
            pose_mask=mask,
            fidxs=idx,
            steps=30,
            num_prefill_frames=14,
            dtype=sim.dtype,
            inference_schedule="linear",
            cfg=2.0,
        )
        pred = output["plan"].float().reshape(1, 2, 33, 15)[:, 0]
        mid = sync_time()
        rgb = sim.dec(output["latents"][0, 0][None].bfloat16()).float().clamp(-1, 1)
        img = ((rgb[0] + 1) * 127.5).byte().cpu().numpy()
        end = sync_time()
        assert img.shape == (128, 256, 6) and img.std() > 2 and torch.isfinite(pred).all()
        if i:
            times.append([mid - start, end - mid, end - start])
            err.append(
                [
                    (pred[:, :, :2] - y[:, :, :2]).norm(dim=-1).mean().item(),
                    (rgb - target).square().mean().item(),
                ]
            )
            images.append(img)
            real.append(((target[0] + 1) * 127.5).byte().cpu().numpy())
            plans.append(pred[0].cpu().numpy())
            print(i, name, times[-1], err[-1])
        else:
            warmup = end - start
    durations = np.array(times)[:, 2]
    return (
        dict(
            source=getattr(sim, "sha", SHA),
            warmup_s=warmup,
            sampling_decode_total_s=times,
            mean_s=float(durations.mean()),
            p95_s=float(np.percentile(durations, 95)),
            fps=float(1 / durations.mean()),
            plan_xy_33_knots_m=float(np.mean(err, axis=0)[0]),
            rgb_mse=float(np.mean(err, axis=0)[1]),
            errors=err,
        ),
        np.stack(images),
        np.stack(plans),
        np.stack(real),
    )


def main():
    data = dict(
        gpu=torch.cuda.get_device_name(),
        steps=30,
        cfg=2,
        seed=SEED + 1000,
        names=SPLIT["val"],
        target=60,
        gap=12,
    )
    arrays = {}
    for name, cls in [("continued", ContinuedWorld), ("original", World)]:
        stats, images, plans, actual = benchmark(cls)
        print(name, stats)
        data[name] = stats
        if "recorded" in arrays:
            np.testing.assert_array_equal(arrays["recorded"], actual)
        arrays.update(recorded=actual)
        arrays[name] = images
        arrays[name + "_plans"] = plans
        gc.collect()
        torch.cuda.empty_cache()
        torch.compiler.reset()
    np.savez(OUT / "bench.npz", **arrays)
    report("bench.json", data)


if __name__ == "__main__":
    main()
