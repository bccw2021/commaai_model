"""Action-conditioned closed-loop 4B rollouts for residual TD3. Offline simulation only."""

import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch
from segment import TIMES
from springbok import CKPT, IMAGES, LABELS, OUT, SPLIT
from springbok.model import HISTORY, pair_frames, rgb_target, rgb_to_pack
from springbok.td3 import DT, TD3, transitions
from train_springbok import SEED, restore, save
from world import load_models

START = 60
RL = OUT / "posttrain"


def reference(plan):
    # Lateral acceleration from v_forward * yaw_rate at the 0.6s point of the old forecast.
    vx, ax, yaw_rate = (float(np.interp(0.6, TIMES, plan[:, j])) for j in (3, 6, 14))
    return np.array([vx * yaw_rate, ax])


class World:
    def __init__(self):
        self.model, self.meta, self.enc, self.dec = load_models()
        self.dtype = self.meta["in_dtype"]["latents"]
        self.frames = self.meta["in_shape"]["latents"][1]
        self.history = self.frames - 6

    @torch.inference_mode()
    def reset(self, images, n):
        pixels = rgb_target(images).to(dtype=torch.bfloat16)
        self.z = self.enc(pixels).to(self.dtype)
        self.context = self.z[START - self.history + 1 : START + 1]
        self.future = self.z[START + 1 + n : START + 1 + n + 5]
        self.remaining = n

    @torch.inference_mode()
    def step(self, vel, a):
        speed = max(0.0, vel + float(a[1]) * DT)
        yaw = float(a[0]) / max(vel, 1.0) * DT
        dist = (speed + vel) * 0.5 * DT
        x = torch.cat([self.future, self.context, torch.randn_like(self.context[:1])])[None]
        pos = x.new_zeros(1, self.frames, 3)
        euler = torch.zeros_like(pos)
        pos[0, -1, 0] = dist * math.cos(yaw / 2)
        pos[0, -1, 1] = dist * math.sin(yaw / 2)
        euler[0, -1, 2] = yaw
        mask = torch.ones(1, self.frames, dtype=torch.long, device="cuda")
        mask[0, -1] = 0
        idx = torch.cat(
            [
                torch.arange(self.history + self.remaining, self.history + self.remaining + 5),
                torch.arange(self.history + 1),
            ]
        )[None].cuda()
        out = self.model.generate(
            latents=x,
            augments_pos_ref_augment=pos,
            ref_augment_from_augments_euler=euler,
            pose_mask=mask,
            fidxs=idx,
            steps=30,
            num_prefill_frames=self.frames - 1,
            dtype=self.dtype,
            inference_schedule="linear",
            cfg=2.0,
        )
        latent = out["latents"][0, 0]
        plan = out["plan"][0].flatten()
        plan = plan[: plan.numel() // 2].reshape(33, 15).float().cpu().numpy()
        self.context = torch.cat((self.context[1:], latent[None]))
        self.remaining -= 1
        rgb = self.dec(latent[None].bfloat16()).float().clamp(-1, 1)
        assert rgb.shape == (1, 128, 256, 6)
        rgb = rgb.permute(0, 3, 1, 2).contiguous()
        if not torch.isfinite(rgb).all() or not np.isfinite(plan).all() or rgb.std() < 0.02:
            raise ArithmeticError("Invalid generated frame or plan")
        return speed, rgb, plan


@torch.no_grad()
def episode(world, net, actor, name, tag, n, seed, explore, *, destination=RL):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # Input to the policy never contains the future context used by the simulator.
    images = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")[: START + n + 6]).cuda()
    init = np.load(LABELS / f"{name}.npz")["plan"][START, 0]
    speed = max(0.0, float(init[3]))
    achieved = np.array([speed * init[14], init[6]], np.float32)
    lag = np.array([0.3, 0.5], np.float32)
    est = lag + (rng.normal(0, 0.025, 2).astype(np.float32) if explore else 0)
    lag_t = torch.as_tensor(est, device="cuda")[None]
    world.reset(images, n)
    prev = images[START : START + 1]
    features = net.vision(pair_frames(images[None, START - HISTORY : START + 1]))
    cmd = achieved.copy()
    curvature = cmd[0] / max(speed, 1.0) ** 2
    states, commands, plans, rewards, frames, rows = [], [], [], [], [], []
    for i in range(n + 1):
        output = net.policy(features, lag_t[:, None].expand(1, HISTORY, 2))
        state = dict(
            features=features,
            base=output["action"][:, -1],
            embedding=output["embedding"][:, -1],
            speed=features.new_tensor([[speed]]),
            previous=features.new_tensor(cmd[None]),
            prev_curve=features.new_tensor([[curvature]]),
            lag=lag_t,
            achieved=features.new_tensor(achieved[None]),
        )
        states.append(state)
        if i == n:
            break
        command = state["base"] if actor is None else actor(state)
        cmd = command[0].cpu().numpy().copy()
        if explore:
            cmd += rng.normal(0, 0.12, 2)
        cmd = np.clip(cmd, -4, 4)
        commands.append(features.new_tensor(cmd[None]))
        curvature = cmd[0] / max(speed, 1.0) ** 2
        # Local actuator approximation. Each acceleration tracks its command with its own lag.
        achieved = achieved + (cmd - achieved) * (1.0 - np.exp(-DT / lag))
        speed, rgb, plan = world.step(speed, achieved)
        plans.append(plan)
        # Transition i ends at t=(i+1)*dt. Compare with the plan from three frames earlier.
        target = reference(plans[i - 3]) if i >= 3 else None
        reward = max(0.0, 3.0 - float(abs(target - achieved).sum())) if target is not None else None
        rewards.append(reward)
        rows.append(
            dict(
                step=i,
                speed=speed,
                action=cmd.tolist(),
                achieved=achieved.tolist(),
                target=None if target is None else target.tolist(),
                reward=reward,
            )
        )
        frames.append(((rgb[0] + 1) * 127.5).byte().cpu().numpy())
        current = rgb_to_pack(rgb)
        feat = net.vision(pair_frames(torch.stack((prev, current), dim=1)))
        features = torch.cat((features[:, 1:], feat), dim=1)
        prev = current
        if i == 0 or (i + 1) % 5 == 0:
            print(tag, i + 1, speed, cmd, reward)
    np.savez(destination / f"{tag}.npz", generated=frames, plans=plans)
    data = transitions(states, commands, rewards)
    summary = dict(
        tag=tag,
        segment=name,
        seed=seed,
        explore=explore,
        frames=n,
        scored=n - 3,
        mean_reward=float(np.mean(rewards[3:])),
        transitions=len(data),
        lag=est.tolist(),
        steps=rows,
    )
    (destination / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    del summary["steps"]
    print(summary)
    return data, summary


def main(frames):
    assert 14 <= frames <= 40
    tic = time.monotonic()
    RL.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED)
    base, epoch = restore(CKPT / "best.pt")
    base.requires_grad_(False)
    version = [p._version for p in base.parameters()]
    trainer = TD3(base)
    world = World()
    reports = []
    for i, idx in enumerate((0, 5)):
        samples, report = episode(
            world, base, trainer.actor, SPLIT["train"][idx], f"train-{i}", frames, SEED + i, True
        )
        reports.append(report)
        trainer.buffer.extend(samples)
        for _ in range(12):
            trainer.update()
        print("TD3", len(trainer.buffer), trainer.log[-1])
    digest = hashlib.file_digest((CKPT / "best.pt").open("rb"), "sha256").hexdigest()
    assert version == [p._version for p in base.parameters()]
    path = CKPT / "residual-td3.pt"
    save(
        path,
        dict(
            base_sha256=digest,
            actor=trainer.actor.state_dict(),
            critics=trainer.critics.state_dict(),
            actor_target=trainer.actor_target.state_dict(),
            critic_targets=trainer.critic_targets.state_dict(),
            history=trainer.log,
            train_segments=[r["segment"] for r in reports],
        ),
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    trainer.actor.load_state_dict(state["actor"])
    trainer.actor.eval()
    assert torch.count_nonzero(trainer.actor.correction[-1].weight) > 0
    val = SPLIT["val"][3]
    for tag, actor in (("base", None), ("residual", trainer.actor)):
        _, report = episode(world, base, actor, val, tag, frames, SEED + 100, False)
        reports.append(report)
    summary = dict(
        epochs_base=epoch,
        base_sha256=digest,
        frozen=True,
        steps=30,
        cfg=2.0,
        actor_params=sum(p.numel() for p in trainer.actor.parameters()),
        replay_size=len(trainer.buffer),
        critic_updates=len(trainer.log),
        actor_updates=sum("actor_loss" in entry for entry in trainer.log),
        episodes=reports,
        history=trainer.log,
        elapsed=time.monotonic() - tic,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    (RL / "summary.json").write_text(json.dumps(summary, indent=2))
    print("posttraining complete", summary["actor_params"], summary["elapsed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=18)
    main(parser.parse_args().frames)
