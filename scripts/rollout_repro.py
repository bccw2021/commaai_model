"""Post-train both policies in the continued 4B world, then distill on training rollouts."""

import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from comma_repro import CKPT, IMAGES, OUT, ROOT, SEED, SHA, SPLIT, digest, report, save
from comma_repro.student import OnPolicy, restore_student
from comma_repro.world import importer
from posttrain_springbok import START, World, episode
from springbok import CKPT as LARGE
from springbok.model import pair_frames, rgb_to_pack
from springbok.td3 import TD3
from train_scarab_stages import actor_state
from train_springbok import restore

RL = OUT / "sim"
RL.mkdir(exist_ok=True)
N = 18


class ContinuedWorld(World):
    def __init__(self):
        pkg = importer()
        self.meta = pkg.load_pickle("meta", "meta.pkl")["model_io"]
        self.model = pkg.load_pickle("model", "model.pkl")
        self.dtype = self.meta["in_dtype"]["latents"]
        self.frames = self.meta["in_shape"]["latents"][1]
        self.history = self.frames - 6
        path = CKPT / "world4b-quantized.pt"
        verified = json.loads((OUT / "world-export.json").read_text())
        if verified["source"] != SHA or digest(path) != verified["quantized_sha"]:
            raise ValueError("Quantized checkpoint changed since export")
        # Locally produced torchao tensor subclasses cannot use the plain weights-only reader.
        state = torch.load(path, map_location="cuda:0", weights_only=False)
        self.model.load_state_dict(state, strict=True, assign=True)
        del state
        self.model.eval()
        self.model.compile_for_inference()
        self.enc, self.dec = [
            torch.export.load(ROOT / f"models/{key}.pt2").module().to("cuda", torch.bfloat16)
            for key in ("encoder", "decoder")
        ]
        self.sha = verified["quantized_sha"]


def rollout(world, net, actor, name, tag, seed, explore):
    return episode(world, net, actor, name, tag, N, seed, explore, destination=RL)


def learn(world, base, trainer, tag, summary):
    versions = [p._version for p in base.parameters()]
    for i, ix in enumerate([0, 5]):
        name = SPLIT["train"][ix]
        samples, row = rollout(world, base, trainer.actor, name, f"{tag}-train-{i}", SEED + i, True)
        trainer.buffer.extend(samples)
        summary["train"].append(row)
        for _ in range(12):
            trainer.update()
        print(tag, "TD3", trainer.log[-1])
        report("rollouts-progress.json", summary)
    assert versions == [p._version for p in base.parameters()]
    branch = dict(
        actor_params=sum(p.numel() for p in trainer.actor.parameters()),
        replay=len(trainer.buffer),
        critic_updates=len(trainer.log),
        actor_updates=sum("actor_loss" in r for r in trainer.log),
        history=trainer.log,
    )
    summary[tag] = branch
    save(
        f"{tag}-td3.pt",
        dict(
            actor=trainer.actor.state_dict(),
            critics=trainer.critics.state_dict(),
            target_actor=trainer.actor_target.state_dict(),
            target_critics=trainer.critic_targets.state_dict(),
            actor_optimizer=trainer.actor_opt.state_dict(),
            critic_optimizer=trainer.critic_opt.state_dict(),
            log=branch,
            source=world.sha,
            base=summary["base"][tag],
        ),
    )
    trainer.actor.eval()
    trainer.actor.load_state_dict(
        torch.load(CKPT / f"{tag}-td3.pt", weights_only=True, map_location="cpu")["actor"]
    )
    assert all(np.isfinite(list(row.values())).all() for row in trainer.log)
    return trainer.actor


@torch.no_grad()
def cached_windows(large, teacher, small, train):
    f, commands, actions = [], [], []
    for entry in train:
        assert entry["segment"] in SPLIT["train"] and entry["explore"]
        raw = torch.from_numpy(np.load(RL / (entry["tag"] + ".npz"))["generated"]).cuda()
        assert raw.shape == (N, 6, 128, 256)
        generated = rgb_to_pack(raw.float() / 127.5 - 1.0)
        imgs = np.load(IMAGES / (entry["segment"] + ".npy"), mmap_mode="c")
        prefix = torch.from_numpy(imgs[START - 9 : START + 1]).cuda()
        frames = torch.cat((prefix, generated))
        pairs = pair_frames(frames[None])
        idx = torch.arange(N, device="cuda")[:, None] + torch.arange(10, device="cuda")
        lag = torch.tensor(entry["lag"], device="cuda").expand(N, 2)
        large_f = large.vision(pairs)[0][idx]
        small_f = small.vision(pairs)[0][idx]
        policy = large.policy(large_f, lag[:, None].expand(-1, 10, -1))
        target = teacher(actor_state(large_f, policy["action"][:, -1], lag))
        base = small.policy(small_f, lag)["action"][:, 0]
        f.append(small_f)
        commands.append(torch.cat([lag, base], 1))
        actions.append(target)
    cmds = torch.cat(commands)
    return actor_state(torch.cat(f), cmds[:, 2:], cmds[:, :2]), torch.cat(actions)


def final_kd(large, teacher, small, student, summary):
    state, y = cached_windows(large, teacher, small, summary["train"])
    start = [p.detach().clone() for p in student.parameters()]
    opt = torch.optim.AdamW(student.parameters(), lr=1e-6, weight_decay=0.0)

    def measure():
        return F.mse_loss(student(state), y)

    result = dict(windows=len(y), initial_mse=measure().item(), steps=[])
    student.train()
    for i in range(24):
        ix = torch.randint(len(y), (8,), device="cuda")
        pred = student({k: v[ix] for k, v in state.items()})
        kd = F.mse_loss(pred, y[ix])
        delta = sum((v - ref).square().sum() for v, ref in zip(student.parameters(), start, strict=True))
        opt.zero_grad(set_to_none=True)
        (kd + delta).backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        result["steps"].append([kd.item(), delta.item()])
    result["final_mse"] = measure().item()
    print("final KD", result["windows"], result["initial_mse"], result["final_mse"])
    summary["final_kd"] = result
    save(
        "scarab-final.pt",
        dict(actor=student.state_dict(), kd=result, source=summary["world"], base=summary["base"]["scarab"]),
    )
    return student.eval()


def main():
    t = time.monotonic()
    torch.manual_seed(SEED)
    world = ContinuedWorld()
    print("loaded fine-tuned world", world.sha)
    large, _ = restore(LARGE / "best.pt")
    large.requires_grad_(False)
    small = restore_student("mid").requires_grad_(False)
    summary = dict(
        world=world.sha,
        train=[],
        val=[],
        base={"springbok": digest(LARGE / "best.pt"), "scarab": digest(CKPT / "scarab-mid.pt")},
    )
    assert summary["base"]["springbok"] == json.loads((OUT / "scarab-stages.json").read_text())["teacher_sha"]
    teacher = learn(world, large, TD3(large), "springbok", summary)
    student = learn(world, small, TD3(small, actor=OnPolicy(small)), "scarab", summary)
    val = SPLIT["val"][3]
    for tag, base, actor in [
        ("springbok-base", large, None),
        ("springbok-rl", large, teacher),
        ("scarab-mid", small, OnPolicy(small)),
        ("scarab-rl", small, student),
    ]:
        _, row = rollout(world, base, actor, val, tag, SEED + 100, False)
        summary["val"].append(row)
        report("rollouts-progress.json", summary)
    student = final_kd(large, teacher, small, student, summary)
    student.load_state_dict(
        torch.load(CKPT / "scarab-final.pt", map_location="cpu", weights_only=True)["actor"]
    )
    _, row = rollout(world, small, student, val, "scarab-final", SEED + 100, False)
    summary["val"].append(row)
    summary.update(seconds=time.monotonic() - t, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    report("rollouts.json", summary)
    print("all stages", [(r["tag"], r["mean_reward"]) for r in summary["val"]])


if __name__ == "__main__":
    main()
