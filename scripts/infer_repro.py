"""Reload trained policies and run one offline 4B step from the saved evaluation scene."""

import json

import numpy as np
import torch
from cache_scarab_v2 import CACHE
from comma_repro import CKPT, IMAGES, OUT, SPLIT, digest, report
from posttrain_springbok import START
from rollout_repro import RL, ContinuedWorld, N
from scarab_v2 import ScarabV2
from springbok import CKPT as LARGE
from springbok.model import HISTORY, pair_frames
from springbok.td3 import ResidualActor
from train_springbok import restore


def load_springbok():
    path = LARGE / "best.pt"
    state = torch.load(CKPT / "springbok-td3.pt", map_location="cpu", weights_only=True, mmap=True)
    if digest(path) != state["base"]:
        raise ValueError("Wrong Springbok base checkpoint")
    model, _ = restore(path)
    actor = ResidualActor(model).cuda()
    actor.load_state_dict(state["actor"])
    return model.eval(), actor.eval()


def load_scarab(name="Scarab-trained"):
    path = CKPT / (name + ".safetensors")
    if digest(path) != json.loads((OUT / "evaluation.json").read_text())["sha256"][name]:
        raise ValueError("Unexpected model digest")
    return ScarabV2(path).cuda().eval()


@torch.no_grad()
def main():
    net = load_scarab()
    model, actor = load_springbok()
    wm = ContinuedWorld()
    saved = json.loads((RL / "scarab-final.json").read_text())
    name = saved["segment"]
    assert name in SPLIT["val"]
    frames = torch.from_numpy(np.load(CACHE / f"{name}.npy", mmap_mode="c")[: 4 * START + 1]).cuda()
    x = net.inputs()
    for img in frames:
        x["new_img"] = img
        out = net(**x)
        net.advance(x, out)
    raw = out["outputs"]
    current = net.plan(raw).cpu().numpy()[0]
    with np.load(OUT / "evaluation.npz") as test:
        ix = SPLIT["val"].index(name) * len(test["ids"]) + list(test["ids"]).index(4 * START)
        np.testing.assert_array_equal(current, test["final_fp16_plan"][ix])
        np.testing.assert_array_equal(raw[0, 2062:2064].cpu().numpy(), test["final_fp16_action"][ix])
    images = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")[: START + N + 6]).cuda()
    f = model.vision(pair_frames(images[None, START - HISTORY : START + 1]))
    lag = x["action_t"]
    base = model.policy(f, lag[:, None].expand(1, HISTORY, 2))["action"][:, -1]
    action = actor(dict(features=f, lag=lag, base=base))[0].cpu().numpy()
    teacher = json.loads((RL / "springbok-rl.json").read_text())
    np.testing.assert_allclose(action, teacher["steps"][0]["action"], atol=1e-5)
    torch.manual_seed(saved["seed"])
    wm.reset(images, N)
    transition = saved["steps"][0]
    a = np.asarray(transition["achieved"], np.float32)
    speed = transition["speed"] - float(a[1]) * 0.2
    _, rgb, plan = wm.step(speed, a)
    expected = np.load(RL / "scarab-final.npz")
    pixels = ((rgb[0] + 1) * 127.5).byte().cpu().numpy()
    delta = np.abs(pixels.astype(float) - expected["generated"][0])
    diff = float(np.abs(plan - expected["plans"][0]).max())
    assert delta.mean() < 1.0 and diff < 0.1
    result = dict(
        segment=name,
        frame=4 * START,
        scarab_fp16_action=raw[0, 2062:2064].tolist(),
        springbok_td3_action=action.tolist(),
        world_pixel_mae=float(delta.mean()),
        world_plan_max_abs=diff,
    )
    report("inference.json", result)
    print(result)


if __name__ == "__main__":
    main()
