"""Verify an independent FP32 checkpoint reload, then use the package quantizer for rollout."""

import gc
from collections import Counter

import torch
from comma_repro import CKPT, SHA, digest, report, save
from comma_repro.world import build, importer, mask, scheduler
from train_world4b import SPLIT, forward, noisy, validate, window


@torch.no_grad()
def check(pkg, src, stats):
    model = build(pkg, src).eval()
    sched = scheduler(pkg)
    scores = validate(model, sched)
    delta = max(abs(v - stats["scores"]["block_causal"][k]) for k, v in scores.items())
    assert delta < 1e-4, (scores, delta)
    torch.manual_seed(343)
    args = noisy(model, sched, window(SPLIT["val"][0], 60, 12), True, True)[0]
    model.mask = mask(True)
    a, _ = forward(model, args)
    args[0][:, -1].neg_()
    b, _ = forward(model, args)
    past = (a[:, :14] - b[:, :14]).abs().max().item()
    present = (a[:, 14] - b[:, 14]).abs().max().item()
    assert past == 0 and present > 0
    return dict(scores=scores, max_reload_delta=delta, history_delta=past, current_delta=present)


def main():
    src = CKPT / "world4b.pt"
    pkg = importer()
    state = torch.load(src, weights_only=True, map_location="cpu", mmap=True)
    assert state["source"] == SHA and state["stats"]["history"] == ["bidirectional", "block_causal"]
    summary = check(pkg, src, state["stats"])
    print("reload", summary)
    gc.collect()
    torch.cuda.empty_cache()
    # Fresh inference subclass keeps FLEX, its cache layout and its original packed CFG implementation.
    model = pkg.load_pickle("model", "model.pkl")
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.requires_grad_(False).eval().to(device="cuda", dtype=torch.bfloat16)
    print("quantizing")
    model.quantize_for_inference("fp8_nvfp4")
    model.cpu()
    counts = Counter(type(t).__name__ for t in model.parameters())
    print(counts)
    assert counts["NVFP4Tensor"] == counts["Float8Tensor"] == 112
    save("world4b-quantized.pt", model.state_dict())
    summary.update(
        quantization=counts,
        source=SHA,
        trained_sha=digest(src),
        quantized_sha=digest(CKPT / "world4b-quantized.pt"),
    )
    report("world-export.json", summary)
    print("exported", summary)


if __name__ == "__main__":
    main()
