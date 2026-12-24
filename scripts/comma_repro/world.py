"""Use the verified artifact's actual WorldModel.forward and rectified-flow scheduler."""

import io
from collections import Counter

import torch
from torch.package import PackageImporter

from . import PACKAGE, SHA, digest


def importer():
    if digest(PACKAGE) != SHA:
        raise ValueError("Unrecognized world model package")
    return PackageImporter(str(PACKAGE))


def build(imports, checkpoint=None):
    net = imports.load_pickle("model", "model.pkl")
    cfg = net.config
    # No inference KV cache. Use the original attention code with an explicit SDPA mask.
    cfg.transformer.attention_impl = "SDPA"
    for block in net.blocks:
        block.attn.config.attention_impl = "SDPA"
    assert len(net.blocks) == 56 and cfg.num_spatial_patches == 128 and cfg.num_temporal_patches == 15
    if checkpoint is None:
        state = torch.load(
            io.BytesIO(imports.load_binary("assets", "state_dict.pt")),
            map_location="cuda",
            weights_only=False,
        )
        counts = Counter(type(w).__name__ for w in state.values())
        print("weights", counts, "config", cfg.transformer)
        for key in list(state):
            w = state[key]
            if type(w).__name__ in ("Float8Tensor", "NVFP4Tensor"):
                v = w.dequantize()
                assert type(v) is torch.Tensor and v.shape == w.shape
                state[key] = v.float()
            elif w.is_floating_point():
                state[key] = w.float()
        assert counts["Float8Tensor"] == counts["NVFP4Tensor"] == 112
    else:
        data = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
        assert data["source"] == SHA
        state = data["model"]
    net.load_state_dict(state, strict=True, assign=True)
    net.cuda().float().requires_grad_(True)
    net.mask = None
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )

    for i, block in enumerate(net.blocks):
        net.blocks[i] = checkpoint_wrapper(block, preserve_rng_state=False)
    print("params", sum(p.numel() for p in net.parameters()), "dtype", next(net.parameters()).dtype)
    return net


def mask(causal):
    f = torch.arange(15, device="cuda").repeat_interleave(128)
    return (f[:, None] >= f[None, :]) if causal else torch.ones(1920, 1920, dtype=torch.bool, device="cuda")


def scheduler(imports):
    mod = imports.import_module("torchtitan.experiments.worldmodel.schedulers")
    return mod.RFScheduler(steps=30).cuda()
