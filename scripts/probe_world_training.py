import time

import torch
from comma_repro import REV, SHA, report
from comma_repro.world import build, importer, mask, scheduler


def main():
    torch.manual_seed(20261219)
    print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())
    pkg = importer()
    net = build(pkg)
    flow = scheduler(pkg)
    x = torch.randn(1, 15, 32, 16, 32, device="cuda")
    t = flow.sample_timestep((1, 15))
    pos = x.new_zeros(1, 15, 3)
    idx = torch.arange(15, device="cuda")[None]
    net.train()
    net.mask = mask(False)
    tick = time.monotonic()
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        out = net(x, t, pos, pos, torch.ones_like(idx), idx)
    print({k: (v.shape, v.dtype, v.float().abs().mean().item()) for k, v in out.items()})
    print("plan", out["plan"][0, :15])
    loss = out["sample"].float().square().mean() + torch.log1p(out["plan"].float().square()).mean()
    loss.backward()
    params = list(net.parameters())
    grads = [p.grad for p in params if p.grad is not None]
    norm = torch.stack(torch._foreach_norm(grads)).norm().item()
    print(
        "backward",
        norm,
        len(params),
        len(grads),
        "missing",
        [k for k, v in net.named_parameters() if v.grad is None][:10],
    )
    cfg = net.config
    report(
        "world-probe.json",
        dict(
            source=SHA,
            revision=REV,
            params=sum(p.numel() for p in params),
            parameter_tensors=len(params),
            connected=len(grads),
            grad_norm=norm,
            seconds=time.monotonic() - tick,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            dim=cfg.transformer.n_embd,
            heads=cfg.transformer.n_head,
            spatial=cfg.num_spatial_patches,
            frames=cfg.num_temporal_patches,
            blocks=len(net.blocks),
            plan_size=list(out["plan"].shape),
            flow_size=list(out["sample"].shape),
        ),
    )


if __name__ == "__main__":
    main()
