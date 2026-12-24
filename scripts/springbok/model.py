"""Springbok-style full-size research policy, initialized locally without pretrained weights."""

import timm
import torch
from torch import nn
from torch.nn import functional as F

HISTORY = 10
DIM = 512
GRID = (4, 8)
TOKENS = 32


def pair_frames(frames):
    """[B,T+1,2,6,H,W] -> [B,T,24,H,W], camera-major, then previous/current."""
    return torch.cat((frames[:, :-1], frames[:, 1:]), dim=3).flatten(2, 3)


def rgb_target(current):
    """Current packed YUV420 -> both RGB views [-1,1] at half the source resolution."""
    y = (current[:, :, :4].float().mean(2) - 16) * 1.164383
    u, v = current[:, :, 4:].float().unbind(2)
    u, v = u - 128, v - 128
    rgb = torch.stack((y + 1.596027 * v, y - 0.391762 * u - 0.812968 * v, y + 2.017232 * u), 2)
    return rgb.flatten(1, 2).clamp(0, 255) / 127.5 - 1


def rgb_to_pack(images):
    """Map decoded half-resolution dual RGB [-1,1] to packed YUV for simulated frames."""
    if images.ndim != 4 or images.shape[1:] != (6, 128, 256):
        raise ValueError(f"Expected paired RGB in NCHW layout, got {images.shape}")
    r, g, b = ((images.float() + 1) * 127.5).reshape(-1, 2, 3, 128, 256).unbind(2)
    y = 16 + 0.257 * r + 0.504 * g + 0.098 * b
    u = 128 - 0.148 * r - 0.291 * g + 0.439 * b
    v = 128 + 0.439 * r - 0.368 * g - 0.071 * b
    return torch.stack((y, y, y, y, u, v), 2).round().clamp(0, 255).byte()


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model(
            "convnext_xlarge",
            pretrained=False,
            in_chans=24,
            num_classes=0,
            global_pool="",
            drop_path_rate=0.0,
        )
        self.project = nn.Linear(2048, DIM)

    def forward(self, x):
        b, t = x.shape[:2]
        img = x.flatten(0, 1).to(dtype=self.project.weight.dtype, memory_format=torch.channels_last)
        f = self.encoder((img - 127.5) / 63.75)
        assert f.shape[1:] == (2048, 4, 8)
        return self.project(f.permute(0, 2, 3, 1).reshape(b, t, TOKENS, 2048))


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(DIM),
            nn.Linear(DIM, 1024, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(1024, DIM, bias=False),
        )

    def forward(self, x):
        return x + self.net(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.qnorm = nn.LayerNorm(64)
        self.knorm = nn.LayerNorm(64)
        self.proj = nn.Linear(DIM, DIM)
        self.mlp = Residual()

    def forward(self, x, mask):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, 8, 64).permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(self.qnorm(q), self.knorm(k), v, attn_mask=mask)
        return self.mlp(x + self.proj(z.transpose(1, 2).reshape(b, n, d)))


def condition(n):
    return nn.Sequential(nn.Linear(n, DIM), nn.SiLU(), nn.Linear(DIM, DIM, bias=False))


def output_head(n):
    head = nn.Sequential(Residual(), nn.LayerNorm(DIM), nn.Linear(DIM, n))
    nn.init.normal_(head[-1].weight, std=0.001)
    nn.init.zeros_(head[-1].bias)
    return head


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.Sequential(Residual(), Residual())
        self.spatial = nn.Parameter(torch.randn(1, 1, TOKENS, DIM) * 0.02)
        self.time = nn.Parameter(torch.randn(1, HISTORY, 1, DIM) * 0.02)
        self.desire = condition(25 * 8)
        self.traffic = condition(2)
        self.lag = condition(2)
        self.blocks = nn.ModuleList(Block() for _ in range(4))
        # All tokens of one frame see each other and all past frames. No future tokens.
        times = torch.arange(HISTORY).repeat_interleave(TOKENS)
        self.register_buffer("mask", times[:, None] >= times[None, :], persistent=False)
        self.norm = nn.LayerNorm(DIM)

    def forward(self, features, action_t, traffic, desire):
        b, t, s, d = features.shape
        assert t <= HISTORY and s == TOKENS
        c = self.desire(desire) + self.lag(action_t) + self.traffic(traffic[:, None])
        x = self.adapter(features) + self.time[:, :t] + self.spatial + c[:, :, None]
        x = x.flatten(1, 2)
        for block in self.blocks:
            x = block(x, self.mask[: t * s, : t * s])
        return self.norm(x.reshape(b, t, s, d).mean(2))


class Unvision(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for src, dst in [(512, 384), (384, 256), (256, 128), (128, 64), (64, 6)]:
            layers.extend([nn.Conv2d(src, 4 * dst, 1), nn.PixelShuffle(2)])
            if dst != 6:
                layers.extend(
                    [nn.GroupNorm(16, dst), nn.GELU(), nn.Conv2d(dst, dst, 3, padding=1), nn.GELU()]
                )
        layers[5:5] = [nn.Conv2d(384, 384, 3, padding=1), nn.GELU()]
        self.network = nn.Sequential(*layers, nn.Tanh())

    def forward(self, x):
        return self.network(x.transpose(1, 2).reshape(-1, DIM, *GRID))


class Springbok(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = Vision()
        self.temporal = Temporal()
        self.plan_head = output_head(990)
        self.action_head = output_head(4)
        self.point = nn.Sequential(Residual(), Residual())
        self.pose_head = output_head(18)
        self.geometry = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 2 * 396))
        self.lead_head = output_head(144)
        self.lead_prob = output_head(3)
        self.lane_prob = output_head(8)
        self.unvision = Unvision()
        self.register_buffer("center", torch.zeros(33, 15))
        self.register_buffer("scale", torch.ones(33, 15))
        self.register_buffer("point_scale", torch.tensor([15, 1, 1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05]))

    def conditions(self, f, action_t=None, traffic=None, desire=None):
        b, t = f.shape[:2]
        if action_t is None:
            action_t = self.center.new_tensor([0.3, 0.5]).expand(b, t, 2)
        if traffic is None:
            traffic = self.center.new_tensor([1.0, 0.0]).expand(b, 2)
        if desire is None:
            desire = self.center.new_zeros(b, t, 200)
        return action_t, traffic, desire

    def policy(self, f, action_t=None, traffic=None, desire=None):
        z = self.temporal(f, *self.conditions(f, action_t, traffic, desire))
        mu, logb = self.plan_head(z).float().chunk(2, -1)
        act, act_logb = self.action_head(z).float().chunk(2, -1)
        return dict(
            plan=mu.unflatten(-1, (33, 15)) * self.scale + self.center,
            plan_logb=logb.unflatten(-1, (33, 15)).clamp(-5, 4) + self.scale.log(),
            action=act,
            action_logb=act_logb.clamp(-5, 4),
            embedding=z,
        )

    def forward(self, x, action_t=None, traffic=None, desire=None, reconstruct=False):
        f = self.vision(x)
        out = self.policy(f, action_t, traffic, desire)
        point = self.point(f.mean(2))
        p, b = self.pose_head(point).float().chunk(2, -1)
        out.update(
            geometry=self.geometry(point).float(),
            lane_prob=self.lane_prob(point).float(),
            lead=self.lead_head(out["embedding"]).float(),
            lead_prob=self.lead_prob(out["embedding"]).float(),
        )
        out.update(point=p * self.point_scale, point_logb=b.clamp(-5, 4) + self.point_scale.log())
        if reconstruct:
            out["rgb"] = self.unvision(f[:, -1]).float()
        return out


def count(net):
    return {k: sum(p.numel() for p in m.parameters()) for k, m in net.named_children()}
