"""Independent predictors with matched hidden widths on the same first-stage estimate."""

import numpy as np
import torch
from segment import TIMES
from torch import nn
from torch.nn import functional as F

VARIANTS = {
    "motion": ("motion",),
    "conv": ("motion", "conv"),
    "point": ("motion", "point"),
    "temporal": ("motion", "summary"),
    "joint": ("motion", "summary", "conv"),
    "no_forecast": ("motion", "summary", "conv"),
}
EVENTS = ("start", "stop", "slow", "turn")
DIMENSIONS = {"motion": 40, "conv": 1536, "point": 512, "summary": 512}
HORIZON = np.arange(1, 51) / 10
KNOTS = [0.0, 0.4, 0.8, 1.25, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]


def projection(src, dst):
    eye = np.eye(len(src))
    return np.stack([np.interp(dst, src, col) for col in eye], axis=-1).astype("float32")


def uniform(plan):
    matrix = plan.new_tensor(projection(TIMES, HORIZON))
    return matrix @ plan


def targets(truth):
    trace = uniform(truth)
    velocity = torch.linalg.vector_norm(trace[..., 3:5], dim=-1)
    v0 = truth[:, 0, 3]
    return torch.stack(
        [
            (v0 < 1) & (velocity[:, -1] > 3),
            (v0 > 2) & (velocity[:, -1] < 1),
            (v0 - velocity[:, -1] > 2),
            (trace[:, -1, 11].abs() > 0.15),
        ],
        -1,
    ).float()


def descriptors(motion, grid, point, summary):
    # Same time window, two visual orientations. Yaw is odd under horizontal reflection.
    mirror = motion * motion.new_tensor([1, 1, -1, 1])
    g = grid.float().unflatten(-2, (4, 8))
    global_pool = g.mean((-3, -2))
    horizontal = (g[:, :, :, :4] - g[:, :, :, 4:]).mean((-3, -2))
    vertical = (g[:, :, :2] - g[:, :, 2:]).mean((-3, -2))
    return {
        "motion": torch.stack([motion, mirror], 1).flatten(2),
        "conv": torch.cat([global_pool, horizontal, vertical], -1),
        "point": point,
        "summary": summary,
    }


class Future(nn.Module):
    """Shared visual projection across reflected views. Keep initial pose and speed fixed."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.branches = VARIANTS[variant]
        self.enc = nn.ModuleDict()
        for key in self.branches:
            size = DIMENSIONS[key]
            self.register_buffer("mu_" + key, torch.zeros(size))
            self.register_buffer("sd_" + key, torch.ones(size))
            self.enc[key] = nn.Sequential(nn.Dropout(0.15), nn.Linear(size, 96), nn.LayerNorm(96), nn.SiLU())
        self.fuse = nn.Sequential(
            nn.Linear(96 * len(self.branches), 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.15)
        )
        self.change = nn.Linear(128, 2 * (len(KNOTS) - 1))
        self.events = nn.Linear(128, len(EVENTS))
        self.forecast = nn.Linear(128, 512)
        self.register_buffer("future_std", torch.ones(512))
        self.register_buffer("interp", torch.from_numpy(projection(KNOTS, TIMES)[:, 1:]))
        self.register_buffer("time", torch.tensor(TIMES, dtype=torch.float32))
        self.register_buffer("sample", torch.from_numpy(projection(TIMES, HORIZON)))
        self.register_buffer("prior", torch.zeros(len(EVENTS)))
        nn.init.normal_(self.change.weight, std=0.004)
        nn.init.zeros_(self.change.bias)
        nn.init.zeros_(self.forecast.bias)
        nn.init.zeros_(self.forecast.weight)

    @torch.no_grad()
    def setup(self, data, ids):
        for key in self.branches:
            x = data[key][ids]
            getattr(self, "mu_" + key).copy_(x.mean((0, 1)))
            getattr(self, "sd_" + key).copy_(x.std((0, 1)).clamp_min(0.0005))
        self.future_std.copy_(data["summary"][ids].std((0, 1)).clamp_min(0.001))
        self.prior.copy_(data["events"][ids].mean(0))
        self.events.bias.copy_(torch.logit(self.prior.clamp(0.005, 0.995)))

    def encode(self, data, hidden=None):
        reps = []
        for key in self.branches:
            x = ((data[key] - getattr(self, "mu_" + key)) / getattr(self, "sd_" + key)).clamp(-5, 5)
            h = self.enc[key](x)
            if hidden == key or (hidden == "visual" and key != "motion"):
                h = torch.zeros_like(h)
            reps.append(h)
        return self.fuse(torch.cat(reps, -1))

    def curve(self, base, h):
        # Longitudinal correction even in the two views, heading correction odd.
        raw = self.change(h).unflatten(-1, (2, len(KNOTS) - 1))
        dv = (raw[:, 0, 0] + raw[:, 1, 0]) * 0.5
        da = (raw[:, 0, 1] - raw[:, 1, 1]) * 0.5
        dv = (4 * torch.tanh(dv / 4)) @ self.interp.T
        da = (5 * torch.tanh(da / 5)) @ self.interp.T
        t = self.time
        s = base[:, :, 3:5].norm(dim=-1)
        speed = (s + dv * (1.6 * t).clamp_max(6.0)).clamp(0, 55)
        angle = base[:, :, 11] + da * (0.10 * t).clamp_max(0.65)
        vx, vy = speed * angle.cos(), speed * angle.sin()
        v = torch.stack([vx, vy], -1)
        dx = (v[:, 1:] + v[:, :-1]) * 0.5 * torch.diff(t)[None, :, None]
        pos = F.pad(dx.cumsum(1), (0, 0, 1, 0))
        return pos, v, angle

    def forward(self, data, hidden=None):
        h = self.encode(data, hidden)
        pos, v, angle = self.curve(data["plan"], h)
        return {
            "xy": pos,
            "vel": v,
            "angle": angle,
            "logits": self.events(h).mean(1),
            "delta": self.forecast(h),
            "representation": h,
        }

    def decode(self, data, hidden=None):
        out = self(data, hidden)
        plan = data["plan"].clone()
        xy, vel, angle = out["xy"], out["vel"], out["angle"]
        dt = torch.diff(self.time)
        plan[:, 1:, :2] = xy[:, 1:]
        plan[:, 1:, 3:5] = vel[:, 1:]
        plan[:, 1:, 6:8] = torch.diff(vel, dim=1) / dt[None, :, None]
        plan[:, 1:, 11] = angle[:, 1:]
        plan[:, 1:, 14] = torch.diff(angle, dim=1) / dt
        return {
            "plan": plan,
            "action": data["action"],
            "prob": out["logits"].sigmoid(),
            "delta": out["delta"] * self.future_std,
            "repr": out["representation"],
        }


def loss(net, out, data):
    # Only labels are allowed to use the future. Predict 1 s changes in frozen visual features.
    pred = torch.cat([out["xy"], out["vel"], out["angle"][..., None]], -1)
    diff = net.sample @ (pred - data["truth"][:, :, [0, 1, 3, 4, 11]])
    distance = (diff[:, :, :2].square().sum(-1) + 0.04).sqrt().mean()
    velocity = F.smooth_l1_loss(diff[:, :, 2:4], torch.zeros_like(diff[:, :, 2:4]), beta=0.4)
    heading = diff[:, :, 4].abs().mean()
    event = F.binary_cross_entropy_with_logits(out["logits"], data["events"])
    err = out["delta"] - data["future"] / net.future_std
    feature = (err.square().mean((1, 2)) * data["valid"]).mean()
    # Train the rest of the 10 s plan without giving distant points dominant weight.
    tail = pred[:, 24:] - data["truth"][:, 24:, [0, 1, 3, 4, 11]]
    far = (tail[:, :, :2].square().sum(-1) + 0.04).sqrt().mean() + tail[:, :, 2:4].abs().mean()
    weight = 0.0 if net.variant == "no_forecast" else 0.5
    return distance + 0.25 * velocity + 2.0 * heading + 1.4 * event + weight * feature + 0.025 * far
