"""Targets and losses. Unknown weighting/clipping choices are local to this experiment."""

import torch
from torch.nn import functional as F

from .model import rgb_target


def action_target(plan, lag, times):
    """Model card's deterministic lateral and longitudinal acceleration targets."""
    i = torch.searchsorted(times, lag.contiguous()).clamp(1, len(times) - 1)
    alpha = (lag - times[i - 1]) / (times[i] - times[i - 1])
    pairs = plan[..., [11, 3]]

    def gather(idx):
        return pairs.gather(-2, idx.unsqueeze(-2)).squeeze(-2)

    delta = torch.lerp(gather(i - 1), gather(i), alpha) - pairs[..., 0, :]
    a = 2 * delta / lag - plan[..., 0, [14, 6]]
    return torch.stack([plan[..., 0, 3] * a[..., 0], a[..., 1]], -1)


def laplace(y, mu, logb):
    return ((y - mu).abs() * torch.exp(-logb)).clamp_max(100) + logb


def weak_loss(out, w):
    # Supervise the means and soft existence probabilities only using the local small model.
    lines = w["lane_lines"][..., :264].unflatten(-1, (4, 66))
    e = w["road_edges"][..., :132]
    prob = w["lane_lines_prob"].sigmoid()
    p = out["lane_prob"]
    lane_weights = prob[..., 1::2].unsqueeze(-1)
    geo = torch.cat([lines.flatten(-2), e], -1)
    scale = geo.new_tensor([5.0, 1.0] * 132 + [10.0, 1.0] * 66)
    mu, b = out["geometry"].chunk(2, -1)
    losses = laplace(geo / scale, mu, b.clamp(-4, 4))
    lane = (losses[..., :264].unflatten(-1, (4, 66)) * lane_weights).mean() + losses[..., 264:].mean()
    lp = w["lead_prob"].sigmoid()
    y = w["lead"][..., :72].unflatten(-1, (3, 6, 4))
    mu, b = out["lead"].unflatten(-1, (2, 3, 6, 4)).unbind(-4)
    lead = (
        laplace(y / y.new_tensor([80.0, 3.0, 20.0, 2.0]), mu, b.clamp(-4, 4)) * lp[..., None, None]
    ).mean()
    return (
        lane
        + lead
        + F.binary_cross_entropy_with_logits(p, prob)
        + F.binary_cross_entropy_with_logits(out["lead_prob"], lp)
    )


def loss(out, frames, plan, calib, lag, weak, times):
    act = action_target(plan, lag, times)
    target = torch.cat([plan[..., 0, 3:6], plan[..., 0, 12:15], calib], -1)
    plan_nll = laplace(plan, out["plan"], out["plan_logb"])
    losses = dict(
        plan=plan_nll.mean(),
        xy=plan_nll[..., :2].mean(),
        action=laplace(act, out["action"], out["action_logb"]).mean(),
        point=laplace(target, out["point"], out["point_logb"]).mean(),
        mse=F.mse_loss(out["rgb"], rgb_target(frames[:, -1])),
        weak=weak_loss(out, weak),
    )
    total = (
        losses["plan"]
        + 0.5 * losses["xy"]
        + 0.25 * losses["action"]
        + 0.1 * losses["point"]
        + 0.08 * losses["weak"]
        + 25 * losses["mse"]
    )
    return total, losses
