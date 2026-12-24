"""Small replay-buffer TD3 experiment over frozen driving observations."""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

from .model import output_head

DT = 0.2
NSTEP = 5
GAMMA = 0.99
TAU = 0.005


class ResidualActor(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.temporal = deepcopy(base.temporal).requires_grad_(True)
        self.command = nn.Linear(2, 512)
        self.correction = output_head(2)
        nn.init.zeros_(self.correction[-1].weight)

    def forward(self, state):
        f = state["features"].float()
        lag = state["lag"][:, None].expand(-1, f.size(1), -1)
        traffic = f.new_tensor([1.0, 0.0]).expand(len(f), 2)
        desire = f.new_zeros(len(f), f.size(1), 200)
        h = self.temporal(f, lag, traffic, desire)[:, -1]
        delta = self.correction(h + self.command(state["base"]))
        return (state["base"] + torch.tanh(delta)).clamp(-4, 4)


def critic():
    return nn.Sequential(
        nn.Linear(512 + 2 + 2 + 2 + 1 + 2, 256),
        nn.LayerNorm(256),
        nn.SiLU(),
        nn.Linear(256, 256),
        nn.SiLU(),
        nn.Linear(256, 1),
    )


def q_input(state, action):
    return torch.cat(
        [
            state["embedding"].float(),
            state["base"],
            state["previous"],
            state["achieved"],
            state["speed"] / 30,
            action,
        ],
        -1,
    )


def transitions(states, actions, rewards):
    """Only use transitions with a full five-step horizon. Truncation is not a terminal state."""
    return [
        (states[t], actions[t], sum(GAMMA**i * rewards[t + i] for i in range(NSTEP)), states[t + NSTEP])
        for t in range(len(states) - NSTEP)
        if all(v is not None for v in rewards[t : t + NSTEP])
    ]


def concat(rows):
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def smoothness(s, a):
    jerk = (a - s["previous"]) / DT
    kdot = (a[:, 0] / s["speed"][:, 0].clamp_min(1).square() - s["prev_curve"][:, 0]) / DT
    return (0.15 * jerk[:, 0].square() + 0.05 * jerk[:, 1].square() + 20 * kdot.square()).mean()


class TD3:
    def __init__(self, base, *, actor=None):
        self.actor = (ResidualActor(base) if actor is None else actor).cuda()
        self.critics = nn.ModuleList([critic(), critic()]).cuda()
        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.critic_targets = deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-5)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=2e-4)
        self.buffer = []
        self.log = []

    def update(self):
        indices = torch.randint(len(self.buffer), (8,)).tolist()
        rows = [self.buffer[i] for i in indices]
        s, a, returns, s2 = zip(*rows)
        state = concat(s)
        next_state = concat(s2)
        x = q_input(state, torch.cat(a))
        with torch.no_grad():
            noise = (torch.randn_like(state["base"]) * 0.1).clamp(-0.25, 0.25)
            cmd = (self.actor_target(next_state) + noise).clamp(-4, 4)
            q = torch.minimum(*[critic(q_input(next_state, cmd)) for critic in self.critic_targets])
            target = q.new_tensor(returns)[:, None] + GAMMA**NSTEP * q
        loss = sum(F.mse_loss(critic(x), target) for critic in self.critics)
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), 5, error_if_nonfinite=True)
        self.critic_opt.step()
        record = dict(critic_loss=loss.item())
        if len(self.log) % 2 == 1:
            self.critics.requires_grad_(False)
            self.actor_opt.zero_grad(set_to_none=True)
            cmd = self.actor(state)
            penalty = smoothness(state, cmd)
            objective = penalty - self.critics[0](q_input(state, cmd)).mean()
            objective.backward()
            norm = nn.utils.clip_grad_norm_(self.actor.parameters(), 1, error_if_nonfinite=True)
            self.actor_opt.step()
            self.critics.requires_grad_(True)
            with torch.no_grad():
                for old, new in [(self.actor_target, self.actor), (self.critic_targets, self.critics)]:
                    for t, p in zip(old.parameters(), new.parameters(), strict=True):
                        t.lerp_(p, TAU)
            record.update(actor_loss=objective.item(), penalty=penalty.item(), actor_norm=norm.item())
        self.log.append(record)
