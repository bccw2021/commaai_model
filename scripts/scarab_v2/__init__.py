"""Native PyTorch streaming replica. Inference requires only PyTorch and safetensors."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from . import graph

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "checkpoints/scarab-v2/Scarab-V2.safetensors"


class ScarabV2(nn.Module):
    """State is explicit. Use a fresh inputs() dictionary at each segment boundary."""

    forward = graph.forward

    def __init__(self, weights=DEFAULT_WEIGHTS):
        super().__init__()
        with safe_open(str(weights), framework="pt", device="cpu") as f:
            self.spec = json.loads(f.metadata()["spec"])
            if hashlib.sha256(Path(graph.__file__).read_bytes()).hexdigest() != self.spec["graph_sha256"]:
                raise ValueError("Scarab-V2 graph and weights differ. Run scripts/build_scarab_v2.py.")
            self.slices = {k: slice(*v) for k, v in self.spec["slices"].items()}
            params = set(self.spec["parameters"])
            for key in f.keys():
                value = f.get_tensor(key)
                parent = self
                *parts, leaf = key.split(".")
                for part in parts:
                    if not hasattr(parent, part):
                        parent.add_module(part, nn.Module())
                    parent = getattr(parent, part)
                if key in params:
                    parent.register_parameter(leaf, nn.Parameter(value))
                else:
                    parent.register_buffer(leaf, value)

    def inputs(self):
        """Zero state with the same control inputs as scripts/drive.py."""
        device = self.vision._mean.device
        inputs = {
            k: torch.zeros(shape, dtype=getattr(torch, dtype), device=device)
            for k, (dtype, shape) in self.spec["inputs"].items()
        }
        inputs["traffic_convention"][0, 0] = 1
        inputs["action_t"][:] = torch.tensor([[0.3, 0.5]], device=device)
        return inputs

    @staticmethod
    def advance(inputs, outputs, *, detach=True):
        for k in ("state_img_q", "state_feat_q", "state_desire_q"):
            value = outputs["next_" + k]
            inputs[k] = value.detach() if detach else value

    def plan(self, raw):
        """Return the plan means, excluding their log standard deviations."""
        return raw[:, self.slices["plan"]][:, :495].reshape(-1, 33, 15)
