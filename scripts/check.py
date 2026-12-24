import ctypes
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from segment import ROOT, Segment
from torch import nn

torch.manual_seed(42)
torch.set_num_threads(4)
assert torch.cuda.is_available()
device = torch.cuda.get_device_name()
print(device, torch.__version__, torch.cuda.get_device_capability(), flush=True)
s = Segment()
frames = np.stack([s.rgb_pair(pair) for i, pair in s.frames(8)])
x = torch.from_numpy(frames).cuda().float().permute(0, 3, 1, 2) / 127.5 - 1
targets = torch.tensor(
    np.stack([s.reference(i)[8, :2] for i in range(8)]), device="cuda", dtype=torch.float32
)
net = nn.Sequential(
    nn.Conv2d(6, 32, 5, 4), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 2)
).cuda()
opt = torch.optim.AdamW(net.parameters(), lr=0.01)
losses = []
for _ in range(10):
    opt.zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = nn.functional.mse_loss(net(x), targets)
    loss.backward()
    opt.step()
    losses.append(loss.item())
assert np.isfinite(losses).all() and losses[-1] < losses[0]
print("AdamW smoke test", losses, flush=True)
info = dict(
    gpu=device,
    capability=torch.cuda.get_device_capability(),
    platform=platform.machine(),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    cudnn=torch.backends.cudnn.version(),
    ort=ort.__version__,
    smoke_mse=losses,
)
so = ort.SessionOptions()
so.intra_op_num_threads = 4
so.log_severity_level = 3
so.enable_profiling = True
so.profile_file_prefix = str(ROOT / "evidence/ort")
m = ort.InferenceSession(
    str(ROOT / "models/driving_supercombo.onnx"),
    sess_options=so,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
print(m.get_providers(), flush=True)
inputs = {i.name: np.zeros(i.shape, np.uint8 if "uint8" in i.type else np.float32) for i in m.get_inputs()}
inputs["action_t"][:] = 0.3
print([o.shape for o in m.run(None, inputs)], flush=True)
info["ort_providers"] = m.get_providers()
profile = Path(m.end_profiling())
counts = Counter(
    e["args"]["provider"] for e in json.loads(profile.read_text()) if "provider" in e.get("args", {})
)
info["ort_node_counts"] = dict(counts)
assert counts["CUDAExecutionProvider"] > 0
print("profiled nodes", counts)
lib = ROOT / ".venv/lib/python3.12/site-packages/nvidia/cusparselt/lib/libcusparseLt.so.0"
handle = ctypes.CDLL(str(lib))
info["cusparseLt_loaded"] = bool(handle)

with torch.inference_mode():
    z = x
    for stage in ["encoder", "decoder"]:
        mod = torch.export.load(ROOT / f"models/{stage}.pt2").module().to("cuda", torch.bfloat16)
        z = mod(z.bfloat16())
        print(stage, z.shape, z.dtype, z.float().mean().item(), flush=True)
        assert torch.isfinite(z).all()
        info[stage] = list(z.shape)
(ROOT / "evidence/environment.json").write_text(json.dumps(info, indent=2))
