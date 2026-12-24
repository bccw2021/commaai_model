"""Separate repeated quantization from actual learning using the same eight sampling windows."""

import json

import numpy as np
import torch
from bench_repro import benchmark
from comma_repro import CKPT, OUT, ROOT, SHA, digest, report
from comma_repro.world import build, importer


class RoundTrip:
    def __init__(self):
        pkg = importer()
        self.dtype = pkg.load_pickle("meta", "meta.pkl")["model_io"]["in_dtype"]["latents"]
        with torch.inference_mode(False), torch.no_grad():
            start = build(pkg)
            self.model = pkg.load_pickle("model", "model.pkl")
            self.model.load_state_dict(start.state_dict(), strict=True, assign=True)
            del start
            self.model.requires_grad_(False).eval().to(device="cuda", dtype=torch.bfloat16)
            self.model.quantize_for_inference("fp8_nvfp4")
            self.model.cpu()
            state = self.model.state_dict()
            # Match the CPU save / GPU reload path used in export_world4b.py.
            self.model = pkg.load_pickle("model", "model.pkl")
            self.model.load_state_dict(
                {k: v.to("cuda:0") for k, v in state.items()}, strict=True, assign=True
            )
            self.model.eval()
            self.model.compile_for_inference()
            self.dec = torch.export.load(ROOT / "models/decoder.pt2").module().to("cuda", torch.bfloat16)


def main():
    prior = json.loads((OUT / "bench.json").read_text())
    assert prior["original"]["source"] == SHA and prior["continued"]["source"] == digest(
        CKPT / "world4b-quantized.pt"
    )
    stats, images, plans, real = benchmark(RoundTrip)
    with np.load(OUT / "bench.npz") as result:
        np.testing.assert_array_equal(real, result["recorded"])
        delta = {}
        for tag in ("continued", "original"):
            delta[tag] = dict(
                pixel_mae=float(np.abs(images.astype(float) - result[tag]).mean()),
                plan_xy_m=float(
                    np.linalg.norm(plans[:, :, :2] - result[tag + "_plans"][:, :, :2], axis=-1).mean()
                ),
            )
    np.savez(OUT / "roundtrip.npz", images=images, plans=plans)
    report(
        "roundtrip.json",
        dict(quant_control=stats, distances=delta, continued_sha=prior["continued"]["source"]),
    )
    print(stats, delta)


if __name__ == "__main__":
    main()
