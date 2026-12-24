"""Local single-batch WM timings following openpilot.distill/rl/{server,env}.py."""

import argparse
import hashlib
import io
import json
import time

import cv2
import numpy as np
import torch
from segment import DEFAULT, ROOT, Segment
from torch.package import PackageImporter


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def load_models():
    base = ROOT / "models"
    path = base / "model.fp8_nvfp4.torchpackage"
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "838729020a58f6b6a6f88e5a6786c08483c7b75f72576045acda05407ef09dd1"
        ):
            raise ValueError("World model checksum mismatch")
    importer = PackageImporter(str(path))
    meta = importer.load_pickle("meta", "meta.pkl")["model_io"]
    print(meta)
    model = importer.load_pickle("model", "model.pkl")
    print("loading quantized state")
    state = torch.load(
        io.BytesIO(importer.load_binary("assets", "state_dict.pt")), map_location="cuda:0", weights_only=False
    )
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.eval()
    print("attention:", model.config.transformer.attention_impl, "blocks:", len(model.blocks))
    from collections import Counter

    print("weights", Counter(type(t).__name__ for t in model.parameters()))
    model.compile_for_inference()
    enc, dec = [
        torch.export.load(base / f"{k}.pt2").module().to("cuda", torch.bfloat16)
        for k in ("encoder", "decoder")
    ]
    return model, meta, enc, dec


def bench(args):
    torch.manual_seed(123)
    print(torch.__version__, torch.cuda.get_device_name(), args)
    t0 = sync_time()
    model, meta, enc, dec = load_models()
    load_sec = sync_time() - t0
    dtype = meta["in_dtype"]["latents"]
    s = Segment()
    frames = meta["in_shape"]["latents"][1]
    history = frames - 6
    start = history * 4
    n = args.samples + args.warmup
    end = start + 4 * n
    rgb = np.stack([s.rgb_pair(pair) for i, pair in s.frames(end + 17) if i % 4 == 0])
    result = ROOT / "evidence" / f"wm-compiled-{args.steps}"
    result.mkdir(exist_ok=True)
    with torch.inference_mode():
        pixels = torch.from_numpy(rgb).permute(0, 3, 1, 2).to("cuda", torch.bfloat16) / 127.5 - 1
        t0 = sync_time()
        z = enc(pixels).to(dtype)
        encode_sec = sync_time() - t0
        print("encoded", z.shape, "load", load_sec, "encode", encode_sec)
        context = z[:history]
        future = z[-5:]
        times, plans, images = [], [], []
        for j in range(n):
            i = start + j * 4
            x = torch.cat([future, context, torch.randn_like(context[:1])])[None]
            pos = x.new_zeros((1, frames, 3))
            angle = torch.zeros_like(pos)
            # Recorded relative motion (last observed camera to requested frame).
            pos[0, -1, :2] = torch.as_tensor(
                s.reference(i - 4, np.array([s.t[i] - s.t[i - 4]]))[0, :2], device="cuda", dtype=dtype
            )
            yaw = s.states[i - 4 : i, 12].mean() * 0.2
            angle[0, -1, 2] = float(yaw)
            mask = torch.ones((1, frames), dtype=torch.long, device="cuda")
            mask[0, -1] = 0
            idx = torch.cat([torch.arange(history + n - j, history + n - j + 5), torch.arange(history + 1)])[
                None
            ].cuda()
            tick = sync_time()
            out = model.generate(
                latents=x,
                augments_pos_ref_augment=pos,
                ref_augment_from_augments_euler=angle,
                pose_mask=mask,
                fidxs=idx,
                steps=args.steps,
                num_prefill_frames=frames - 1,
                dtype=dtype,
                inference_schedule="linear",
                cfg=2.0,
            )
            latent = out["latents"][0, 0]
            plan = out["plan"][0].flatten()
            plans.append(plan[: plan.numel() // 2].reshape(-1, 15).float().cpu().numpy())
            mid = sync_time()
            image = dec(latent[None].bfloat16()).float()
            output = ((image + 1) * 127.5).clamp(0, 255).byte()[0].cpu().numpy()
            stop = sync_time()
            if not torch.isfinite(image).all() or not np.isfinite(plans[-1]).all() or output.std() < 2:
                raise ValueError("invalid generated output")
            images.append(output)
            times.append([mid - tick, stop - mid, stop - tick])
            context = torch.cat([context[1:], latent[None]])
            print(j, "DiT, decode, total (s)", times[-1], "pixels std", output.std())
        steady = np.asarray(times[args.warmup :])
        stats = dict(
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            segment=DEFAULT,
            mode="compiled",
            steps=args.steps,
            cfg=2,
            batch=1,
            prefill=frames - 1,
            load_s=load_sec,
            encode_s=encode_sec,
            encoded_frames=len(rgb),
            warmup=args.warmup,
            samples=args.samples,
            timings_s=times,
            mean_dit_s=steady[:, 0].mean(),
            mean_decode_s=steady[:, 1].mean(),
            mean_s=steady[:, 2].mean(),
            median_s=np.median(steady[:, 2]),
            p95_s=np.percentile(steady[:, 2], 95),
            fps=1 / steady[:, 2].mean(),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        np.savez_compressed(
            result / "outputs.npz", images=images, plans=plans, recorded=rgb[history : history + n]
        )

        def tile(x):
            return np.hstack((x[:, :, :3], x[:, :, 3:]))

        preview = np.vstack(
            [np.hstack((tile(rgb[history + k]), tile(images[k]))) for k in [0, n // 2, n - 1]]
        )
        cv2.imwrite(str(result / "recorded_generated.png"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
        (result / "benchmark.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--samples", type=int, default=34)
    bench(p.parse_args())
