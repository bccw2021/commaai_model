"""Render paired V2 / ONNX replay and centimetre-scale discrepancies on the fixed split."""

import json
from concurrent.futures import ThreadPoolExecutor

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw
from render import BG, GOLD, GREEN, GRID, MUTED, WHITE, Writer, label, project
from segment import ROOT, TIMES, Segment

OUT = ROOT / "evidence/scarab-v2"
V1 = ROOT / "evidence/scarab-v1"
BLUE = (90, 157, 255)
CARD = (21, 36, 52)
T = np.arange(51) / 10


def sample(x):
    idx = np.maximum(1, np.searchsorted(TIMES, T))
    a = ((T - TIMES[idx - 1]) / (TIMES[idx] - TIMES[idx - 1]))[:, None]
    return x[..., idx - 1, :] * (1 - a) + x[..., idx, :] * a


def frames(job):
    name, ids = job
    seg = Segment(name)
    result = []
    scale = 800 / seg.size[0]
    h = round(seg.size[1] * scale)
    crop = (h - 432) // 2
    with av.open(str(seg.path / "fcamera.hevc")) as source:
        source.streams.video[0].cctx.thread_count = 3
        for j, frame in enumerate(source.decode(video=0)):
            if j in ids:
                # Keep the optical centre fixed when cropping to 800x432.
                image = frame.reformat(width=800, height=h, format="rgb24").to_ndarray()
                if crop < 0:
                    image = cv2.copyMakeBorder(image, -crop, -crop + 1, 0, 0, cv2.BORDER_REPLICATE)
                result.append(image[max(0, crop) : max(0, crop) + 432].copy())
            if j == ids[-1]:
                break
    assert len(result) == len(ids)
    return result, seg.camera[0], scale, crop


def panel(img, camera, scale, crop, paths, name, j, frame_id, stats):
    v2, onnx, truth = paths
    curve = np.linalg.norm(v2[:, :2] - onnx[:, :2], axis=-1) * 100
    im = Image.new("RGB", (1360, 800), BG)
    d = ImageDraw.Draw(im)
    label(d, (32, 44), "Scarab-V2", 32, GREEN, True)
    label(d, (241, 45), "与官方 ONNX 的轨迹对照", 25, WHITE, True)
    label(
        d,
        (1324, 46),
        f"comma5k    /    {j + 1:02d}  ·  08      {name[:8]}       {frame_id / 20:04.1f} s",
        19,
        MUTED,
        False,
        "rm",
    )
    for path, color, width in [(truth, GOLD, 3), (onnx, BLUE, 9), (v2, GREEN, 3)]:
        uv = project(path, camera, scale, crop)
        if len(uv) > 1:
            cv2.polylines(img, [uv], False, color, width, cv2.LINE_AA)
    im.paste(Image.fromarray(img), (32, 89))
    d.rounded_rectangle((32, 539, 832, 752), 12, CARD)
    label(d, (54, 569), "两条预测轨迹的平面距离", 19, WHITE, True)
    label(d, (810, 569), f"本帧 5 秒均值    {curve[1:].mean():.2f} cm", 19, GREEN, True, "rm")
    for c in (0, 5, 10, 15):
        y = 709 - 6 * c
        d.line([103, y, 799, y], GRID)
        label(d, (90, y), f"{c} cm" if c == 15 else str(c), 14, MUTED, False, "rm")
    for s in range(6):
        label(d, (103 + 139.2 * s, 730), f"{s} s", 14, MUTED, False, "mm")
    d.line([(103 + 139.2 * t, 709 - 6 * e) for t, e in zip(T, curve)], GREEN, 3)
    d.rounded_rectangle((854, 89, 1328, 752), 12, CARD)
    label(d, (877, 122), "未来 5 秒", 22, WHITE, True)
    label(d, (1305, 122), "车体坐标  /  米", 16, MUTED, False, "rm")
    for y in range(0, 151, 30):
        yy = 570 - 2.7 * y
        d.line((921, yy, 1299, yy), GRID)
        label(d, (908, yy), str(y), 15, MUTED, False, "rm")
    for x in range(-60, 61, 30):
        xx = 1110 + 2.7 * x
        d.line((xx, 165, xx, 570), GRID)
        label(d, (xx, 593), str(x), 15, MUTED, False, "mm")
    for path, color, width in [(truth, GOLD, 4), (onnx, BLUE, 10), (v2, GREEN, 3)]:
        pts = [(1110 + 2.7 * y, 570 - 2.7 * x) for x, y, _ in path]
        d.line(pts, color, width, joint="curve")
        x, y = pts[-1]
        r = width * 0.5 + 2
        d.ellipse((x - r, y - r, x + r, y + r), color)
    for x, txt, c in [(880, "Scarab-V2", GREEN), (1042, "官方 ONNX", BLUE), (1200, "定位", GOLD)]:
        d.line((x, 633, x + 25, 633), c, 5)
        label(d, (x + 34, 633), txt, 17, c, True)
    d.line((878, 662, 1305, 662), GRID)
    label(d, (878, 690), "384 个窗口  ·  5 秒平均位移误差", 17, MUTED)
    label(d, (878, 722), f"V2   {stats['v2_vs_truth']['ade5_m']:.4f} m", 19, GREEN, True)
    label(d, (1088, 722), f"ONNX   {stats['onnx_vs_truth']['ade5_m']:.4f} m", 19, BLUE, True)
    label(
        d, (32, 775), "双摄 20 Hz 独立回放     /     窄视角投影仅供示意     /     官方权重，未微调", 15, MUTED
    )
    label(d, (1326, 775), "GB10    ·    FP16", 15, MUTED, False, "rm")
    return im


def summary(a):
    return dict(
        mean=float(a.mean()), p50=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max())
    )


def main():
    stats = json.loads((OUT / "replay.json").read_text())["metrics"]
    z = np.load(OUT / "streams.npz")
    names = z["names"]

    def xyz(key):
        return sample(z[key][..., 917:1412].reshape(8, 981, 33, 15)[..., :3])

    truth = sample(np.stack([np.load(V1 / "official" / name / "plans.npz")["reference"] for name in names]))
    v2, onnx = xyz("scarab_v2"), xyz("onnx")
    d = np.linalg.norm((v2 - onnx)[..., 1:, :2], axis=-1)
    errors = {}
    for name, sel in [("matched", d[:, 40::20]), ("full", d)]:
        errors[name] = dict(ade5_m=summary(sel.mean(-1)), fde5_m=summary(sel[:, :, -1]))
    assert abs(errors["matched"]["ade5_m"]["mean"] - stats["v2_vs_onnx"]["ade5_m"]) < 1e-7
    jobs = []
    for j, name in enumerate(names):
        # Include both high-discrepancy cases and bends. No selection for the reported metrics.
        ids = np.arange(40, 981, 4)
        signal = d[j, ids].mean(-1) if j % 2 == 0 else abs(truth[j, ids, -1, 1])
        start = int(np.clip(signal.argmax() - 15, 0, len(ids) - 30))
        jobs.append((name, ids[start : start + 30]))
    errors["clip_frames"] = {n: ids.tolist() for n, ids in jobs}
    (OUT / "trajectory_errors.json").write_text(json.dumps(errors, indent=2) + "\n")
    writer = Writer(OUT / "replay.mp4", 1360, 800, 5)
    with ThreadPoolExecutor(3) as pool:
        for j, (imgs, camera, scale, crop) in enumerate(pool.map(frames, jobs)):
            name, ids = jobs[j]
            for pos, (rgb, i) in enumerate(zip(imgs, ids, strict=True)):
                im = panel(rgb, camera, scale, crop, (v2[j, i], onnx[j, i], truth[j, i]), name, j, i, stats)
                if pos == 15:
                    im.save(OUT / f"example-{j + 1}.jpg", quality=94)
                writer.write(im)
            print(j + 1, name)
    writer.close()


if __name__ == "__main__":
    main()
