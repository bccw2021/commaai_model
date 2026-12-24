"""Matched-window evaluation and video for the held-out comma5k segments."""

import json
from concurrent.futures import ThreadPoolExecutor

import av
import numpy as np
from PIL import Image, ImageDraw
from render import BG, GREEN, GRID, MUTED, WHITE, Writer, label
from segment import CACHE, TIMES
from train_pilot import OUT, SPEC, metrics

BLUE = (115, 178, 255)
ORANGE = (255, 157, 99)
COLORS = (ORANGE, BLUE, GREEN)
NAMES = ("首版模型", "官方 ONNX", "定位轨迹")


def five_sec(x):
    t = np.arange(51) / 10.0
    return np.stack([np.interp(t, TIMES, v) for v in x.T], -1)


def evaluate():
    a = np.load(OUT / "predictions.npz")
    ids = a["frame_ids"]
    assert list(a["names"]) == SPEC["val"] and len(ids[::5]) == 48
    ref = []
    for i, name in enumerate(a["names"]):
        with np.load(OUT / "official" / name / "plans.npz") as f:
            np.testing.assert_allclose(f["reference"][ids, :, :2], a["truth"][i], atol=1e-4)
            ref.append(f["plan"][ids, :, :2])
    data = np.stack([a["pred"], np.array(ref), a["truth"]], axis=2)
    # 5 Hz data for the movie, same 1 Hz endpoints as training validation for the table.
    val = data[:, ::5]

    def compare(arr):
        return {k: metrics(arr[:, j], arr[:, 2]) for j, k in enumerate(["pilot", "official"])}

    summary = json.loads((OUT / "baseline.json").read_text())
    summary.update(compare(val.reshape(-1, 3, 33, 2)))
    summary["by_segment"] = {n: compare(v) for n, v in zip(a["names"], val, strict=True)}
    report = json.loads((OUT / "reload.json").read_text())
    assert summary["pilot"] == report["pilot"]
    flat = val.reshape(-1, 3, 33, 2)
    speed = np.concatenate(
        [np.load(OUT / "official" / n / "plans.npz")["speed"][ids[::5]] for n in SPEC["val"]]
    )
    lat = np.abs([five_sec(x)[-1, 1] for x in flat[:, 2]])
    summary["slices"] = {
        k: {"count": int(mask.sum()), **compare(flat[mask])}
        for k, mask in [
            ("speed_lt_5mps", speed < 5),
            ("speed_ge_5mps", speed >= 5),
            ("abs_lateral5_ge_5m", lat >= 5),
            ("abs_lateral5_lt_5m", lat < 5),
        ]
    }
    summary["windows"] = report["validation_windows"]
    summary["improvement_over_mean"] = 1 - summary["pilot"]["ade5_m"] / summary["train_mean"]["ade5_m"]
    summary["best_epoch"] = report["epoch"]
    summary["pilot_wins_vs_official"] = sum(
        x["pilot"]["ade5_m"] < x["official"]["ade5_m"] for x in summary["by_segment"].values()
    )
    summary["max_abs_lateral_5s_m"] = {
        k: float(max(abs(five_sec(x)[-1, 1]) for x in val[:, :, i].reshape(-1, 33, 2)))
        for i, k in enumerate(["pilot", "official", "truth"])
    }
    (OUT / "comparison.json").write_text(json.dumps(summary, indent=2))
    print(summary["pilot"], summary["official"], summary["max_abs_lateral_5s_m"])
    return summary, ids, data


def overview(report):
    im = Image.new("RGB", (1344, 782), BG)
    d = ImageDraw.Draw(im)
    label(d, (50, 53), "双摄轨迹预测   /   首版监督训练", 34, WHITE, True)
    label(
        d,
        (50, 108),
        "comma5k     31 段训练    ·    8 段验证    ·    384 个验证窗口    ·    仅用图像预测",
        20,
        MUTED,
    )
    label(d, (50, 182), "验证集 5 秒平均位移误差（米）", 23, WHITE, True)
    for i, (key, title, c) in enumerate(
        [
            ("initial", "随机初始化", MUTED),
            ("train_mean", "平均轨迹", MUTED),
            ("pilot", "首版模型", ORANGE),
            ("official", "官方 ONNX", BLUE),
        ]
    ):
        m = report[key]["ade5_m"]
        y = 256 + 68 * i
        label(d, (50, y), title, 19, c)
        d.rounded_rectangle((181, y - 11, 181 + 23 * m, y + 11), radius=4, fill=c)
        label(d, (196 + 23 * m, y), f"{m:.2f}", 20, c, True)
    label(d, (722, 182), "各轮验证误差（米）", 23, WHITE, True)
    hist = json.loads((OUT / "history.json").read_text())
    for v in range(10, 19, 2):
        y = 474 - 29 * (v - 10)
        d.line((778, y, 1273, y), fill=GRID, width=1)
        label(d, (762, y), str(v), 16, MUTED, False, "rm")
    pts = []
    for row in hist:
        x = 782 + row["epoch"] * 96
        y = 474 - 29 * (row["ade5_m"] - 10)
        pts.append((x, y))
        label(d, (x, 502), str(row["epoch"]), 17, MUTED, False, "mm")
    d.line(pts, fill=ORANGE, width=4)
    for i, (x, y) in enumerate(pts):
        c = GREEN if i == report["best_epoch"] else ORANGE
        d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=c)
        label(d, (x, y + (24 if i in (1, 3) else -24)), f"{hist[i]['ade5_m']:.2f}", 16, c, True, "mm")
    label(d, (1022, 541), "训练轮次（0 为初始化）", 16, MUTED, False, "mm")
    d.line((50, 580, 1294, 580), fill=GRID, width=2)
    label(
        d,
        (50, 631),
        f"第 {report['best_epoch']} 轮最佳，较训练集平均轨迹降低 {report['improvement_over_mean']:.1%}。",
        25,
        WHITE,
        True,
    )
    label(d, (50, 690), "短板集中在转弯与低速场景。第 4、5 轮训练损失继续下降，验证误差上升。", 20, MUTED)
    label(
        d,
        (50, 736),
        "误差取未来 0.1 至 5.0 秒的 50 个等间隔平面距离均值，越低越好。仅代表这 8 段本地验证数据。",
        17,
        MUTED,
    )
    im.save(OUT / "summary.png")


def load_clip(job):
    name, ids = job
    frames = []
    with av.open(str(CACHE / name / "fcamera.hevc")) as source:
        source.streams.video[0].cctx.thread_count = 3
        for i, frame in enumerate(source.decode(video=0)):
            if i in ids:
                img = frame.reformat(
                    width=848, height=round(frame.height * 848 / frame.width), format="rgb24"
                ).to_ndarray()
                frames.append(img)
            if i == ids[-1]:
                break
    assert len(frames) == len(ids)
    return frames


def movie(ids, data):
    # Take a 10s excerpt around the strongest recorded bend per held-out segment.
    starts = []
    for values in data:
        displacement = [abs(five_sec(sample[2])[-1, 1]) for sample in values]
        starts.append(int(np.clip(np.argmax(displacement) - 25, 0, len(ids) - 50)))
    jobs = [(name, ids[k : k + 50]) for name, k in zip(SPEC["val"], starts, strict=True)]
    writer = Writer(OUT / "comparison.mp4", 1280, 720, 5)
    with ThreadPoolExecutor(3) as pool:
        for i, frames in enumerate(pool.map(load_clip, jobs)):
            name, seq = jobs[i]
            for j, rgb in enumerate(frames):
                paths = [five_sec(x) for x in data[i, starts[i] + j]]
                im = Image.new("RGB", (1280, 720), BG)
                d = ImageDraw.Draw(im)
                label(d, (25, 36), f"验证片段  {i + 1:02d} / 08     {name[:8]}", 23, WHITE, True)
                label(d, (831, 36), f"窄视角     {seq[j] / 20:.1f} s", 18, MUTED, False, "rm")
                im.paste(Image.fromarray(rgb), (0, 334 - len(rgb) // 2))
                label(d, (882, 36), "未来 5 秒轨迹", 23, WHITE, True)
                label(d, (1250, 36), "单位  m", 16, MUTED, False, "rm")
                # Equal axis scales, +x forward/up and +y right.
                for y in range(0, 151, 30):
                    yy = 556 - 3 * y
                    d.line((918, yy, 1255, yy), fill=GRID, width=1)
                    label(d, (904, yy), str(y), 16, MUTED, False, "rm")
                for x in range(-50, 51, 25):
                    xx = 1086 + 3 * x
                    d.line((xx, 106, xx, 556), fill=GRID, width=1)
                    label(d, (xx, 580), str(x), 15, MUTED, False, "mm")
                for k in (2, 1, 0):
                    pts = [(1086 + float(y) * 3, 556 - float(x) * 3) for x, y in paths[k]]
                    d.line(pts, fill=COLORS[k], width=[3, 5, 9][k])
                    x, y = pts[-1]
                    d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=COLORS[k])
                for k, (title, c) in enumerate(zip(NAMES, COLORS, strict=True)):
                    x = [28, 355, 680][k]
                    d.line((x, 638, x + 32, 638), fill=c, width=5)
                    label(d, (x + 43, 638), title, 19, c, True)
                    if k < 2:
                        err = np.linalg.norm(paths[k][1:] - paths[2][1:], axis=1).mean()
                        label(d, (x, 680), f"5 秒平均误差  {err:.2f} m", 18, WHITE)
                label(d, (1250, 658), "车体坐标   ·   上为前，右为正", 16, MUTED, False, "rm")
                if j == 25:
                    im.save(OUT / f"example-{i + 1}.jpg", quality=93)
                writer.write(im)
    writer.close()


if __name__ == "__main__":
    report, ids, data = evaluate()
    overview(report)
    movie(ids, data)
