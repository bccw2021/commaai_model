"""Render the fixed-clip teacher comparison in Chinese, using only verified statistics."""

from PIL import Image, ImageDraw
from render import BG, GOLD, GREEN, GRID, MUTED, WHITE, label
from springbok_visual import OUT, read


def main():
    ds = read("checks.json")
    probes = read("spatial.json")
    scores = ds["scores"]
    stats = ds["comparisons"]
    image = Image.new("RGB", (1440, 1010), BG)
    draw = ImageDraw.Draw(image)

    def text(x, y, s, size=20, c=WHITE, bold=False, anchor="lm"):
        label(draw, (x, y), s, size, c, bold, anchor)

    def line(x, y, u, v, c=GRID, w=1):
        draw.line((x, y, u, v), c, w)

    text(52, 48, "Springbok    /    双摄视觉表征与轨迹误差", 34, WHITE, True)
    text(1384, 50, "GB10     ·     31 段训练     /     8 段验证     ·     384 个窗口", 20, MUTED, False, "rm")
    line(52, 92, 1388, 92)
    text(52, 135, "相邻双摄画面的线性预测", 25, WHITE, True)
    text(748, 135, "完整教师的 5 秒轨迹平均误差", 25, WHITE, True)
    for x in (52, 748):
        text(x, 177, "特征与误差" if x == 52 else "模型配置", 18, MUTED)
    for x, h in [(463, "微调前"), (630, "微调后"), (1376, "ADE  /  米")]:
        text(x, 177, h, 18, MUTED, False, "rm")
    line(692, 120, 692, 395)
    probe_list = [
        ("mean", "speed", "车速   m/s", 3),
        ("mean", "acceleration", "纵向加速度   m/s²", 3),
        ("mean", "yaw_rate", "偏航角速度   rad/s", 5),
        ("grid", "speed", "保留空间位置的车速   m/s", 3),
    ]
    order = [
        ("previous", "上一版教师"),
        ("masked", "上一版关闭 ConvNeXt 输入"),
        ("road", "加入分区运动修正"),
        ("grid-tuned", "再加入微调后的空间特征"),
    ]
    for i, ((method, key, title, precision), (model, name)) in enumerate(zip(probe_list, order, strict=True)):
        y = 220 + i * 49
        a, b = [probes[k][method]["single"][key]["mae"] for k in ("base", "tuned")]
        text(52, y, title)
        text(463, y, f"{a:.{precision}f}", 21, WHITE, False, "rm")
        text(508, y, "→", 20, MUTED)
        text(630, y, f"{b:.{precision}f}", 21, GREEN if b < a else GOLD, True, "rm")
        text(748, y, name)
        text(1376, y, f"{scores[model]['ade5_m']:.3f}", 24, GREEN if i == 3 else WHITE, i == 3, "rm")
    line(52, 409, 1388, 409)
    text(52, 458, "每段视频的 5 秒 ADE 改善量", 26, WHITE, True)
    text(1384, 457, "正值表示误差降低     ·     两列使用不同刻度", 19, MUTED, False, "rm")
    text(52, 509, "片段", 18, MUTED)
    columns = [
        ("previous_vs_grid-tuned", "完整教师相对上一版  /  米", 1, 458, 115),
        ("road_vs_grid-tuned", "单独加入 ConvNeXt 修正  /  厘米", 100, 1004, 10.9),
    ]
    for key, head, mul, zero, scale in columns:
        text(zero - 140, 509, head, 19, MUTED)
        line(zero, 534, zero, 856, MUTED)
        for i, v in enumerate(stats[key]["clip_gain"]):
            y = 554 + 40 * i
            if mul == 1:
                text(52, y, ds["val"][i][:8], 19, WHITE)
            val = v * mul
            x = zero + val * scale
            c = GREEN if val > 0 else GOLD
            draw.rectangle((min(x, zero), y - 7, max(x, zero), y + 7), c)
            text(
                x + 10 if val > 0 else x - 10,
                y,
                f"{val:+.2f}" if mul == 1 else f"{val:+.1f}",
                18,
                c,
                True,
                "lm" if val > 0 else "rm",
            )
    line(52, 866, 1388, 866)
    text(52, 905, "平均", 21, WHITE, True)
    for key, _, mul, zero, _ in columns:
        v = stats[key]
        text(
            zero - 140,
            905,
            f"{mul * v['gain']:+.3f} 米" if mul == 1 else f"{mul * v['gain']:+.1f} 厘米",
            23,
            GREEN,
            True,
        )
        text(zero + 12, 905, f"{v['improved']} / 8 段改善", 19, WHITE)
    text(
        52,
        966,
        "线性预测使用冻结的 512 维特征。轨迹对照固定同一批窗口。按片段重采样，两组改善量的 95% 区间均包含零。",
        19,
        MUTED,
    )
    image.save(OUT / "overview.png")


if __name__ == "__main__":
    main()
