# Springbok 训练复现实验

2026-12-19 在本机 NVIDIA GB10 完成。沿用 [39 段划分](../scarab-v1/split.json)，未下载额外数据或权重。跑通了约 3.75 亿参数的多任务预训练、4B 世界模型闭环仿真和 TD3 残差后训练。**这批数据上的驾驶预测仍接近平均轨迹，不能用于实车。**

[训练曲线和双摄重建](overview.png) · [闭环视频](posttrain/comparison.mp4) · [逐项检查及权重摘要](checks.json) · [网络实现](../../scripts/springbok/model.py)

## 复现范围

[openpilot 1.0 模型卡](https://blog.comma.ai/1.0release-model-card/) 给出视觉编码、时序策略、标签、连续量损失和后训练奖励。按 [1.0 发布说明](https://blog.comma.ai/1.0release/) 的口径，官方预训练约 375M 参数、200 万段，后训练约 12.5M 参数、10 万段。残差策略与五步回报参考 [0.11.2 训练说明](https://blog.comma.ai/0112release/)。本地参考了 [openpilot.distill](https://github.com/YassineYousfi/openpilot.distill/tree/e53db05a0c78d2a75c9f3e66af988d2a0eca941e) 中的坐标、标签和世界模型上下文处理方法。

本机 1.0 源码中的 big_driving_tinygrad.pkl 是 Git LFS 指针。官方 [驾驶模型仓库](https://huggingface.co/commaai/openpilot_driving_models/tree/main) 有多个大模型 ONNX，未找到可以验证为本次 1.0 Springbok 预训练用的完整训练图和配套权重。本次随机初始化，依据公开规格自行实现训练网络。没有逐层核对官方 Springbok，也没有导入官方 Springbok 驾驶权重。4B 是模拟环境，与 375M 驾驶策略分别加载。

| 部分 | 本机实现与取舍 |
|---|---|
| 双摄 | 每路取前后两帧 512×256 YUV420，依次打包为 24×128×256。每个样本用 11 对画面，5 Hz 下覆盖 2 秒，组成 10 个时刻。 |
| 编码器 | timm ConvNeXt-XL，阶段为 3、3、27、3 块。含投影共 349,283,072 个参数。每时刻产生 4×8 个 512 维 token。 |
| 时间模型 | 4 层 8 头，单头 64 维。一个时刻内 32 个 token 双向可见，禁止访问未来。采用可学习时空位置、Q/K 归一化和帧内均值读出。意图固定为零，通行方向固定 [1,0]。 |
| 预测 | 10 秒 33 点的三维位置、速度、加速度、姿态及角速度，另预测横纵加速度、相机运动和标定、车道、路缘、前车及双摄图像。未覆盖官方全部辅助任务。 |
| 监督 | 原始定位记录生成 9,750 组 33×15 标签。全部 XYZ 与 V1 的定位参考逐点一致。每个训练窗口随机采样横向 0.15–0.50 秒、纵向 0.25–0.75 秒的前瞻时间，根据官方公式计算动作。 |
| 辅助标签 | 原数据没有官方生产标注。只在 31 段训练数据上用本地 Scarab-V2 生成车道、路缘和前车软标签。轨迹和动作未使用教师输出。这项替代与官方大模型训练有差异。 |
| 损失 | 连续量使用截断的 Laplace 负对数似然，额外加权 XY，概率项用软标签交叉熵。重建目标是当前双摄 256×128 RGB，范围为 [-1,1]。本机缺少预训练 VGG，仅使用 25 × MSE，省略 LPIPS。权重、数值尺度和解码器是本地选择，见 [损失代码](../../scripts/springbok/loss.py)。 |

## 预训练与开环验证

全参数 374,891,775，BF16 混合精度，AdamW，峰值学习率 0.0001，OneCycle，批量 8，每段每轮抽 24 个窗口。每轮 93 步，2 轮共 186 步。两轮的训练及轮末验证分别约 131 和 129 秒，峰值 PyTorch 分配 21.84 GiB。每轮第一步对各模块做梯度检查。训练集重建 MSE 的轮均值从 0.1741 降至 0.0562。[配置](spec.json) · [标签](labels.json) · [辅助来源](aux.json) · [历史](history.json) · [独立重载](reload.json)

8 个验证片段各按第 2 至 49 秒每秒一次采样，共 384 个窗口。将平面轨迹插值至未来 0.1 到 5.0 秒，取 50 个欧氏距离的均值为 ADE，最后一点距离为 FDE。窗口会重叠，验证集用于选轮次，缺少独立测试集。

| 方法 | 5 秒 ADE（米） | 5 秒 FDE（米） | 5 秒横向 MAE（米） |
|---|---:|---:|---:|
| 训练集平均轨迹 | 14.995 | 30.572 | 5.458 |
| 初始化，输出带训练集中心值 | 14.993 | 30.566 | 5.425 |
| 第 1 轮 | 15.340 | 31.252 | 5.404 |
| 第 2 轮 | 14.931 | 30.471 | 5.335 |
| 独立的时序微调实验 | 14.679 | 30.013 | 5.477 |
| [此前的 Scarab-V1](../scarab-v1/README.md) | 11.511 | 23.983 | 5.492 |

第 2 轮权重重新加载后，全部验证轨迹和动作的最大绝对差均为 0。用改变后五帧像素的方式测试因果性，前五帧各项被测输出最大差为 0，后续轨迹出现变化。模型初速预测集中在 13.797–13.878 m/s，标准差仅 0.012 m/s，真实初速标准差为 6.518 m/s。图像重建改善没有带来相当的驾驶预测收益。

![双摄重建和两轮训练结果](overview.png)

### 独立时序实验

冻结第 2 轮视觉网络并缓存特征。仅从训练片段计算每个空间位置及通道的均值与标准差。在时序网络前标准化，增加 XY 和前向速度 Smooth L1 监督，单独更新时序网络和轨迹、动作头，共 8 轮。采用验证 ADE 最低的第 3 轮。独立重载并直接输入双摄画面后，速度预测标准差上升到 2.290 m/s，初速 MAE 从 5.449 降至 5.358 m/s。横向与动作误差略升，没有替换两阶段实验中的基础模型。[逐轮结果](temporal-history.json) · [重载结果](temporal-reload.json)

## 4B 世界模型后训练

冻结第 2 轮基础模型，复制其时序部分，另建 12,473,346 个参数的残差策略。连续生成时每步输入 9 个历史潜变量、5 个未来录制参考潜变量、当前噪声和模拟位姿。未来录制数据仅供世界模型使用。4B DiT 使用本机 FP8/NVFP4 权重，每帧 30 步，CFG 2。世界模型生成的双摄画面送回驾驶策略。每步 0.2 秒，采用一阶执行延迟和简化平面动力学，半分辨率图像转回打包 YUV 时重复亮度采样。

用 0.6 秒前的世界模型计划，在 0.6 秒处插值得到参考速度、偏航率、纵向加速度。局部近似横向加速度为前向速度乘偏航率。奖励取 3 减横纵加速度绝对误差之和，下限为 0。动作损失还包含横向、纵向 jerk 和曲率变化率的平方惩罚，系数依次为 0.15、0.05、20。使用双价值网络、目标平滑、五步回报和延迟策略更新。具体动力学、探索噪声、优化参数及参考加速度换算均为本地选择。

两段训练回放各 18 帧，获得 22 个五步样本。价值网络更新 24 次，策略更新 12 次。验证只用一个留出片段的同一起点、随机种子和无探索动作，各跑 3.6 秒，前三帧等待历史参考，每次计分 15 帧。**预训练策略平均奖励 2.152，残差策略 2.043，下降 0.109。** 样本不足以判断方法的一般效果，不推荐切换到该残差策略。

首轮发现 VAE 输出为 NHWC，策略需要 NCHW。已修正通道顺序、加入布局检查，并从原始预训练权重重新跑完训练与对照。旧结果已被替换。修正后逐帧检查了 72 帧布局和全部 60 个有效奖励。[后训练记录](posttrain/summary.json) · [对照回放](posttrain/comparison.mp4)

## 权重与复跑

- [best.pt](../../checkpoints/springbok/best.pt) 是第 2 轮完整基础权重。[last.pt](../../checkpoints/springbok/last.pt) 额外保存优化器、学习率、随机状态和历史。
- [residual-td3.pt](../../checkpoints/springbok/residual-td3.pt) 保存残差策略与双价值网络，配合 best.pt 使用。
- [temporal-control.pt](../../checkpoints/springbok/temporal-control.pt) 是独立实验增量，通过 [load_refined](../../scripts/refine_springbok.py) 与 best.pt 组合，不与 TD3 叠加。

在项目根目录检查现有成果，无需训练或下载。

```bash
./run.sh scripts/test_springbok.py
./run.sh scripts/check_springbok.py
```

完整运行顺序如下。依赖项目已有的 V1 双摄缓存、V2 辅助模型、4B 世界模型和 VAE。已有 last.pt 时训练脚本会保护已完成的工作，可在相同配置下用 --resume 恢复中断的训练。全新实验应另存本轮产物，避免混用不同基础权重。

```bash
./run.sh scripts/prepare_springbok.py
./run.sh scripts/aux_springbok.py
./run.sh scripts/train_springbok.py --epochs 2 --batch 8
./run.sh scripts/evaluate_springbok.py
./run.sh scripts/posttrain_springbok.py --frames 18
./run.sh scripts/cache_springbok.py
./run.sh scripts/refine_springbok.py
./run.sh scripts/render_springbok.py
./run.sh scripts/check_springbok.py
```
