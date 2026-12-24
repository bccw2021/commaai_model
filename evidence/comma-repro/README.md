# openpilot 1.0 小样本训练复现

2026-12-19，NVIDIA GB10，PyTorch 2.12.1+cu130，torchao 0.17.0。只读本机已有数据和公开权重。按 [官方模型卡](https://blog.comma.ai/1.0release-model-card/) 实现主要训练阶段，保留原始 ONNX、Scarab-V2 和下载的 4B。所有衍生权重供离线研究使用，不接入车辆。

[结果总览](overview.png) · [闭环对照视频](sim/comparison.mp4) · [逐项核验](checks.json) · [独立推理](inference.json) · [复跑入口](../../scripts/reproduce_comma.py)

**复现程度**　使用官方 4B 结构和量化权重继续训练，沿用此前本地从随机初始化训练的 Springbok，从逐节点还原的 Scarab-V2 复制权重开始学生训练。公开的推理模型不能还原原始浮点权重、优化器状态或完整训练代码。本次没有获得可逐层核对的官方 Springbok 训练图与预训练检查点，也没有原始大规模车队数据和生产标签。结果不能视为官方模型的等价替代。

## 核心结论

同样回放 8 段验证视频，最终 FP16 模型的 5 秒 ADE 比原始 ONNX 低 0.046 米。按片段统计，4 段下降，4 段上升。单个片段 013b8cfc 就降低了 0.417 米。去掉这一段，剩余 7 段的平均误差反而高出 0.007 米。横向和纵向动作指标也未一致改善。应保留原始权重作为基准。

![8 个片段的轨迹变化、闭环奖励与世界模型下一帧](overview.png)

### 真实视频回放

使用 [固定划分](../scarab-v1/split.json)，31 段训练，8 段验证。验证逐段清零图像、意图和特征队列，20 Hz 连续输入，每段 981 帧。每个新导出模型分别回放 7,848 帧。官方 ONNX 与原始 V2 使用此前同片段的 [完整回放](../scarab-v2/streams.npz)。从第 2 到 49 秒，每秒一个窗口，合计 384 个。将模型和定位参考分别插值到未来 0.1 至 5.0 秒的 50 个时刻，计算平面欧氏距离，ADE 取均值，FDE 取末点。窗口重叠，验证数据也用于选择 Springbok 轮次。没有独立测试集。

| 完整流式驾驶模型 | 5 秒 ADE m ↓ | 5 秒 FDE m ↓ | 横向 MAE m ↓ | 横向动作 MAE m/s² ↓ | 纵向动作 MAE m/s² ↓ |
|---|---:|---:|---:|---:|---:|
| 官方 ONNX | 1.3543 | 3.2511 | 0.8678 | 0.1577 | 0.2828 |
| 原始 Scarab-V2 | 1.3542 | 3.2512 | 0.8679 | 0.1577 | 0.2829 |
| 监督对照 FP16，保留原残差 | **1.2987** | 3.1492 | 0.8728 | 0.1573 | 0.2834 |
| 完整流程 FP32 | 1.3002 | 3.1531 | 0.8819 | 0.1570 | 0.2945 |
| 完整流程 FP16 | 1.3086 | 3.1691 | 0.8807 | 0.1570 | 0.2942 |

[逐段评估](evaluation.json) · [预测和参考数组](evaluation.npz) · [合并、重载与回放](../../scripts/finish_repro.py)

## 训练方法与取舍

[官方发布说明](https://blog.comma.ai/1.0release/) 说明了训练规模，模型卡补充了世界模型与末轮蒸馏细节。下表按各阶段实际使用量记录。预先编码所有画面不等于对所有窗口做了反向传播。

| 阶段 | 官方规模 | 本机实际执行 |
|---|---|---|
| 4B 世界模型 | 1,000 万段 | 对 39 段的 9,750 对画面编码。每阶段每训练段抽一个窗口，31 步双向、31 步分块因果 |
| Springbok 预训练 | 200 万段 | 本机 374,891,775 参数模型，两轮共 186 步，沿用已有第 2 轮检查点 |
| Scarab 预训练与中期蒸馏 | 预训练 200 万段 | 在 V2 副本上做 93 步监督训练，再做 93 步监督加蒸馏，另跑 93 步等量监督对照 |
| 世界模型内 TD3 | Springbok 10 万段，Scarab 5 万段 | 两个策略各使用相同的两段训练视频，另取同一段留出视频评估。单机顺序执行 |
| Scarab 最终蒸馏 | 16,000 个仿真窗口 | 只用 4 次训练仿真的 72 个缓存窗口，24 步更新残差动作策略 |

### 4B 训练

[官方 4B](https://huggingface.co/commaai/worldmodel-4B) 使用指定 Hugging Face 缓存的修订版 `20a7eb27abbf87eaafd15cfee92e33a6276c1185`。文件 `model.fp8_nvfp4.torchpackage` 的 SHA-256 是 `838729020a58f6b6a6f88e5a6786c08483c7b75f72576045acda05407ef09dd1`，与原项目副本一致。固定 [双摄 VAE](https://huggingface.co/commaai/vit-ae-2x-f8c32) 编解码器。使用包内 DiT 和 RFScheduler，56 块，宽度 2,304，36 头，每帧 128 个空间 token，共 3,907,673,922 个可训练参数。

1. 将 112 个 Float8Tensor 和 112 个 NVFP4Tensor 反量化，使用 FP32 主权重、BF16 自动混合精度、SDPA 和逐块激活检查点。采用 Adafactor，学习率 5e-5，批量 1，梯度范数上限 1，峰值 PyTorch 分配 29.62 GiB。
2. 每个窗口依次拼接 5 帧未来录像参考、9 帧历史和 1 帧目标，配合真实相对位姿和时间索引。运动条件以 10% 概率丢弃。未来参考仅给世界模型。双向阶段训练后 10 帧，因果阶段只监督目标帧，部分历史帧加入最高 0.15 时间步的噪声。使用整帧内可见、帧间下三角的掩码。
3. 把干净潜变量减去噪声作为流速度目标。总损失为速度 MSE 加 0.02 倍截断 Laplace 计划损失。权重、优化器、掩码实现、窗口和噪声分布均为本机选择。两阶段首步检查均有 688 个参数张量收到梯度，56 个块均有非零梯度，并检查首块确实更新。
4. 重新加载 FP32 权重，三项验证指标最大差为 0。只改变第 15 帧时前 14 帧输出最大差为 0，第 15 帧发生变化。调用包内量化器重新生成 FP8/NVFP4 状态字典，使用原始包的推理类和 FLEX 编译推理。

| 固定加噪验证，每段 1 个窗口 | 流速度 MSE ↓ | 计划 NLL ↓ | 计划 XY 误差 m ↓ |
|---|---:|---:|---:|
| 初始反量化权重 | 0.256291 | -2.7088 | 0.8445 |
| 双向续训 | 0.256352 | -2.6897 | 0.8724 |
| 分块因果续训 | 0.255970 | -2.7535 | 0.7942 |

加噪验证含真实目标的信号，目标噪声时间为 0.5。计划 XY 是 10 秒内 33 个非均匀节点的等权均值，不能与上方驾驶模型 5 秒 ADE 混用。

[结构与梯度](world-probe.json) · [编码](encoded.json) · [训练记录](world-training.json) · [导出校验](world-export.json) · [训练代码](../../scripts/train_world4b.py)

### 4B 采样与兼容性

对每段验证视频第 12 秒做一次下一帧预测，固定录制位姿、9 帧历史、5 帧未来参考和随机噪声，目标从纯噪声采样。每个模型另用一帧预热。批量 1、30 步、CFG 2、线性调度，无 DMD。时间包含 DiT、VAE 解码及图像回传，排除初始化、编译、历史编码与磁盘读取。RGB MSE 在 [-1, 1] 的双摄像素上计算。

| 4B 权重 | 平均秒/帧对 | P95 秒 | 帧对/秒 | 计划 XY 误差 m | RGB MSE |
|---|---:|---:|---:|---:|---:|
| 官方量化包 | 1.307 | 1.315 | 0.765 | 0.9453 | 0.005028 |
| 仅反量化再量化，零更新 | 1.286 | 1.302 | 0.777 | 0.9200 | 0.005007 |
| 续训后再量化 | 1.303 | 1.313 | 0.767 | 0.9378 | 0.004981 |

零更新对照同样从下载包反量化，转换至 BF16 并调用包内量化器，在内存中完成 CPU 到 GPU 的状态转移。续训版从保存的状态字典重载。两者独立编译，计时不含预热。零更新对照的计划误差比续训版更小，续训版的像素 MSE 略低。不能把相对官方包的误差下降归因于训练。[量化对照明细](roundtrip.json) · [实现](../../scripts/quant_control.py)

按 5 Hz 计算，生成一秒仿真需约 6.52 秒。八个样本的微小差异不足以证明速度或质量提升。[配对计时](bench.json) · [采样输出](bench.npz) · [对照代码](../../scripts/bench_repro.py)

### 驾驶策略与中期蒸馏

- **Springbok**　使用 [此前的本地实验](../springbok/README.md) 中 ConvNeXt-XL、每帧 32 个空间 token、4 层 8 头时序网络。每个窗口输入 11 对图像组成 10 个时刻，BF16、AdamW、OneCycle、批量 8。基础模型 5 秒 ADE 为 14.931 米，速度预测接近常量。它是很弱的教师。未使用另一个时序微调实验的检查点。
- **Scarab**　采用 [V2 的 440 个 ONNX 节点](../scarab-v2/README.md)，保留原始流式接口。训练时对原生运算做批处理，取 9 个特征时刻，固定通行方向 [1,0]、零变道意图。冻结 6,413,570 参数的原始残差分支。基础网络有 27,882,834 个允许更新的参数，另加仅训练使用的 4,779,608 参数图像解码器。部分无监督目标的输出头不产生梯度。使用融合后的部署网络，没有恢复 FastViT 训练时的多分支表示。
- **监督近似**　定位和标定生成 33×15 计划、姿态和动作监督，延时随机采样。车道、道路边缘和前车使用训练段上的原始 V2 软标签。缺少官方全套辅助标签与本机预训练 VGG，图像重建仅用 25 × MSE，未实现 LPIPS 项。两组都保留这些辅助项。对照组省去 Springbok 蒸馏。
- **两组对照**　Scarab 首阶段为 93 步，批量 8，AdamW 主干学习率 2e-7、解码器 2e-4。随后两组加载同一模型、优化器与 CUDA 随机状态。核对 93 批样本索引与延时逐项相同。实验组对归一化计划与基础动作增加 Smooth L1 蒸馏，教师固定，特征预先缓存。未加残差时，FP32 窗口 ADE 由 1.3512 降至 1.3209 米，加入中期蒸馏后为 1.2994 米，同等监督对照为 1.2886 米。未见额外蒸馏收益。窗口精度及执行路径与完整 FP16 回放不同。

[训练网络与目标](../../scripts/comma_repro/student.py) · [两阶段训练](../../scripts/train_scarab_stages.py) · [实验组明细](scarab-stages.json) · [监督组明细](scarab-control.json)

### TD3 与最终蒸馏

以 [官方后训练说明](https://blog.comma.ai/0112release/) 和模型卡为依据，使用续训再量化后的世界模型。冻结两套基础策略，Springbok 复制时序网络并添加残差头，共 12,473,346 个参数。Scarab 复制原图的 on_policy 分支，沿用已训练的残差初始化。二者分别用双价值网络、五步回报、目标动作平滑及延迟更新。每次采样 18 帧，两个起点共 22 个五步样本，各更新价值网络 24 次、动作策略 12 次。

用 0.6 秒前的世界模型计划插值得到当前参考加速度，横向近似为速度乘偏航率。奖励为 3 减去横纵加速度绝对误差之和，下限为零。策略目标另加横纵 jerk 与曲率变化率的平方惩罚，系数分别为 0.15、0.05 和 20。采用本地一阶执行延迟、简化平面动力学和探索噪声，未复现官方异步多节点训练。

末轮蒸馏将两个策略的 4 次训练仿真缓存转为 72 个输入窗口。教师和学生观察相同的双摄历史，用教师 TD3 动作指导学生残差分支，损失为动作 MSE 加相对 TD3 权重的改变量平方和。24 步后训练窗口动作 MSE 从 0.22514 降至 0.21832。训练窗口不含验证回放。

| 同一留出场景的平均奖励，越高越好 | 起始 | TD3 后 | 最终蒸馏后 |
|---|---:|---:|---:|
| Springbok | 2.2023 | 2.0709 | — |
| Scarab | 2.4910 | 2.4440 | 2.4521 |

验证从片段 01d43325 第 12 秒出发，固定随机种子、零探索，横纵延迟分别为 0.3 和 0.5 秒。各组运行 3.6 秒，前三帧等待历史参考，其余 15 帧计分。所有 9 次仿真合计 162 对画面，135 个有效奖励均已复算。两套策略在这个起点上的奖励都下降，不能据此推断普遍性能。闭环奖励来自世界模型，与真实视频轨迹误差衡量的目标不同。

[仿真与末轮蒸馏](../../scripts/rollout_repro.py) · [TD3 实现](../../scripts/springbok/td3.py) · [动作与奖励](rollouts.json) · [逐帧数据](sim/) · [对照视频](sim/comparison.mp4)

## 权重、加载与复跑

| 文件 | 用途 |
|---|---|
| [world4b.pt](../../checkpoints/comma-repro/world4b.pt) | 约 14.6 GiB，含 FP32 参数、Adafactor 状态和随机状态，可从已保存的阶段边界恢复 |
| [world4b-quantized.pt](../../checkpoints/comma-repro/world4b-quantized.pt) | 约 3.0 GiB，配合已校验的官方 torchpackage 和 VAE，通过 ContinuedWorld 加载 |
| [Springbok 基础权重](../../checkpoints/springbok/best.pt) 与 [TD3 增量](../../checkpoints/comma-repro/springbok-td3.pt) | 使用 load_springbok 同时加载预训练策略和本轮残差策略 |
| [Scarab-trained.safetensors](../../checkpoints/comma-repro/Scarab-trained.safetensors) 与 [FP32 版本](../../checkpoints/comma-repro/Scarab-trained-fp32.safetensors) | 已合并最终残差的完整流式权重，直接传给 ScarabV2，使用同一份 graph.py |
| [Scarab-control.safetensors](../../checkpoints/comma-repro/Scarab-control.safetensors) | 监督对照的完整 FP16 模型，保留原始残差 |
| [全部阶段权重](../../checkpoints/comma-repro/) | 另含监督、蒸馏、TD3 和最终动作策略的中间产物。scarab-final.pt 仅含末轮残差，需结合 scarab-mid.pt |

### 检查本次输出

从项目根目录使用现有 [GB10 环境](../../requirements-gb10.txt) 执行。核验命令会读取约 20 GiB 检查点计算摘要，不用重新训练。独立推理会编译并加载 4B，使用已保存的首步实际加速度重放同一帧，同时独立核对两套策略动作。完整仿真记录在 sim 目录。

```bash
./run.sh scripts/reproduce_comma.py --verify
./run.sh scripts/infer_repro.py
```

只需加载最终 Scarab 时，可以在本项目的 scripts 路径下导入模型。输入为经过相机标定的双摄打包图像，单帧形状为 2×6×128×256，类型为 uint8。每段开始都要重新创建状态。

```python
import torch
from scarab_v2 import ScarabV2

net = ScarabV2("checkpoints/comma-repro/Scarab-trained.safetensors").cuda().eval()
x = net.inputs()
with torch.inference_mode():
    for frame in frames:
        x["new_img"].copy_(frame)
        out = net(**x)
        trajectory = net.plan(out["outputs"])
        action = out["outputs"][:, net.slices["action"]][:, :2]
        net.advance(x, out)
```

[独立推理脚本](../../scripts/infer_repro.py) 含完整的本地数据读取示例。只对已知来源的本机文件使用 torchpackage 和 torchao 反序列化。请保留原始包及其修订版。

### 在新目录复跑

依赖本机已有的 39 段原始数据、V1 的 5 Hz 图像与定位缓存、V2 的 20 Hz 回放输入和原始基准结果、官方模型与 VAE。命令不拉取新数据。新实验会重训本地 Springbok，重新生成特征，执行两个 4B 阶段、量化对照、两组 Scarab 训练、TD3、末轮蒸馏和回放。各阶段开独立进程释放显存。

```bash
./run.sh scripts/reproduce_comma.py --plan
./run.sh scripts/reproduce_comma.py --train trial01
```

只在命名实验中断后运行 `./run.sh scripts/reproduce_comma.py --resume trial01`。跳过已完成阶段。Springbok 按轮次、4B 按训练阶段恢复，其余中断阶段从头执行。完成后使用 `./run.sh scripts/reproduce_comma.py --verify trial01`。新文件写入 checkpoints、evidence 和 .cache 下的 springbok-trial01 及 comma-repro-trial01 目录。固定抽样和随机种子不保证所有 GPU 算子逐位可复现。

本次按阶段执行、复用了上一轮 Springbok。整合入口的计划与核验模式已运行，未用新名称再从头训练一轮。直接运行底层训练脚本可能覆盖当前实验产物，重跑请使用带名字的入口。
