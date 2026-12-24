# Scarab-V2　从 openpilot 1.0 ONNX 逐节点还原 PyTorch

2026-12-19 在 NVIDIA GB10 上运行。**默认权重是官方部署权重的无损转换。** 在 384 个相同时刻，Scarab-V2 与官方 ONNX 未来 5 秒预测轨迹的平均平面距离为 **9.0 毫米**。和实际定位轨迹相比，两者的平均误差均约为 **1.35 米**。这两项指标分别衡量复现精度与轨迹预测误差。

[48 秒回放](replay.mp4) · [原生 PyTorch](../../scripts/scarab_v2/graph.py) · [默认权重](../../checkpoints/scarab-v2/Scarab-V2.safetensors) · [节点索引](nodes.csv) · [权重索引](weights.csv) · [自动检查](checks.json)

![窄视角投影、车体坐标与两条预测之间的距离](example-4.jpg)

## 复现边界

唯一结构来源是 [openpilot v1.0 部署文件](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/modeld/models/driving_supercombo.onnx) 对应的 [本地 ONNX](../../models/driving_supercombo.onnx)。其 SHA-256 与本地 Git LFS 指针一致，值为 `962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548`。详见 [opset、checkpoint、I/O 和哈希](build.json)。

[生成器](../../scripts/build_scarab_v2.py) 校验固定文件，读取 opset 20 图，按拓扑顺序为全部 440 个节点生成显式 PyTorch 运算，覆盖 26 种算子。生成时将固定的形状和轴等整型常量写入代码，保留卷积组数、步幅、填充、GELU 两种近似模式、LayerNorm 的 epsilon、矩阵方向、分支和拼接顺序。每个节点的输出名、类型、形状和源码行号都可查。前向无需 ONNX Runtime、timm 或 V1 的任何网络模块。

351 个初始化张量在 safetensors 读回以及加载至 PyTorch 后均与原文件逐字节相同。依据权重用途，注册为 317 个参数张量（34,296,404 个元素）和 34 个缓冲区（1,567 个元素）。二维匿名 MatMul 权重保持原有的输入维在前、输出维在后。位置张量按可训练参数处理，归一化常量、输出尺度、掩码与索引等按缓冲区处理。这是本项目的训练设置。ONNX 无法还原原训练时的冻结策略、重参数化前的分支、完整损失、数据配方和优化器状态。

## 网络结构

| 节点编号（从 0 开始） | 实现 |
|---|---|
| 0–21 | 更新图像和意图队列，每路取当前及前 4 帧的 YUV 平面。意图按 4 帧取最大值，特征历史按 4 帧抽取。 |
| 22–136 | 双摄组成 24 通道，经归一化、61 个卷积、残差、层缩放、SE 和空间均值等运算得到 512 维视觉特征。4 个阶段的通道为 64、128、256、512，块数为 2、2、6、2。 |
| 137–170 | 拼入新特征。point_policy 产生车道、道路边缘、姿态等输出。共享历史选择最后 9 个时刻，含当前时刻及此前 8 个时刻，间隔 0.2 秒。 |
| 171–205 | off_policy 编码特征、意图、通行方向、动作延迟和位置。每个时刻有 25 组 8 维意图输入。 |
| 206–321 | 4 层因果 Transformer。每层 8 头，每头 64 维，Q、K 独立归一化，注意力缩放 0.125，前馈层中间维度 1024。 |
| 322–355 | 读取最后时刻，生成 plan、lead、lead_prob、desire_state 和动作等，保留尺度变换。 |
| 356–417 | on_policy 独立编码条件，运行另 1 层因果 Transformer。 |
| 418–431 | 对基础动作的前两维编码，生成残差并相加。 |
| 432–439 | 按原顺序拼接 2580 维输出，保留填充，将 512 维视觉特征写入队列。 |

输入 `new_img` 为 uint8 [2,6,128,256]，另有 `desire`、`traffic_convention`、`action_t` 和三个队列。输出含 `outputs` 及三个 `next_state_*`。轨迹的切片是 `917:1907`，前 495 个值为 33×15 均值，另 495 个值为对数标准差。动作切片为 `2062:2066`。全部 15 个切片来自模型元数据，已用 openpilot 的 Parser 复核 384 个窗口的完整轨迹均值。

## 两种数值验证

**逐节点。** 将中间张量追加为内存中 ONNX 副本的输出，关闭图优化。两端输入完全相同。四组输入覆盖第 0 帧、第 132 帧、第 133 帧改变意图、通行方向与延迟，以及合成的非零历史。每种精度核对 4 × 451 个张量，含 Split 的多路输出。检查形状、类型、非有限值位置和符号，因果掩码中的负无穷须完全匹配。CPU 上的 FP32 副本仅用于检查公式，原文件未改动。

| 模式 | 核对张量次数 | 2580 维输出最大相对 L2 | 全部节点最大归一化 RMS |
|---|---:|---:|---:|
| [CPU，两端提升至 FP32](layers_fp32_cpu.csv) | 1,804 | 1.286 × 10⁻⁶ | 7.606 × 10⁻⁶ |
| [GB10，原生 FP16](layers_fp16_cuda.csv) | 1,804 | 0.1235% | 0.7910% |

归一化 RMS 为差值 RMS 除以 max(1, 参照张量 RMS)。[回归检查](../../scripts/check_scarab_v2.py) 的容差是本地复验阈值。FP16 冷启动从节点 27 的 GELU 就有细微差别。转换保留了权重的每一位，两个运行时的浮点计算没有逐位一致。

**连续推理。** 另用未修改、默认优化的官方 ONNX 与 PyTorch CUDA Graph 在相同的 8 段双摄数据上独立运行。每段从空队列开始，按 20 Hz 回放 981 帧。通行方向固定为 [1,0]，延迟固定为 [0.3,0.5] 秒，意图为零。两边各自反馈状态，不互相传递特征。每段另对第 0、132、980 帧检查 PyTorch 普通执行与 CUDA Graph 输出逐值相同。

- 全部 7,848 帧的 2580 维输出合计相对 L2 为 0.0532%。最大单值差为 0.75，位于 lead 切片。不同输出单位各异。图像和意图队列逐帧新写入项一致，特征新写入项最大绝对差为 0.011719。
- 以 [V1 相同划分](../scarab-v1/split.json) 每段第 2 至 49 秒的整秒时刻做评估。将轨迹插值到未来 0.1 至 5.0 秒的 50 个点，ADE 取二维欧氏距离均值，FDE 取最后一个点的距离。窗口彼此重叠。
- 384 个窗口中，V2 对 ONNX 的 5 秒 ADE 中位数为 6.69 毫米，P95 为 25.76 毫米，最大 47.70 毫米。包含冷启动的全部 7,848 帧均值为 9.64 毫米，最大 80.61 毫米。
- GB10 上 V2 单帧 GPU 时间中位数 1.293 ms，P95 为 1.385 ms。每段排除前 132 帧。CUDA Event 只包围已捕获的前向和队列更新，未计入视频解码、图像变换、输入拷贝及输出下载。

| 384 个匹配窗口 | 5 秒 ADE（米） | 5 秒 FDE（米） |
|---|---:|---:|
| Scarab-V2 与官方 ONNX | 0.0090 | 0.0179 |
| Scarab-V2 与定位轨迹 | 1.3542 | 3.2512 |
| 官方 ONNX 与定位轨迹 | 1.3543 | 3.2511 |
| Scarab-V1 与定位轨迹 | 11.5107 | 23.9831 |

V1 从头训练，V2 继承了官方权重，表格无法单独衡量架构对精度的影响。以上只验证本地离线回放，未经闭环、车端预处理逐像素或实车验证。[按输出头和片段的结果](replay.json) · [误差分位数和视频选帧](trajectory_errors.json) · [两套完整输出](streams.npz)

视频从每段选 6 秒，以 5 Hz 展示。按顺序交替选取预测差异较大和转弯较明显的片段。道路投影假设相机高 1.22 米。俯视图两轴等比例，绿色细线覆盖蓝色宽线，左下图单独显示两条预测的距离。选帧不影响统计。

## 训练验证

[全网梯度测试](gradients.json) 在训练片段连续前向后，保留最后 5 帧计算图，用覆盖全部输出头的数值函数检查反向传播。317 个参数张量的梯度范数均非零且有限，梯度成功回传到前 4 帧的视觉特征。该测试不更新参数。

[轨迹微调实验](plan_training.json) 使用原 31 个训练片段，每段取 24 个时刻，合计 744 个样本。只优化节点 328 的最终线性层，监督第 1 至 32 个未来点的 XY 均值，保留节点 353 的尺度变换。固定其余网络，缓存节点 327 的特征。零意图下只需每 4 帧的对应历史，已核对 384 个验证时刻的全部 2580 个值与密集回放完全一致。使用 FP32、Smooth L1、AdamW、学习率 1e-5、批量 8，完成 93 次更新。

训练损失由 1.53147 降至 1.52848。将实验权重保存为 FP16 并重新加载后，验证 ADE 从 1.35416 米升至 1.35523 米。仅轨迹头权重与偏置发生改变，在验证输出中只有 64 个目标列发生变化。**未观察到验证集改善，默认使用原始转换权重。** [实验副本](../../checkpoints/scarab-v2/experiments/plan-xy.safetensors) 单独保存。

## 本机复跑

项目根目录有现成的 GB10 环境、固定数据清单与 V1 缓存。下列命令只读本地数据。重新做全流程会刷新 V2 的生成代码、权重和证据。只核查已有产物时运行最后一条即可。

```bash
./run.sh scripts/build_scarab_v2.py
./run.sh scripts/cache_scarab_v2.py
./run.sh scripts/verify_scarab_v2.py
./run.sh scripts/verify_scarab_v2.py --cuda
./run.sh scripts/replay_scarab_v2.py
./run.sh scripts/grad_scarab_v2.py
./run.sh scripts/train_scarab_v2.py
./run.sh scripts/render_scarab_v2.py
./run.sh scripts/check_scarab_v2.py
```

单独使用 PyTorch 时从项目根目录运行以下示例。每段开始时重新创建输入。需要保留跨帧梯度时移除 inference_mode 并使用 `detach=False`。

```bash
PYTHONPATH=scripts ./run.sh - <<'PY'
import torch
from scarab_v2 import ScarabV2
from segment import Segment

model = ScarabV2().cuda().eval()
inputs = model.inputs()
segment = Segment("00720cf72f7afbf732da6e19233bd272")
with torch.inference_mode():
    for i, pair in segment.frames(5):
        inputs["new_img"].copy_(torch.from_numpy(segment.pack(pair)))
        result = model(**inputs)
        print(i, model.plan(result["outputs"])[0, 16, :2].tolist())
        model.advance(inputs, result)
PY
```
