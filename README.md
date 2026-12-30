# 在 GB10 上复现 openpilot 1.0 的离线推理与训练环境

## Springbok-V3 第二阶段 · 未来驾驶行为与视觉表征

2026-12-30，继续使用 31 段训练和 8 段验证。保留第一阶段车速与动作，增加视觉时序特征、轨迹修正、起步停车等四项行为预测和 1 秒视觉预测。联合版在原有 384 个窗口的 5 秒 ADE 从 2.483 降至 1.815 米，5 段改善、3 段回退。末点横向误差从 2.918 降至 1.356 米。预训练视觉时序特征贡献较大，ConvNeXt 的独立收益尚不稳定。结果只用于离线研究。

[报告与复跑说明](evidence/springbok-v3-stage2/README.md) · [场景与逐段图](evidence/springbok-v3-stage2/overview.png) · [行为评估](evidence/springbok-v3-stage2/evaluation.json) · [单窗测速](evidence/springbok-v3-stage2/single.json) · [推理入口](scripts/infer_future.py)

## Springbok-V3 第一阶段 · 视觉车速估计

2026-12-28，继续使用 31 段训练、8 段验证。按整段五折选定 FastViT 位姿头与 GRU 的组合，冻结旧 Springbok 策略，仅训练运动模块。在相同的 384 个验证窗口上，初速 MAE 从 1.429 降至 0.328 m/s，5 秒 ADE 从 5.215 降至 2.483 米，8 段均改善。直接使用已有 Scarab-V2 的原始视觉位姿头时，初速 MAE 为 0.433 m/s。纯几何版未超过旧模型。当前结果仅适用于这批离线样本。

[训练报告与复跑说明](evidence/springbok-v3/README.md) · [逐段车速曲线](evidence/springbok-v3/overview.png) · [五折记录](evidence/springbok-v3/training.json) · [逐段评估](evidence/springbok-v3/evaluation.json) · [推理代码](scripts/infer_v3.py) · [核验结果](evidence/springbok-v3/checks.json)

## Springbok 可学习帧间匹配与多帧修正

2026-12-21，使用已有 39 段完成 VICReg、帧间匹配、道路几何与未来特征预测联合训练。多帧修正版在 384 个验证窗口的 5 秒 ADE 为 5.215 米，旧运动估计教师为 5.338 米，8 段中各有 4 段更好。屏蔽 ConvNeXt 后的 ADE 为 5.162 米，轨迹收益主要来自多帧运动信息。保留旧模型。

[训练与消融报告](evidence/springbok-match/README.md) · [逐段图](evidence/springbok-match/overview.png) · [多帧权重](checkpoints/springbok-match/history.pt) · [推理代码](scripts/infer_match.py) · [核验记录](evidence/springbok-match/checks.json)

## Springbok 视觉与时序联合训练

2026-12-21，使用已有 31 段训练、8 段验证，让 ConvNeXt-XL、四层 Transformer 和多任务预测头共同训练。采用同样的输出校准方法时，纯视觉 5 秒 ADE 从 14.87 降至 13.43 米，8 段中有 5 段改善。未经校准的联合模型为 15.18 米。前车距离预测仍弱，保留上一版带运动估计的教师作为更好的轨迹基准。

[联合训练报告](evidence/springbok-joint/README.md) · [逐段对照](evidence/springbok-joint/overview.png) · [联合模型](checkpoints/springbok-joint/joint.pt) · [校准模型](checkpoints/springbok-joint/calibrated.pt) · [独立推理](scripts/infer_joint.py) · [核验结果](evidence/springbok-joint/checks.json)

## Springbok 视觉编码器微调

2026-12-21，沿用 31 段训练、8 段验证，完成 ConvNeXt-XL 全参数微调和双摄分区运动修正。冻结编码器做线性预测时，车速误差从 5.697 降至 4.913 m/s。完整教师的 5 秒 ADE 从 5.747 降至 5.338 米，其中保留分区运动修正、单独打开新编码器的收益约为 4.3 厘米。验证片段较少，转向表征未见稳定改善。保留前版教师、Scarab 和世界模型。

[训练与消融报告](evidence/springbok-visual/README.md) · [逐段图](evidence/springbok-visual/overview.png) · [视觉编码器](checkpoints/springbok-visual/encoder-6.pt) · [完整教师](checkpoints/springbok-visual/spatial.pt) · [独立推理](scripts/infer_visual.py) · [复核结果](evidence/springbok-visual/checks.json)

## Springbok 教师模型优化

2026-12-19，在原有 31 段训练、8 段验证的划分上加入双摄运动估计并训练 Springbok 的时序与预测模块。5 秒轨迹平均误差从 14.93 降到 5.75 米，8 段均改善。主要收益来自运动估计，结果仍落后于原始 Scarab-V2。没有替换既有模型或重新蒸馏学生。

[优化报告](evidence/springbok-teacher/README.md) · [逐段车速曲线](evidence/springbok-teacher/overview.png) · [教师权重](checkpoints/springbok-teacher/best.pt) · [独立推理](scripts/infer_teacher.py) · [核验记录](evidence/springbok-teacher/checks.json)

## 4B 续训与两套驾驶策略训练

2026-12-19，使用现有 39 段数据完成小样本实验。对官方 4B 做双向和分块因果续训，跑通 Springbok 与 Scarab 的 TD3、两次蒸馏及完整模型回放。最终模型在 8 段真实视频上的 5 秒 ADE 为 1.309 米，监督对照为 1.299 米。未观察到稳定的额外蒸馏或闭环收益。原始模型保持不变。

[训练报告与复跑方法](evidence/comma-repro/README.md) · [结果图](evidence/comma-repro/overview.png) · [闭环视频](evidence/comma-repro/sim/comparison.mp4) · [最终 Scarab](checkpoints/comma-repro/Scarab-trained.safetensors) · [独立推理](scripts/infer_repro.py)

使用 `./run.sh scripts/reproduce_comma.py --verify` 复核保存的结果，使用 `./run.sh scripts/reproduce_comma.py --plan` 查看复跑步骤。

## 初始环境与基准

2026-12-18 在本机运行。可直接查看 [驾驶轨迹回放](evidence/trajectories.mp4)、[世界模型对照](evidence/world.mp4) 和 [验证结果](evidence/summary.json)。本项目只做离线研究，不连接车辆。

## Springbok 大模型训练复现实验

[训练报告](evidence/springbok/README.md) · [全参数预训练](scripts/train_springbok.py) · [4B 世界模型后训练](scripts/posttrain_springbok.py) · [验证回放](evidence/springbok/posttrain/comparison.mp4)

在本机已有数据上按公开规格训练了 374.9M 参数的驾驶策略。两轮预训练后 5 秒 ADE 为 14.93 米，独立时序微调后为 14.68 米。小样本 TD3 对照未观察到改善。该实验没有使用官方 Springbok 权重。

## Scarab-V2 逐节点复现

[复现报告](evidence/scarab-v2/README.md) · [原生 PyTorch](scripts/scarab_v2/graph.py) · [权重](checkpoints/scarab-v2/Scarab-V2.safetensors) · [轨迹对照视频](evidence/scarab-v2/replay.mp4)

依据 openpilot 1.0 的部署 ONNX 还原全部 440 个节点和 351 个初始化张量。GB10 双摄独立回放 7,848 帧，384 个匹配窗口中，两套模型未来 5 秒预测的平均平面距离为 9.0 毫米。默认 V2 保留官方权重，轨迹微调实验单独保存。

## 驾驶模型

使用 [openpilot v1.0](https://github.com/commaai/openpilot/tree/v1.0/openpilot/selfdrive/modeld) 的 driving_supercombo.onnx，提交 8773a6b3f7a92479638e2e97829a10d067f61e27。完整 ONNX 位于 models，源码目录中的同名文件为 Git LFS 指针。使用 openpilot 的 Parser、时间点定义和 ONNX 内嵌切片。每帧更新 state_img_q、state_desire_q、state_feat_q。输入由 PyAV 解码，用 OpenCV 对原始 YUV 平面做透视变换，按双摄 2 × 6 × 128 × 256 排列。这是独立离线实现，未逐像素对照车端 tinygrad 预处理。

| comma5k 片段前缀 | 样本 | 平均 ONNX 耗时 | P95 | 整体回放 | 前 5 秒内平均平面位置误差 |
|---|---:|---:|---:|---:|---:|
| 2333e255 | 960 帧 | 3.074 ms | 3.632 ms | 69.07 FPS | 0.789 m |
| 0015e2f9 | 960 帧 | 3.078 ms | 3.793 ms | 43.27 FPS | 1.376 m |

- 每段取前 48 秒，20 Hz。ONNX 计时包含主机输入、输出和队列张量传输，排除前 132 帧。单段首次调用约 2.1–2.4 秒。整体速度包含首次调用、双摄解码、标定、预处理、模型和参考轨迹计算，排除会话创建和视频渲染。节点分析为 438 个 CUDA 节点和 1 个 CPU ReduceMax。
- 使用离线 rpy 和对应相机内参。固定 traffic_convention=[1,0]、action_t=[0.3,0.5] 秒、无变道请求。未逐帧恢复车辆控制延时和驾驶意图。定位轨迹来自 localizer.safetensors，把 ECEF 位置插值到未来 10 秒的 33 个非均匀时间点，再转入当前标定车身坐标系。误差取 t≤5 秒各点的二维欧氏距离等权平均，包含 t=0，不等同于官方公开基准。
- 绿线为模型，黄色为离线定位，色带只增强可见度。前视图投影假定相机高 1.22 米，无物体遮挡建模。右图只显示前方约 100 米并横向放大。两段视频各跳过最初 7 秒，合计 82 秒。模型输入为双摄，叠图采用窄视角。
- evidence/drive 和 drive2 的 plans.npz 保存完整 plan、reference、action、times、speed、ts、latency_ms。另取第一段前 160 帧重新初始化推理，轨迹和动作的最大绝对差均为 0。两个片段不能代表整体驾驶能力。

## 4B 世界模型

使用 [worldmodel-4B](https://huggingface.co/commaai/worldmodel-4B) 和 [双摄 VAE](https://huggingface.co/commaai/vit-ae-2x-f8c32)。参考 [openpilot.distill](https://github.com/YassineYousfi/openpilot.distill/tree/e53db05a0c78d2a75c9f3e66af988d2a0eca941e/rl) 的服务和上下文拼接，本机直接调用模型。模型保留 112 个 Float8Tensor 与 112 个 NVFP4Tensor 参数，56 个 block 使用 FLEX 和原包 compile_for_inference。BF16 VAE，输入为 128 × 256 × 6。首次冷启动加载约 7.35 秒，首次生成含编译约 57.01 秒，见 evidence/wm-cold。

| 步数 | 每对画面均值 | P95 | 双摄帧对/秒 | 生成 1 秒仿真画面所需时间 |
|---:|---:|---:|---:|---:|
| 30 | 1.316 s | 1.351 s | 0.76 | 6.58 s |
| 15 | 0.751 s | 0.766 s | 1.33 | 3.75 s |
| 5 | 0.347 s | 0.359 s | 2.88 | 1.74 s |

同一段 2333e255，每档固定随机种子 123，batch 1、CFG 2、线性采样。50 对真实画面按 5 Hz 采样，9 对历史加 5 对未来参考帧作为条件，中间 36 对逐帧生成并滚动回填。以真实记录的相对位移和角速度近似每步运动请求。这个实验验证带未来条件的生成和计划预测，尚未把驾驶策略接入仿真闭环。不同采样步数的画质和 RL 效果未做正式评测。

每档排除最初两帧后统计 34 帧。同步计时覆盖每次模型预填、扩散采样、计划拷回和 VAE 解码到 CPU，不计视频读取、预编码、组装输入和可视化。30 步中约 1.310 秒用于主模型和计划，解码约 6 ms。峰值约 3.96 GiB 仅指 PyTorch CUDA 分配器统计，不含主机副本、编译器或系统占用。机器上还有其他进程。视频以仿真时间 5 FPS 播放，实际生成速度见表。逐帧记录位于 evidence/wm-compiled-*/benchmark.json，timings_s 每行依次是主模型、解码、合计。outputs.npz 包含双摄生成、参考和 33 × 15 计划。

## 训练验证和限制

Ubuntu 24.04 aarch64、GB10 SM 12.1、驱动 580.159.03、CUDA 13.0、Python 3.12.3、PyTorch 2.12.1+cu130、torchao 0.17.0、ONNX Runtime GPU 1.25.0。使用独立 .venv 和原有 CUDA，不需要 Docker。为复用兼容的本地 ARM64 软件包，本机 PyTorch 与参考项目的 2.13.0 不同。uv pip check 提示 nvidia-cusparselt-cu13 0.8.1 平台不匹配，wheel 内部标签为 manylinux2014_sbsa，实际 so 经 file 确认为 aarch64，已验证能动态加载。未单独测试稀疏矩阵计算。部分 ONNX Runtime 启动日志提示缺少 DRM vendor 文件，实际执行提供器已由 profiling 验证。

scripts/train_smoke.py 使用真实双摄帧和定位标签，随机初始化 FastViT-T12、512 维投影、4 层 8 头因果 Transformer 和简化的 33 点平面轨迹头。4 个固定样本，每个使用 10 个 5 Hz 时刻的双帧输入。归一化平面坐标的 Smooth L1 在 10 次 BF16 混合精度 AdamW 更新中从 0.2848 降至 0.01325。该实验只验证训练链路，无验证集和正式训练权重，未训练完整 Scarab 或 Springbok。

## 在本机复跑

从项目根目录执行。已有环境只需先校验资源。全量复跑会更新同名 evidence 文件。

```bash
./scripts/prepare.sh --assets-only
./run.sh scripts/check.py
./run.sh scripts/train_smoke.py
./run.sh scripts/drive.py
./run.sh scripts/drive.py --segment 0015e2f94f91f4ea43daf124f05fe861 --out drive2
./run.sh scripts/drive.py --frames 160 --out repeat
./run.sh scripts/render.py
for steps in 30 15 5; do ./run.sh scripts/world.py --steps "$steps"; done
./run.sh scripts/render.py world
./run.sh scripts/verify.py
```

若需重建，先运行 ./scripts/prepare.sh。依赖本机 ~/spark_env/ 下的特定 ONNX Runtime ARM64 wheel、uv、CUDA 13、FFmpeg（libx264）、Noto Sans CJK 和 Git。脚本使用 requirements-gb10.txt 与固定版本下载地址。已验证现有环境和校验模式，未在第二台空白主机重装。仅加载可信的官方 TorchPackage 和导出权重。参考项目源码在 third_party/distill，只作对照，不是运行依赖。

[comma5k](https://huggingface.co/datasets/commaai/comma5k) 使用 comma-av-dataset 许可，使用与分发请核对其条款。这里只用了两个公开片段，未下载全量训练集。模型与数据校验记录分别位于 evidence/models.sha256 和 evidence/data.sha256。

## 读取本地 comma5k 快照

2026-12-19 增加只读缓存接入。Segment 优先读取项目 data 里的完整片段，否则直接读取 HF_HUB_CACHE 下版本 aeb406feb114e2e230e3e4caab3ac635e04e3fee 的快照。默认缓存根目录为 ~/.cache/huggingface/hub。单段的双摄 HEVC、frame_info 和 localizer 均取自同一来源。

```bash
./run.sh scripts/audit_cache.py --hash
./run.sh scripts/drive.py --segment 001fe1e53f1d0bb6652b01e10fe33513 --frames 160 --provider CPU --out cache-test
```

清点脚本读取 evidence/comma5k-revision.json 里的固定版本官方文件清单。默认检查核心文件、双摄时差、帧间隔、首帧双路解码与打包，并抽查三处未来 10 秒轨迹。加 --hash 会通读本地快照中每个已有片段文件，比对 SHA-256 和缓存 blob 名。结果见 [清点报告](evidence/comma5k-cache.json) 和 [通过初筛的片段](evidence/comma5k-ready.txt)。初筛不保证整段都能解码，也不评估驾驶质量。补充缓存后重新运行即可刷新清单。

## 2026-12-19 首版监督训练

[训练报告](evidence/scarab-v1/README.md) · [误差图](evidence/scarab-v1/summary.png) · [轨迹对比视频](evidence/scarab-v1/comparison.mp4) · [最佳权重](checkpoints/scarab-v1/best.pt)

仅使用固定清单中的 39 个本地片段，执行了 5 轮训练和独立进程复验。5 秒平均位移误差为 11.51 米，同窗口官方 ONNX 为 1.35 米。本实验验证小数据训练流程，未达到官方效果。
