# PL 与 GPU 性能、功耗比较方法

> 2026-11-28 状态：本页转为历史跨平台方法与辅助记录。当前论文硬件主对照采用同模型 PL 初始/优化映射的资源、周期、误差消融，见 [论文定位](PL_HARDWARE_METHOD_AND_RESULTS.md) 与 [内部对照表](THESIS_HARDWARE_RESULTS.md)。下文 2026-11-20 的 GTX 1650、功耗和板级测试安排不再作为当前执行要求或验收门槛；若将来另做跨平台实验，再采用本页的测量边界。

当前执行口径（2026-11-20）：先完成 ConvIco、Temporal/LN、MABA 的节点结果，再做
PL 子链。以精度和实时要求为约束，同时评估时延、资源与每次推理能耗；GTX 1650
是计划中的边缘 GPU 主对照，但当前服务器只有 RTX 6000，尚无 GTX 1650 实测。
时延收益与能效收益分别验收，两者均需要数据支持。

本轮可复核结果见 [PL 节点与功耗假设扫描](feature_maba/accelerator/artifacts/pl_energy_assessment_20261120/RESULTS.md)。
11/20 corrected O1 hierarchy 的三档 vectorless 功率估计为 3.675/3.688/3.712 W；对应 DCP SHA-256 `bae2782174f5f386e569d65b7535dd9f21db08e6941a989d123d51075dfd4f66`。这是综合后、外露 IO 的片上估计，未包含实际 PS/DDR/板级电源，尚无真实 workload SAIF 与实现后时钟树，不能当成上板功耗或真实推理功耗范围。旧 DCP 扫描 `3.684/3.697/3.721 W` 已移入 stale archive，不代表 corrected O1。

## 先回答 MHz 与功耗

FPGA 和 GPU 的主频可以不同。不能直接比较 cycle count；需要把每个平台各自的
执行周期乘以该平台**实际实现频率**，得到同一工作负载的时间：

```
latency = cycles / achieved_clock_frequency
throughput = completed_work / elapsed_time
```

所以“频率不同”本身不使延迟比较失效；把 200 MHz 的 FPGA cycles 和 GHz GPU
cycles 横向比较才无效。FPGA 必须用实现后的时钟，而不是 HLS 的目标时钟或
estimated clock。当前 ZU7EV P2 hierarchy 还存在 hold violations，尚无
placement/routing 后的 Fmax；其 5 ns/200 MHz 周期换算只是 HLS/综合级估计。

功耗与速度是不同指标。若主张低功耗部署，应同时报告 workload latency/throughput
和 energy/inference：

```
energy_per_inference = integral(power(t), t_start, t_end)
average_power = energy_per_inference / elapsed_time
energy_delay_product = energy_per_inference * latency
speedup = latency_GPU / latency_FPGA
energy_efficiency_ratio = energy_GPU / energy_FPGA
```

只比较瓦数不能说明哪个平台更快或完成一个请求花费更少能量；只比较时间也不能
证明 FPGA 更节能。电源边界必须说明是 FPGA PL rail、FPGA board、GPU die/board，
还是包括 PS/DDR 的整机。GPU TDP 和 FPGA 数据手册典型功耗不能代替运行期间的
测量。没有板卡与功率轨迹时，上板功耗仍标为“未测”；工具功率估计另列为假设分析，
不计算或宣称已实测的 GOPS/W、Joule/inference 或 GPU 能效收益。

## 论文做法

1. [Comparing Energy Efficiency of CPU, GPU and FPGA Implementations for Vision Kernels](https://arxiv.org/abs/1906.11879)
   在 ZCU102 和 Jetson TX2 实机上跑视觉 kernel/pipeline，处理 1000 帧，测时间/
   frame、frame rate 和能量/frame，并用 EDP 同时反映时间与能量。GPU 各电源轨
   通过 Jetson 脚本采样，ZCU102 通过 system controller/独立控制器读板上电源数据。
   它对 kernel 测 dynamic power，对完整 pipeline 报 total power；输入均为
   1080p gray-scale。这个方法说明功率边界应随比较对象明确，而不是把两种功率
   数字混用。

2. [A GPU-Outperforming FPGA Accelerator Architecture for Binary Convolutional Neural Networks](https://arxiv.org/abs/1702.06392)
   使用 Virtex-7 实现并报告 90 MHz 实现频率、FPS、资源和实现后功耗/能效；GPU
   是 Titan X，同时区分 batch 16 的 online 请求和 batch 512 的大批量吞吐，并含
   GPU XNOR 优化版本。论文的主比较是 throughput 与 energy efficiency，不是 MHz
   或周期数。这也说明 GPU baseline 应反映相同算法精度/优化程度及请求 batch。

3. [LightMamba: Efficient Large Language Model Inference on FPGA with Quantization and Hardware Co-design](https://arxiv.org/abs/2502.15260)
   以 RTX 2070/4090 为 GPU 对照。VCK190 吞吐在板上通过 PYNQ 测量，功耗用 Xilinx
   BEAM，GPU 功耗经 NVIDIA System Management Interface；U280 的 throughput 则使用
   经 HLS emulation 验证的 cycle-accurate simulator。论文的 U280 模拟吞吐与
   VCK190 实测能效是不同证据，不能相互拼接成一个板上实测点。

4. [FlightLLM: Efficient Large Language Model Inference with a Complete Mapping Flow on FPGAs](https://arxiv.org/abs/2401.03868)
   用 Alveo U280/VHK158 对照 V100S/A100，固定 batch=1，报告端到端 latency 和
   decode throughput；U280 实现频率由实现报告给出为 225 MHz，FPGA 功率用
   `xbutil` 采样，GPU 功率用 `nvprof`。这与“节点算子延迟”和“端到端请求延迟”
   是两张不同的结果表相吻合。

上述论文的算法、板卡、电源边界各不相同，因此这里只借用报告口径，不把其倍率
作为 IFAN-Edge 的预期结果。

## 本轮已落实的执行工具

在工程目录 `hls_src/HLS/stage1_ifan_c8_r2` 下执行。目标 GTX 1650 主机需有
同一 checkpoint、导出 fixture 和 PyTorch CUDA 环境；脚本直接调用已安装驱动的
NVML，无需另装 Python 功率采样库。

```bash
python feature_maba/accelerator/benchmark_gpu_energy.py \
  --require-gtx1650 --nodes convico temporal_norm maba \
  --boundary h2d_d2h --warmup 10 --repeats 30 \
  --duration-s 10 --idle-s 2 --interval-s 0.05 \
  --output /path/to/results/gtx1650_nodes_energy_with_io.json
```

`--boundary device` 单独测驻留GPU输入、驻留GPU输出；`--nodes r1_block pl` 测
fusion0整块或完整R1+MABA子链。每次完整workload为三段独立录音、227帧；GPU每段
连续前向，PL则按39窗执行，报告明确保留此调度差别。这里不是六帧请求的GPU流式基线。

脚本完成节点golden核验、10次warmup、30次同步计时，再连续重复同一workload
至少10秒采能量；每个节点测量前先等待2秒再记录2秒空闲功率。NVML优先采用累计
能量计差值，功率轨迹按时间积分作为辅助；没有能量计时用功率积分。保留原始轨迹、
样本间隔、平均功率、采样峰值、J/227帧、J/frame、EDP与idle-subtracted结果。
主表使用含空闲基线的总能量，扣空闲能量只作辅助。

短算子不能靠一次瞬时功率读数计能耗，50ms查询间隔也不代表传感器每50ms刷新。
脚本按CUDA实际PCI地址绑定NVML设备，并检查其它compute进程；采样期间检测到
外部compute负载或遥测错误会将能耗结果标为无效。图形负载和未被传感器捕获的
后台活动仍需现场控制。目标卡若不支持功率读取，输出not_supported，需接外部
功率计；禁止用75W等TDP数字填补。服务器RTX6000先用于采样链路功能自检，
随后应用户要求完成了节点与PL子链30次计时、20秒重复负载的重测。
PL子链中位时延21.395ms；功率积分与累计能量计偏差约20%，所以当前RTX6000
能量仍为待校验诊断值，原始记录见[重测归档](feature_maba/accelerator/artifacts/rtx6000_nodes_pl_energy_20261120/RESULTS.md)。

PL现阶段可复跑综合后功率扫描，不必重新综合：

```bash
source /mnt/disk2/cmm/IFAN_Edge_outputs/amd_install/vitis/2024.2/settings64.sh
vivado -mode batch -source r1_block/report_pl_power.tcl -tclargs \
  /path/to/integrated_synth.dcp /path/to/power_reports
python feature_maba/accelerator/analyze_pl_energy.py \
  --power-dir /path/to/power_reports \
  --output-dir /path/to/assessment
```

分析脚本直接读取归档CSynth XML与report_power报告，记录SHA256，不手填资源。
集成资源只取集成utilization报告；不会把节点资源相加。5ns周期拼接仍不是整合
RTL事务测量；功率扫描更不是实际调度的能量计量。

同边界下，节能至少1.2倍的条件为 `P_PL_avg <= E_GPU/(1.2*T_PL)`。
例如假设GPU为40W、50ms，则2J；若采用当前修正版O1预算1.382秒，需平均功率约1.207W
才能节能1.2倍。这仅是代数例子，不能写成GTX1650估计。当前corrected O1 的 3.675–3.712 W 片上估计
与GPU板卡功率边界不同，不能直接代入该不等式得出比较结果。

当前修正版O1周期预算中Temporal/LN占60.65%、ConvIco占32.77%、MABA占6.58%。该周期份额尚未包含集成事务气泡。下一优化
对象应优先是Temporal/LN的MAC周期、数据复用和流水衔接；之后以RTL事务复核。
低瓦数不能补偿任意大的执行时间，节能目标也要求继续压缩周期。

## IFAN-Edge 应报告的两张表

### 延迟与吞吐表

同一 B0 checkpoint、同一 task1/task3/task5 特征和输出，依次测：

- ConvIco、Temporal/LN、MABA 三个 node-only boundary；
- R1 fusion0 整块；
- 后续 PL 完整边界。

每个 node 同时报告输出误差、input/output shape、batch/窗口、GPU kernel-only、
host-to-device / device-to-host 包含与否、FPGA cycles、实际 FPGA clock、资源配置、
吞吐和单请求 latency。FPGA/GPU speedup 用同一边界 latency 的比值。GPU 每次正式
测量前需记录外部负载并在空闲条件下重复；GPU 优化 baseline 需使用部署时确实会
采用的 kernel/precision。

当前 RTX 6000 运行期间利用率从 0% 升至 41%，且另一个训练进程占用显存；该轮
节点时间保留为诊断数据，**比值作废**。GTX 1650 尚无实测，不能写成 GTX 1650
性能结论。

### 功耗与能耗表

必须有实际 ZU7EV/Zynq 板卡后再补：

- 测量 FPGA PL rail 动态功耗及 board total power，写明是否包含 PS、DDR 和 IO；
- GPU 读取实时 board power，并以同一输入/输出边界同步计时；
- 每次都执行完整 workload、多次重复，测量 idle baseline 与 inference interval；
- 报平均功率、峰值功率、J/227-frame recording、J/frame 和 EDP；
- 在精度误差门限内比较；分别列 node-only 与系统 boundary，不把 PL rail 与 GPU board power 直接比。

若只能获取 Vivado/Xilinx power estimator，应标为基于切换率假设的估算，与实测
GPU power 分开；无 switching activity 或未含 PS/DDR 时，不作为整机能效结论。

## 当前数据该如何读

当前可复核的硬件结果是 PL 内部设计对比：ConvIco P2 相对原 ConvIco 的 HLS
周期约改善 4.01×，corrected Temporal/LN O1 folded 显著降资源但 HLS cycles 增加约 87.6%，MABA
增加 lane 的周期收益约 1.15×。这些是硬件映射版本之间的结果。

单节点 RTX 6000 记录受到并发训练影响；HLS cycles 使用 200 MHz 目标周期折算，
且 P2 integrated hierarchy 没有 placement/routing timing。两者均不可用于最终
GPU speedup 或 energy efficiency 声明。2026-11-28 起，后续工作按 PL 内部消融与
仿真验证收尾，不再以补 GPU/板级测量决定硬件章节是否成立。若将来另行报告跨平台
速度或能效，仍须补齐同边界、同工作负载的有效数据。
