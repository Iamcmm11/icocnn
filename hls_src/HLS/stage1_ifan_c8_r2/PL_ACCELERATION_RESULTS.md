# ZU7EV PL 加速收敛：本轮实现与量测

> 2026-11-28 论文定位更新：本页保留11/19–11/20实验及旧执行安排。当前主评价采用PL内部正确初始映射与优化映射的资源/周期/误差对照，见[内部消融表](THESIS_HARDWARE_RESULTS.md)。11/28新增几何索引、MABA驻留格式和O2双窗RTL结果见[补充实验归档](feature_maba/accelerator/artifacts/thesis_supplement_20261128/RESULTS.md)；本页下文的旧GPU超越、PS shell和上板安排不再作为当前验收条件。

> 2026-11-20 主线说明：完整 PL 算子映射、数学依据、ZU7EV hierarchy 结果及尚未闭合项集中见 [PL 硬件链路与方法论](PL_HARDWARE_METHOD_AND_RESULTS.md)。本页保留本轮实现/量测日志；其中旧 GPU 争用样本为历史诊断。更新 RTX 6000 子链重测和能量传感器限制见 [RTX6000 遥测记录](feature_maba/accelerator/artifacts/rtx6000_nodes_pl_energy_20261120/RESULTS.md)。


按用户要求，当前先检查节点边界：见
[PL 单节点 GPU/周期比较](PL_NODE_BENCHMARK_RESULTS.md) 与可复跑脚本
[\`benchmark_gpu_nodes.py\`](feature_maba/accelerator/benchmark_gpu_nodes.py)。
单模块 ConvIco 内部确实约 4x 周期优化，但在现有估算下尚未超过 GPU；RTX 6000
采样受争用影响，GTX 1650 正式基线仍待实机。

> 2026-11-20 Temporal 源码核验：full T=6 regression 发现 accumulator 曾跨帧保留；已修正为每个有效帧初始化。修正版 O1 五 block×四窗 CSim 和 fusion0 双窗 RTL pass，HLS 为 859,549 cycles/window；RTL latency min/avg/max 为 863,902/867,785/871,668。O2 CSim/CSynth 为 592,669 cycles/window，RTL待测。11/19 的 823,069/1.346s 是旧 Temporal v1 历史数据。11/20 已用 P2 ConvIco + corrected O1 + MABA4 重新打包并完成 hierarchy synthesis，但 multi-IP RTL co-sim 尚未完成。详见 [Temporal O1 回归](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/folded_afterfix_20261120/RESULTS.md)、[corrected O1 hierarchy](feature_maba/accelerator/artifacts/integrated_zu7ev_p2_temporal_o1_synth_20261120/RESULTS.md) 与 [完整链路方法/证据](PL_HARDWARE_METHOD_AND_RESULTS.md)。

日期：2026-11-19。冻结模型和权重为 PHAT-only B0，checkpoint SHA-256
00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13。候选器件
为 xczu7ev-ffvc1156-2-e，5 ns；ZU9EG 暂作容量备选。此轮只优化和验证 PL
算子入口及其缓冲连接，没有改网络结构、权重或数值格式。

## 结论

ConvIco 的窗口级权重预载与七邻域 tap 映射已完成两档综合和 RTL co-simulation。
相同 18/4 输入、20/4 权重和 24/8 激活配置下，OC 并行度 1 的单窗 RTL
事务从既有 2,349,858 周期降至 805,620，并行度 2 降到 467,660。两档的
5 ns HLS 估计时钟均为 3.650 ns，两个连续窗口均通过 RTL co-sim；最大 ConvIco
节点误差 1.62601e-4。P2 已替换进 feature-BRAM hierarchy 并通过综合，资源为
133,530 LUT / 111,303 FF / 366 DSP / 175 BRAM tiles；hold 未闭合，且集成
RTL/GPU 测量仍未完成。**这不是端到端加速结论。**

相对于同一接口的原 ConvIco RTL 两窗事务（2,349,858 cycles/window），P1
缩短 65.7%（2.92× 单模块事务加速），P2 缩短 80.1%（5.02×）。这只代表
ConvIco IP 本身；整链周期估算仍为秒级。

## ConvIco 候选数据

| 配置 | HLS latency/window | RTL co-sim latency/window | LUT / FF / DSP / BRAM18K | 时钟估计 | RTL 对齐 |
|---|---:|---:|---|---:|---:|
| 原 ConvIco IP，P1 | 1,864,720 | 2,349,858 | 81,403 / 33,763 / 86 / 84 | 3.650 ns | two-window pass |
| 窗口级预载，P1 | 812,193 | 805,620 | 80,124 / 31,670 / 82 / 89 | 3.650 ns | two-window pass |
| 窗口级预载，P2 | 464,457 | 467,660 | 98,826 / 45,626 / 96 / 114 | 3.650 ns | two-window pass |

片上 BRAM ZU7EV BD 综合使用 112,010 LUT、83,854 FF、356 DSP、170.5 BRAM
tiles。逻辑、FF、DSP、BRAM 分别占 48.62%、18.20%、20.60%、54.65%，低于
80%；导出 wrapper IOB 为 530/360 (147.22%)，因为 PS-facing AXI 仍被导出为
top-level 接口。5 ns setup WNS 为 +1.309 ns，hold WHS 为 -0.269 ns（14,142
failing endpoints），时序未闭合。此为 synthesis report，不含 PS shell、
placement/routing、板级 timing 或 integrated RTL co-sim。

11/18 基础 BD 使用基础 ConvIco 包；11/19 P2 hierarchy 使用 P2 + Temporal v1。11/20 已用 P2 + corrected Temporal O1 + MABA4 重建相同 feature-BRAM hierarchy 并通过 Vivado synthesis。最新同一 hierarchy 资源为 133,521 LUT (57.95%)、111,284 FF (24.15%)、366 DSP (21.18%)、175 BRAM tiles (56.09%)，四类 PL 资源均低于 80%；setup WNS +1.309 ns，hold WHS -0.269 ns，14,713 endpoints 失败，IOB 530/360。11/19 旧版报告只作历史对照；当前报告见 [corrected hierarchy](feature_maba/accelerator/artifacts/integrated_zu7ev_p2_temporal_o1_synth_20261120/RESULTS.md)。

以上均为单独 ConvIco IP 数字，不能跨 IP 相加成整机资源。旧版 HLS worst latency
与 RTL 事务 latency 口径不同，应分别在列内比较。P1/P2 使用相同 Task 1
fusion0 权重、两段连续六帧输入、固定 20/4 weight 和 18/4 input。P2 相对 P1
增加约 23.3% LUT、28.1% BRAM18K，并使该模块 HLS latency 再降 42.8%。P2 对 Task 1
五个 block × 四个窗口的 20 次 CSim 均通过，最大节点误差 2.74226e-4；P1/P2
独立 RTL co-sim 仍只覆盖 fusion0 连续两个窗口。

## 独立 IP 周期拼接预算（11/19 Temporal v1 archived snapshot）

继续用已测 standalone IP 的 HLS worst-case latency 拼接 39 个六帧窗口：

```
T = 39 × 5 ns × (5 × (ConvIco + Temporal/LN) + MABA)
```

| 方案 | Conv cycles | Temporal/LN cycles | MABA cycles | 39 窗 @ 200 MHz 目标时钟折算 |
|---|---:|---:|---:|---:|
| 原 Conv P1 | 1,864,720 | 823,069 | 466,408 | 2.712 s |
| 缓存 Conv P1 | 812,193 | 823,069 | 466,408 | 1.685 s |
| 缓存 Conv P2 + folded Temporal v1 (11/19 archive) | 464,457 | 823,069 | 466,408 | 1.346 s |

估算假设 5 个 block 串行执行、所有块都跑完整六帧、时钟为 200 MHz；短尾窗口、
DDR/AXI 争用、AXI-Lite/命令开销、PS 前后处理、MABA 与 Conv 的调度气泡均未建模。
所以它仅是**独立 IP 周期拼接预测**，不是 achieved-clock、层次 BD 事务测量或
FPGA 实测。它与既有 RTX 6000 52.423 ms 全软件结果的节点边界、有效时钟和搬运
口径未闭合，不能据此计算 FPGA/GPU speedup。GTX 1650 尚未安装在当前服务器。

Corrected O1 source uses 859,549 Temporal cycles and gives a separate standalone IP cycle budget of **1.3819 s/227 frames**. Corrected O2 is 592,669 cycles/window, about **1.1216 s** when spliced, but this candidate has no RTL co-simulation. Neither subtotal is an integrated transaction. The current O1 hierarchy resources/power are archived at [corrected hierarchy](feature_maba/accelerator/artifacts/integrated_zu7ev_p2_temporal_o1_synth_20261120/RESULTS.md); the original 1.346 s row above is specifically the v1 snapshot.

## 数据流改动

r1_block/build_integrated.tcl 增加可选 bram 模式：Conv 输入/输出、Temporal
输入/输出和 MABA 输入 feature masters 通过 feature SmartConnect 连接至单口
AXI BRAM controller；PS 由外部 `S_AXI_FEATURE` 写入 feature scratch。256 KiB
地址 aperture 中每个六帧 FP32 feature 窗口占 46,080 bytes，预留了多个 64 KiB
地址槽。Conv/Temporal/MABA 还保留 DDR-facing parameter/output masters。
层间 A/B 地址切换是候选调度，PS descriptor runtime 尚未实现；generic AXI
sequencer 只执行外部提交的寄存器写/轮询命令。设计目标是避免中间 feature
往返 DDR，但单口 BRAM 与 SmartConnect 会仲裁读写，尚未运行多 IP RTL 事务测量
损耗。BD 已通过综合流程，但 hold 未通过，且 IOB 数字只针对导出 wrapper。

ConvIco 本轮用 IFAN_R1_CACHE_CONV_WEIGHT 将每窗口的卷积权重先量化并装入
片上缓存，然后对旋转方向/输入取向/tap 直接寻址。权重通过现有 DDR AXI 参数
端口在**每次窗口调用**重新载入；尚未跨窗口常驻，也没有改 ConvIco HLS 顶层接口。
不要将其描述成“只在录音 reset 时加载”。

## 可复现与待闭合项

先 source Vitis 2024.2 环境，再运行：

```bash
r1_block/run_zynq_conv_sweep.sh /mnt/disk2/cmm/IFAN_Edge_outputs/ifan_conv_weight_cache_sweep
```

该脚本对 P1、P2 执行 CSim、CSynth 和两窗 RTL co-sim。主要结果留存在外置数据盘
/mnt/disk2/cmm/IFAN_Edge_outputs/pl_accel_tG5DnS/，对应项目源码和配置以仓库当前
版本为准。GTX 基准应在 GTX 1650 主机上分别跑同一 workload 的 PL 边界与完整
模型边界：

```bash
python feature_maba/accelerator/benchmark_gpu_b0.py --require-gtx1650 --boundary pl \\
  --output gpu_gtx1650_pl_227.json
python feature_maba/accelerator/benchmark_gpu_b0.py --require-gtx1650 --boundary full \\
  --output gpu_gtx1650_full_227.json
```

benchmark 固定 task1/task3/task5 共 227 帧、39 窗、冻结权重，warmup 10 次、
重复 30 次，整组三段重复计时，含同步 H2D、推理、D2H。当前服务器只枚举
Quadro RTX 6000；脚本的 --require-gtx1650 会拒绝其他卡，故本轮没有伪造
GTX 1650 成绩。

后续门槛是：将 wrapper 嵌入目标 Zynq PS/DDR interconnect，检查内存映射与
AXI-Lite 命令调度，修复 hold 并做至少两窗口的多 IP RTL 事务。只有
随后拿到目标 GTX 1650 实测、相同节点边界和 FPGA 实现后频率，才能计算 latency
speedup。功耗/能效需另外得到同边界板级功率轨迹；详见
[PL/GPU 比较方法](PL_GPU_COMPARISON_METHOD.md)。
