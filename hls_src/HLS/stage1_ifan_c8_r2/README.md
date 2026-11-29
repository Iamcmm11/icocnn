# IFAN_C8_R2 Stage-1 分区 HLS 工程

2026-11-28 论文定位：硬件部分以服务模型 FPGA 部署的 HLS/RTL 映射优化为目标，主对照为同模型、同器件的初始/优化实现资源、周期与数值误差，不以 PS、上板或超过 GPU 为验收条件。已补ConvIco几何/缓存/并行四级消融、MABA同算术驻留格式对照及Temporal O2双窗RTL，见[本轮实验](feature_maba/accelerator/artifacts/thesis_supplement_20261128/RESULTS.md)与[论文硬件结果](THESIS_HARDWARE_RESULTS.md)。下文PS/PL分区和GPU记录保留原有接口背景及历史状态；集成hierarchy仍为2026-11-20快照。

本目录保留 IFAN-Edge 的整网 C 参考、已有 ConvIco 专用映射和独立 HLS IP。当前已验证的最小独立接入边界是 PS CNN → PL MABA → PS readout；论文硬件主架构则以共享 R1 算子链与 MABA 都进入 PL 为候选，并有 227 帧 split-chain CSim 与层次综合证据，整链 RTL/板级闭合仍待完成，见 [PL 硬件链路与方法论](PL_HARDWARE_METHOD_AND_RESULTS.md)。

```text
PS: PHAT 特征准备 -> R2 learned frontend -> PoolIco -> 4x fusion + final R1 blocks
                                      -> [C8,R6,chart5,H2,W4] MABA input
PL: MABA window IP (stateful, fixed-point candidate)
PS: channel readout -> region max -> CleanVertices -> SoftArgMax -> DOA
```

R2 前端暂留 PS。共享 R1 引擎是主干硬件研究候选，不能仅凭 FP32 诊断 top 的资源否定已有 layer2-5 定点路线；完整 PS/PL 边界、数据布局、状态语义和贡献依据见 [`ZYNQ_PS_PL_BOUNDARY.md`](ZYNQ_PS_PL_BOUNDARY.md)。

论文图：[系统级 PL 数据通路](ifan_edge_pl_system_architecture.svg) · [算子内部数据通路](ifan_edge_pl_operator_datapath.svg)。

## 目录边界

| 目录 | 定位 |
|---|---|
| `frontend_dual_feature/` | PHAT/LMS 双特征 R2 前端 IP；当前 Zynq 切分归 PS，不作为默认 PL 综合目标 |
| `full_stage1_legacy/` | 整链功能参考、golden 对齐和历史对比；不作为综合 top |
| `feature_maba/accelerator/` | 独立 MABA window PL 候选，提供状态、卷积历史、reset 和 valid-frame 接口 |
| `r1_block/` | 单个可复用 R1 block 与 ConvIco / Temporal+LayerNorm 拆分 IP、PS/PL AXI sequencer 和层次化 BD；拆分链 CSim、ZU7EV BD synthesis 已通过，集成 timing/RTL co-sim 尚未闭合 |
| `post_maba/` | channel readout、region max、CleanVertices、SoftArgMax；当前归 PS |
| `optimize/` | 阶段记录和执行计划 |

## 当前硬件判断

`layer2-5` 是 baseline 中反复出现的 R1 ConvIco 硬件线，覆盖 `R1, H=2, W=4, Rin=Rout=6`。C8_R2 的 4 个 fusion block 和 final block 使用同型 ConvIco。早期含中间 AXI 输出的 R1 诊断 top 报告为 111,706 LUT、184 BRAM、94 DSP、估计 5.112 ns；这是历史诊断。当前另有 ConvIco P2、corrected Temporal O1 与 MABA4 的 ZU7EV 层次综合候选：133,521 LUT、111,284 FF、366 DSP、175 BRAM tiles，setup 通过但 hold 未闭合。它仍缺 PS shell、AXI 地址运行时、multi-IP RTL co-sim 和 place/route，不能视作已部署 IP。最新证据见 [PL 硬件方法与结果](PL_HARDWARE_METHOD_AND_RESULTS.md)。

旧 `layer0`、`layer1`、`layer2-5` 报告保留为方法和历史对照。其器件、参数和集成边界与 Zynq 候选不同，不能直接累加成整网资源结论。

## 构建和验证

历史前端 C 仿真：

```bat
cd hls_src\HLS\stage1_ifan_c8_r2
build.bat frontend
test_ifan_dual_frontend.exe
```

整链 C 参考回归：

```bat
build.bat full
test_ifan_stage1.exe
```

MABA 独立 HLS C 仿真：

```bat
cd hls_src\HLS\stage1_ifan_c8_r2\feature_maba\accelerator
set MABA_FULL_FIXED=1
set MABA_LANES=4
set MABA_WIN_MODE=csim
vitis_hls -nolog -f run_window.tcl
```

将 `MABA_WIN_MODE` 设为 `synth` 可生成当前 VC707 参考综合报告。该报告不是 Zynq 资源结果；选定具体 Zynq part 后需把 part 参数化并重新综合。

## 当前状态

2026-11-28补充：缓存P2 + corrected Temporal O1 + MABA4最终配置的227帧/39窗数值回归已通过，39份输出与无缓存参考逐字节一致，DOA最大坐标误差1.0243058e-4；尾窗、valid=0和reset重放通过。本轮九项独立消融/验证均完成，见[新增实验归档](feature_maba/accelerator/artifacts/thesis_supplement_20261128/RESULTS.md)。下列11/20结果保留原有配置身份，未新增整链RTL或集成资源。

1. 拆分 R1+MABA 三录音 227 帧/39 窗 HLS CSim 已通过。2026-11-20 修复 Temporal folded MAC 的跨帧累加初始化后，以修正版 O1 重跑的 frozen-readout DOA max error 仍为 `1.0243e-4`；尾窗、valid=0 probe 和 reset replay 通过；[当前 O1 复跑归档](feature_maba/accelerator/artifacts/shared_split_csim_227_o1_afterfix_20261120/RESULTS.md)。完整 split-chain RTL co-sim 尚未闭合。
2. ZU7EV ConvIco-only 与 corrected folded Temporal+LayerNorm O1 standalone HLS CSynth 已完成；ZU7EV/ZU9EG MABA-only 2/4-lane CSynth 已完成，ZU7EV 2/4-lane RTL co-sim 通过。它们是独立 IP 报告，不相加当作 integrated resources。
3. 带 feature BRAM、P2 ConvIco 和 corrected Temporal O1 的 ZU7EV hierarchy synthesis 已完成：`133,521 LUT / 111,284 FF / 366 DSP / 175 BRAM tiles`，四类 PL 资源均低于 80%。5 ns setup WNS `+1.309 ns`，hold WHS `-0.269 ns`（14,713 endpoints），timing 未闭合；导出 wrapper IOB 为 147.22%，PS shell 尚未接入。该 hierarchy 使用 corrected Temporal O1 package；1.3819 s/227帧仍是独立 IP 的目标周期拼接估计，不是 integrated transaction latency。详见 [本轮加速收敛结果](PL_ACCELERATION_RESULTS.md)。
4. RTX 6000 正式软件基线 `52.423 ms` 已记录。GTX 1650 同 workload benchmark 已实现但当前服务器只有 RTX 6000，故尚无 GTX 1650 实测；没有 FPGA 上板数据，不能报告已实现 GPU 整网加速。

PL 节点级周期与 GPU 对照见 [单节点比较结果](PL_NODE_BENCHMARK_RESULTS.md)。比较频率、延迟与能效的方法见 [PL/GPU 比较方法](PL_GPU_COMPARISON_METHOD.md)；受争用的 RTX 6000 样本不作倍率结论。

2026-11-20：已补齐节点/PL子链GPU能量测量脚本和综合后PL功率扫描。当前P2+corrected Temporal O1 hierarchy
在三档输入toggle假设下为3.675～3.712W片上估计；资源为133,521 LUT / 111,284 FF / 366 DSP / 175 BRAM tiles，但hold未闭合且IOB为147.22%。修正版O1 standalone周期预算约1.3819s/227帧，Temporal/LN占60.65%；O2 HLS候选拼接估算约1.1216s，11/28独立双窗RTL已通过，尚无O2集成报告。GTX1650与FPGA板级功耗仍无有效实测。原始报告、身份和
限制见[本轮能耗评估](feature_maba/accelerator/artifacts/pl_energy_assessment_20261120/RESULTS.md)。

详细边界和证据见 [`ZYNQ_PS_PL_BOUNDARY.md`](ZYNQ_PS_PL_BOUNDARY.md)。
