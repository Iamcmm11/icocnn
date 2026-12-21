# IFAN-Edge B0 硬件结果与论文图表

论文主线的算子数学论证、数据通路图和结果边界已集中整理于 [PL 硬件链路与方法论](PL_HARDWARE_METHOD_AND_RESULTS.md)。本文保留细分 HLS 资源、周期与验证数据。

服务器补实验的背景、优先顺序、执行入口和验收口径见 [V19 硬件补实验计划](V19_HARDWARE_VALIDATION_PLAN.md)。

## V19 硬件补实验（2026-12-21）

双特征 C8 pre-MABA 第 52 轮权重完成 23 段 LOCATA 浮点与定点回归，去静音 RMSAE 从 6.702825° 变化至 6.703126°，Acc@10° 持平。多 IP RTL 的 10 个用例全部与定点 CSim 逐位一致。片上索引基线补齐后，几何直算相对片上预载少用 150 个 BRAM18K，独立单 IP 的 HLS 整窗周期下降 3.58%。[V19 结果与复现档案](feature_maba/accelerator/artifacts/v19_hardware_validation_20261219/RESULTS.md)

## 当前论文主对照：PL 内部消融（2026-11-28）

硬件章节服务于模型的 FPGA 映射，以正确初始实现与优化实现的资源、周期和误差对照为主。PS/DMA、上板与 GPU 超越目标不列为当前验收条件；下文 GPU、板级与历史进度按原实验范围保留。11/28已新增同器件几何索引和MABA驻留格式消融、重跑缓存候选综合，并完成Temporal O2双窗RTL。设计、原始XML、宏/源码/输入哈希与汇总见[本轮实验归档](feature_maba/accelerator/artifacts/thesis_supplement_20261128/RESULTS.md)。

以下两组均为 Vitis HLS 2024.2、`xczu7ev-ffvc1156-2-e`、5 ns、C8/T6 的独立 IP。ConvIco 组固定 input 18/4、weight 20/4；Temporal 组固定原有数值契约与每帧正确累加语义。HLS cycles 与 RTL cycles 分列，未做 RTL 的配置留空。

| ConvIco 配置 | LUT | FF | DSP | BRAM18K | HLS cycles/window | fusion0 RTL cycles/window |
|---|---:|---:|---:|---:|---:|---:|
| runtime 展开索引、无窗口权重缓存、P1 | 81,606 | 33,777 | 86 | 84 | 4,864,528 | 未运行 |
| 几何寻址、无窗口权重缓存、P1 | 81,403 | 33,763 | 86 | 84 | 1,864,720 | 2,349,743 / 2,349,858 |
| 窗口权重缓存、P1 | 80,124 | 31,670 | 82 | 89 | 812,193 | 805,620 |
| 窗口权重缓存、P2 | 98,826 | 45,626 | 96 | 114 | 464,457 | 467,660 |

四级配置已在11/28用同一计算源码重跑20次CSim/CSynth，所有完整输出逐字节一致。runtime索引版是用现有通用stage_ico_main_weight_tile重建原始索引表达的受控基线，不是历史已综合top的旧报告。几何寻址相对该基线的HLS周期减少61.67%，LUT只减少203，DSP和BRAM不变；这组结果的主要收益是索引访问和调度，不是大幅降片上资源。展开索引基线的索引与权重共用gmem1且存在II约束警告；表中为实际HLS调度周期，不能外推为所有索引缓存架构的固定倍率。

相对几何寻址无缓存P1，同并行度 P1 的缓存优化使 RTL 窗口周期减少约 65.7%，LUT 减少约 1.6%，BRAM18K 从 84 增至 89。进一步选择 P2 后，相对几何寻址无缓存P1的 HLS 周期减少 75.1%，RTL 周期减少约 80.1%（以原两窗较大值比较，约 5.02×）；同时 LUT 增加 21.4%、DSP 增加 11.6%、BRAM18K 增加 35.7%。三版 fusion0 ConvIco 节点的 RTL 输出误差均通过现有测试；表中ConvIco RTL沿用历史双窗归档，11/28未重跑ConvIco RTL。HLS与RTL只在各自列内比较。

ConvIco 原始值以归档 [CSynth XML](feature_maba/accelerator/artifacts/r1_convico_task1/reports/csynth.xml) 与 [RTL 报告](feature_maba/accelerator/artifacts/r1_convico_task1/rtl_cosim_two_windows/RESULTS.md) 为准。旧摘要中出现的 81,405 LUT 与 XML 的 81,403 不一致；本表采用 XML。缓存 P1/P2 的原始 XML 位于 `/mnt/disk2/cmm/IFAN_Edge_outputs/pl_accel_tG5DnS/frozen_cached_conv_p1/sol1/syn/report/csynth.xml` 和对应 `frozen_cached_conv_p2` 目录；[候选结果汇总](PL_ACCELERATION_RESULTS.md) 与 [P2 归档](feature_maba/accelerator/artifacts/integrated_zu7ev_p2_pingpong_bram_synth_20261119/RESULTS.md) 保存其结果及验证范围。

| Temporal/LN 配置 | LUT | FF | DSP | BRAM18K | HLS cycles/window | fusion0 两窗 RTL latency |
|---|---:|---:|---:|---:|---:|---|
| 正确未折叠参考 | 124,082 | 43,177 | 151 | 198 | 458,201 | 未运行 |
| corrected folded O1 | 25,496 | 11,209 | 34 | 133 | 859,549 | min/avg/max 863,902 / 867,785 / 871,668 |
| corrected folded O2 | 28,667 | 12,010 | 37 | 134 | 592,669 | 11/28 Pass；min/avg/max 612,382 / 616,265 / 620,148 |

O1 相对正确未折叠参考：LUT 减少 79.5%、FF 减少 74.0%、DSP 减少 77.5%、BRAM18K 减少 32.8%，HLS 周期增加 87.6%。O2 相对 O1 增加 12.4% LUT、8.8% DSP，HLS 周期减少 31.0%；11/28已补双窗RTL，max node error 1.00136e-4，仍未进入集成hierarchy。三版五 block × 四窗 CSim 均通过，max node error 为 2.23875e-4；不能将错误的跨帧累加版本作为优化前基线。

Temporal 原始数字来自 [未折叠 XML](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/reports/csynth.xml)、[corrected O1 XML](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/folded_afterfix_20261120/csynth.xml) 与 [O2 XML](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/folded_afterfix_oc2_20261120/csynth.xml)；RTL 范围见 [O1 回归](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/folded_afterfix_20261120/RESULTS.md)。

MABA新对照固定四lane定点计算与epsilon语义，只切换跨窗驻留表示；不将FP32驻留版称为FP32算术模型。

| MABA驻留表示 | LUT | FF | DSP | BRAM18K | HLS cycles/window |
|---|---:|---:|---:|---:|---:|
| FP32驻留，调用时转入同一定点引擎 | 102,514 | 54,129 | 230 | 65 | 481,674 |
| 定点state/history/weights跨窗常驻 | 97,372 | 53,179 | 230 | 43 | 466,408 |

定点驻留使BRAM18K减少33.85%、LUT减少5.02%、FF减少1.76%、HLS周期减少3.17%，DSP不变。四个103帧场景的完整输出逐字节一致；LayerNorm边界与原生HLS类型控制测试（valid=0、4/1帧尾窗、reset重放、权重仅reset装载）通过。该比较包含表示转换与工作缓冲调度，不能把全部资源差值只归为位宽缩减。

几何索引与MABA的同器件基线现已补齐；初始/优化整链仍无同边界配对报告。当前hierarchy资源作为优化候选的容量证据，不与不同BRAM/源码配置的历史hierarchy计算整链节省率。[本轮完整对照与报告](feature_maba/accelerator/artifacts/thesis_supplement_20261128/RESULTS.md)；[可导出的内部消融图](feature_maba/accelerator/artifacts/thesis_supplement_20261128/figures/pl_internal_ablations.svg)。

最终缓存P2配置的三录音227帧/39窗数值回归已通过：全部finite、valid=0、4/1帧尾窗与reset重放通过；39份MABA输出与无缓存O1参考逐字节一致。离线冻结readout的DOA最大坐标误差1.0243058e-4、RMSE2.0266835e-5、最大角差0.0316674°。该结果补齐缓存配置的数值验证，不作为多IP整链RTL或实际硬件时延。见[DOA报告](feature_maba/accelerator/artifacts/thesis_supplement_20261128/cached_chain_o1_parallel/doa_report.json)及[39窗字节对照](feature_maba/accelerator/artifacts/thesis_supplement_20261128/cached_chain_o1_parallel/cache_comparison.json)。

## 结论边界

当前工作冻结 PHAT-only B0，checkpoint SHA-256 为
`00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13`。
硬件目标是 Zynq UltraScale+ MPSoC，但没有选定开发板。已向现有 Vitis
Unified Software Platform 2024.2 安装补加官方 MPSoC part support，Vivado
`get_parts` 可查询 ZU7EV、ZU9EG 候选。ZU7EV ConvIco-only、folded
Temporal+LayerNorm、MABA 独立 HLS 估计已取得；层次化 R1+Temporal+4-lane MABA
BD 也已完成 Vivado synthesis。该 RTL BD 报告不含 PS/板级 DDR shell，且 5 ns
综合级 hold timing 未通过；ZU9EG 的 synthesis 仍被器件 license 阻断。

论文硬件方法候选由两部分组成：利用 IcoConv 的六方向/七邻域索引规则移除
完整展开索引并顺序复用一个 R1 引擎；用显式数值范围和 LayerNorm epsilon
约束 MABA 的定点递推、常驻状态及跨窗接口。Icosahedral CNN、位置并行、
顺序状态递推、算子融合及定点量化都有已有工作，不应单独宣称为新方法。

## 系统数据通路

![IFAN-Edge PS/PL hardware datapath](ifan_edge_pl_system_architecture.svg)

算子内部结构见 [ConvIco/Temporal-LN/MABA 数据通路](ifan_edge_pl_operator_datapath.svg)。

PS 按冻结模型计算 PHAT-only 输入、R2 learned frontend 和 R2→R1 PoolIco。
PL 接收六帧窗口，复用同一个 R1 ConvIco/causal-temporal/LayerNorm 引擎处理
fusion0–3 与 final 五个不同权重块，再运行 MABA。每块拥有独立的 4 帧
temporal history；MABA 每位置 state 和 causal depthwise-convolution history
跨窗口留在 PL。PS 在 MABA 后执行 channel readout、orientation max、CleanVertices
和 SoftArgMax。新录音首窗 `reset=1`，短尾窗用 `valid_frames`，不得推进无效帧状态。

窗口张量 `[T=6,C=8,R=6,chart=5,H=2,W=4]` 含 11,520 个 FP32 元素；PS/DDR
输入或输出单独搬运为 46,080 bytes。MABA wrapper 在录音 reset 时将 864 个
权重载入 PL 常驻定点缓存；当前 ConvIco/Temporal IP 的参数仍由外部 DDR AXI
指针读取，权重装载和共享 DDR 带宽还没有被整合实测。数据搬运和调用开销没有板级测量。

## 算子映射与数值方法

### 几何索引直接生成

旧核展开索引有 `8×6×8×6×9×4 = 82,944` 个 int32，即 `331,776 bytes`
（324 KiB）。完整核项由 `20,736` 个 `(co,ro,ci,ri,k)` 位置构成。生产
R1 路径按

```text
source_channel = ci
source_orientation = (ri - ro) mod 6
source_tap = tap_index[ro][k]
```

计算权重地址，其中六行九 tap 表占 54 bytes，`-1` 标识原结构里的两个
零 tap。PadIco、极点/顶点平滑、偏置和输出处理保留旧语义。HLS CSim
对五个 B0 block 的四个连续窗口验证闭式映射；FP32 最大 ConvIco 节点误差
不超过 `1.20e-6`。此结果是算子映射实现与对齐证据，不等于综合节省了
324 KiB BRAM（这些外部 int 表本来可能经 AXI 读取）。

### 共享 R1 调度

PL 顺序执行五个 block，保留各自 ConvIco、Temporal、LayerNorm 参数和
因果 history。选定的 R1 数值候选是 input `18/4`、weight `20/4`、activation
`24/8`、accumulator `40/18`；这还是 VC707 对齐候选，不是 Zynq 最终实现。
相较严格 FP32 golden 的单个中间 R1 节点，最高误差出现在 final 的
LayerNorm，约 `7.14e-4`；其余中间结果低于 `4.4e-4`。在整个共享链上，
有限精度误差继续累积，因此还必须看 DOA 验收，不能只凭单层门限宣称
整网对齐。

### MABA 定点递推

精确递推 `h_t=(1-beta_t)h_(t-1)+beta_t q_t` 改写为
`h_t=h_(t-1)+beta_t(q_t-h_(t-1))`，其中 `beta_t=sigmoid(-g_t)`。
实现采用 4-lane 为既有验证基线；早期共享链使用 2-lane 作为资源对照，ZU7EV
hierarchical BD 和匹配的 227 帧 split-chain CSim 当前采用 4-lane。两种 lane
的 split-chain DOA 结果相同。当前配置为 activation `20/7`、weight 16-bit、accumulator `40/14`、state
`18/6`、gate `18/1`。state、卷积 history 和 MABA weights 在 PL 定点格式驻留。
LayerNorm 方差累加使用比普通 MAC 更宽的 `variance_acc_t`；在除以 16、加上
epsilon `1e-5` 时使用 `variance_work_t`，倒平方根输入保留 epsilon 所需的
小数位。测试覆盖零方差、近常量及高方差 1900，避免 epsilon 被截成零或
大输入导致方差累加饱和。

对状态误差使用有限时域界：

```text
E_t <= (1-beta_t)E_(t-1)
     + beta_t |q_t-qhat_t|
     + |beta_t-betahat_t| |qhat_t-hhat_(t-1)| + eta_t
```

只有能够验证所有 `1-beta_t <= rho < 1` 的门控区间时，才使用几何收缩结论；
当前论文表述不宣称无条件收敛。

## 当前资源与验证表

| 项目 | 部件/配置 | HLS latency / clock | LUT / FF / DSP / BRAM18K | 对齐证据与限制 |
|---|---|---:|---:|---|
| 旧 MABA PS/PL wrapper | VC707，4 lane，state/weights FP32 驻留 | 478,559 cycles / 4.048 ns | 161,032 / 93,312 / 219 / 49 | 4×103 帧 CSim、双窗 RTL co-sim；旧资源基线 |
| epsilon-preserving MABA | VC707，4 lane，fixed state/history/weights，扩展方差工作精度 | 569,932 cycles / 4.048 ns | 100,634 / 78,063 / 219 / 43 | 4×103 帧 HLS CSim；LayerNorm 边界通过；DOA 最大坐标差 `4.56e-5`。尚未对这份最终扩展格式重跑 RTL co-sim |
| MABA 1/2/4 lane | VC707，历史较窄方差工作格式 | 1 lane `798,772`；2 lane `631,252`；4 lane `551,212` cycles，均估计 `4.048 ns` | 1 lane `58,447/45,127/60/19`；2 lane `75,177/55,905/113/43`；4 lane `98,059/74,240/219/43` | 资源/吞吐对照。新宽方差格式只重综合了 4-lane；其 1/2-lane 数值不能充当最终 sweep |
| ConvIco 直接几何映射 | VC707 工具链 CSim/native | 不适用 | 尚未综合 | 5 个 B0 block、每个 4 窗 FP32 对齐；最大节点误差 `1.20e-6`；去掉索引 AXI 参数 |
| 单个 R1 shared-engine IP | VC707 CSim，OC tile 2 | standalone CSynth 在 `build-ssdm` loop transforms 阶段运行约 45 分钟后停止，无 `csynth.xml` | 尚无资源报告 | 五个 block × 四窗共 20 次调用，最大输出节点差 `7.14e-4`，4 帧尾输出为零，reset replay `3.24e-4` |
| 单个 R1 shared-engine IP | ZU7EV CSim，OC tile 1 | standalone CSynth 在 `Presyn 2` 阶段运行约 20 分钟后停止，无 `csynth.xml` | 尚无资源报告 | 五个 block × 四窗共 20 次调用；数值与 OC tile 2 CSim 一致，design-size reflow 峰值约 2.09M instructions；已转为独立算子 top |
| R1 ConvIco-only IP | ZU7EV，OC tile 1 | 1,864,720 cycles；estimated period `3.650 ns` | 81,405 LUT / 33,763 FF / 86 DSP / 84 BRAM18K | HLS CSynth pass；五个 block × 四窗 CSim；fusion0 连续两窗 RTL co-sim Pass，max error `1.63e-4`；输出平滑使用本地 BRAM |
| R1 Temporal+LayerNorm-only IP，folded v1 归档 | ZU7EV，5 ns，OC factor 1 | 823,069 cycles；estimated period 3.650 ns | 25,439 LUT / 11,243 FF / 34 DSP / 133 BRAM18K | archived CSynth + fusion0 双窗 RTL pass；source version hash a123…，不是当前工作区版本 |
| R1 Temporal+LayerNorm-only IP，folded O1 修正版 | ZU7EV，5 ns；FP32 feature boundary、20/4 weight、40/18 acc、24/8 history、OC factor 1 | 859,549 HLS cycles；estimated 3.650 ns；RTL 双窗 latency min/avg/max 863,902 / 867,785 / 871,668 cycles | 25,496 LUT / 11,209 FF / 34 DSP / 133 BRAM18K | 五 block × 四窗 full T=6 CSim max error 2.23875e-4；fusion0 两窗 RTL max error 1.00136e-4；post-fix independent IP |
| R1 Temporal+LayerNorm-only IP，folded O2 修正版候选 | 同一 ZU7EV 与定点格式，OC factor 2 | 592,669 HLS cycles；estimated 3.650 ns | 28,667 LUT / 12,010 FF / 37 DSP / 134 BRAM18K | 五 block × 四窗 full T=6 CSim pass；11/28 fusion0双窗RTL Pass，latency min/avg/max 612,382/616,265/620,148；尚未进入hierarchy |
| Split R1+MABA corrected O1 Temporal, 227-frame CSim | ZU7EV-context HLS CSim；five R1 blocks + MABA4 | 39/39 windows; valid=0, 4/1-frame tails and reset replay pass | Frozen-readout DOA max coordinate error `1.0243e-4`; software CSim, not integrated RTL; [full corrected run](feature_maba/accelerator/artifacts/shared_split_csim_227_o1_afterfix_20261120/RESULTS.md) |
| Split R1+MABA，227-frame HLS CSim | 三录音、39 窗；五 block 顺序执行两类 R1 IP 后运行 MABA | 39/39 windows pass；valid=0 probe、尾窗与 reset replay 通过 | 不适用 | Frozen-readout DOA max coordinate error `1.0243e-4`、RMSE `2.0267e-5`；HLS CSim，不是 RTL/FPGA |
| Split R1 + 4-lane MABA，ZU7EV numerical candidate | ZU7EV context，same frozen checkpoint | 227 帧/39 窗 HLS CSim pass | 不适用 | 与 2-lane 数值相同：DOA max coordinate error `1.0243e-4`；此结果对齐 hierarchy 中 4-lane MABA，但仍不是整 IP/BD RTL co-sim |
| ZU7EV MABA-only，2 lane | `xczu7ev-ffvc1156-2-e`，5 ns | worst 535,108 cycles；estimated period `3.650 ns` | 75,135 LUT / 42,937 FF / 116 DSP / 43 BRAM18K | scene1 双窗 RTL co-sim pass，C post-check max error `9.26e-4`、RMSE `2.82e-4`；独立 MABA wrapper，不是 R1+MABA 集成资源 |
| ZU7EV MABA-only，4 lane | 同一 part/clock | worst 466,408 cycles；estimated period `3.650 ns` | 97,372 LUT / 53,179 FF / 230 DSP / 43 BRAM18K | 四场景 HLS CSim 通过；scene1 双窗 RTL co-sim 通过；独立 MABA wrapper，不含 R1 |
| ZU9EG MABA-only，2 lane | `xczu9eg-ffvb1156-2-e`，5 ns | worst 535,108 cycles；estimated period `3.650 ns` | 75,131 LUT / 42,937 FF / 116 DSP / 43 BRAM18K | 独立 MABA HLS 估计，不含 R1；未在 ZU9EG 运行 CSim/RTL co-sim |
| ZU9EG MABA-only，4 lane | 同一 part/clock | worst 466,408 cycles；estimated period `3.650 ns` | 97,372 LUT / 53,179 FF / 230 DSP / 43 BRAM18K | 独立 MABA HLS 估计；ZU7EV 同格式四场景 CSim 和双窗 RTL co-sim 通过 |
| PS/PL scheduler control FSM | Vivado XSim | 控制时序仿真通过 | 仅控制模块，未综合 | 五次 R1 顺序启动、ping-pong 指针、ReLU/reset/valid 传播及 MABA 收尾通过；未连接 HLS IP 和 AXI-Lite adapter |
| 共享 R1 + MABA top，最终精度候选 | VC707，R1 OC tile 2，MABA 2 lane | 三录音 227 帧/39 窗 HLS CSim 通过；首次共享 top CSynth 在超过 4 小时后停止并归档，无 `csynth.xml` | 尚无可信的集成资源数字 | frozen readout DOA 最大坐标差 `1.0243e-4`；MABA feature 最大差 `2.6321e-3`；无效尾帧严格为零。仍缺整链 RTL co-sim |
| RTX 6000 GPU 软件基线 | Quadro RTX 6000，冻结 checkpoint，227 帧/三段录音 | 三段中位数相加 `52.423 ms` | 不适用 | `torch.inference_mode()`；计入 H2D、完整 B0 forward、同步 D2H；不含模型载入与 PHAT 预处理；DOA golden max error `7.99e-6` |
| Hierarchical R1+MABA BD | ZU9EG 候选，无 PS board shell | BD validation/HDL generation 通过；Vivado synthesis 被缺少 ZU9EG Synthesis license 阻断 | 无集成资源报告 | 已导出共享 DDR `M_AXI_DDR`；BD/wrapper/license log 归档，未综合 |
| ZU7EV 基础 hierarchy（11/18 历史快照） | ZU7EV `xczu7ev-ffvc1156-2-e`；ConvIco + folded Temporal/LN + 4-lane MABA + SmartConnect/sequencer；无 PS shell | Vivado 2024.2 `synth_1` completed at 5 ns; setup WNS `+1.309 ns`; hold WHS `-0.269 ns` (`14,142` failing endpoints) | `104,072 LUT / 71,797 FF / 356 DSP / 106.5 BRAM tiles` (94 RAMB36 + 25 RAMB18) | 综合级 hierarchy report；LUT/FF/DSP/BRAM 均低于 80%，但 hold 未通过；导出 wrapper IOB 为 92.22%，需 PS-shell 内部互连后重评。无 placement/routing 或 integrated RTL co-sim。归档见 `feature_maba/accelerator/artifacts/integrated_zu7ev_bd_synth_20261118/` |

新 MABA 格式相对旧 wrapper 将 LUT 减少约 `37.5%`、FF 减少约 `16.3%`、
BRAM18K 减少 `6` 个；DSP 数量不变，窗口周期增加约 `19.1%`。这是单个
MABA IP 的 VC707 比较，不是整网性能提升。`569,932 cycles × 39 windows ×
5 ns ≈ 111.1 ms` 是 227 帧任务 MABA-only 的粗略周期估算；它不包括前后
CNN、尾窗短调用节省、PS/DDR、调度和 readout，不是端到端结果。

当前修正版 O1 的独立 IP 拼接预算是 1.3819 s/227帧（39个完整窗口、5 ns目标周期）；O2 standalone 候选约 1.1216 s。二者不含 DMA/DDR、尾窗节省、PS stages 和调度开销，也不是整网时延。11/19 的 1.346 s 对应旧 folded Temporal v1 hierarchy snapshot，只保留为历史对照。

## 本轮 ConvIco 优化与 feature BRAM 综合

跨平台比较采用同一工作负载的 latency/throughput；energy/frame 和 EDP 单独列为
能效指标。不同主频下不横比 raw cycles；FPGA 需用实现后时钟换算。完整方法及相关
论文样例见 [PL/GPU 比较方法](PL_GPU_COMPARISON_METHOD.md)。

PL 侧首先按单节点分解对照 GPU 算子，细节及争用限制见
[单节点比较结果](PL_NODE_BENCHMARK_RESULTS.md)。

| 候选 | 单 IP cycles/window | LUT / FF / DSP / BRAM18K | 数值与验证 |
|---|---:|---:|---|
| ConvIco window-weight preload, P1 | HLS 812,193；RTL 805,620；3.650 ns | 80,124 / 31,670 / 82 / 89 | fusion0 两个连续窗口 RTL pass；最大节点差 1.62601e-4 |
| ConvIco window-weight preload, P2 | HLS 464,457；RTL 467,660；3.650 ns | 98,826 / 45,626 / 96 / 114 | fusion0 两个连续窗口 RTL pass；最大节点差 1.62601e-4 |
| ZU7EV hierarchical BD + feature BRAM | 227 帧拼接周期尚未测量 | 112,010 / 83,854 / 356 / 170.5 BRAM tiles | Vivado synth pass；WNS +1.309 ns，WHS -0.269 ns / 14,142 hold failures；IOB 530/360，PS shell 未接 |
| ZU7EV hierarchy + feature BRAM + P2 ConvIco + corrected Temporal O1 + MABA4（11/20） | Standalone-IP拼接预算 1.3819 s/227帧；不是集成事务时延 | 133,521 / 111,284 / 366 / 175 BRAM tiles | Vivado 2024.2 synthesis；WNS +1.309 ns，WHS −0.269 ns / 14,713 hold failures；IOB 530/360 (147.22%)；无 PS shell / multi-IP RTL / place-route |

11/18 与 11/19 结果分别是基础版本和旧 Temporal v1 快照；当前 11/20 hierarchy 已重新打包 P2 与 corrected O1。单独模块的 cycles 和 BD 资源不能合并成一个最终设计。feature scratch 的 PS 访问接口
已生成，但 AXI 命令调度和多 IP RTL 事务还未验证。完整本轮数据见
[PL_ACCELERATION_RESULTS.md](PL_ACCELERATION_RESULTS.md)。

P2 的 Task 1 CSim 已覆盖五个 block × 四个窗口共 20 次，全部通过，最大节点
误差 2.74226e-4；RTL co-sim 仍只覆盖 fusion0 连续两个窗口。

## 数据设计与论文图表

- [PL feature-BRAM 候选数据通路 SVG](ifan_edge_pl_feature_bram_datapath.svg)：展示 P2 单 IP、feature scratch、DDR masters 和控制口；candidate 尚未完成多 IP RTL。
- [PS/PL 数据通路 SVG](ifan_edge_pl_system_architecture.svg) · [算子数据通路 SVG](ifan_edge_pl_operator_datapath.svg)：可直接插入论文或转 PDF。
- [历史硬件证据总表](HARDWARE_EVIDENCE.md)：保留不同器件、top 与验证范围的边界。
- [ConvIco 与 MABA 方法依据](BACKBONE_METHOD_POSITION.md) 和
  [MABA 数学/误差推导](feature_maba/accelerator/OPERATOR_METHOD.md)。

论文主表将“VC707 HLS 单 IP”与“ZU7EV hierarchy synthesis”分开列。
当前权威集成资源来自 11/20 同一 P2 + corrected O1 + MABA4 feature-BRAM
hierarchy：133,521 LUT / 111,284 FF / 366 DSP / 175 BRAM tiles。11/18
基础 BD 和 11/19 Temporal v1 P2 BD 保留为历史快照，不与当前周期或功耗混算。
当前 WNS 为正而 WHS 为负，且没有 PS/DDR shell、placement/routing 和集成 RTL
co-sim。导出 wrapper IOB 为 147.22%，这是未接 PS shell 时的外露接口计数；
完成 PS-shell 互连后再做板级 I/O 预算。不得将不同器件或 IP 的 LUT/DSP/BRAM
直接相加。
共享 top 的首轮综合尝试已在 HLS 调度/绑定阶段超过 4 小时后停止，部分
`csynth_design_size` 诊断文件和完整日志保存在
`feature_maba/accelerator/artifacts/shared_top_csynth_attempt_20261117/`；其中
没有 `csynth.xml`，不构成资源估计。RTX 6000 正式计时数据保存在 `feature_maba/accelerator/artifacts/gpu_b0_227_rtx6000_inference.json`。初版 `69.062 ms` 未启用 `torch.inference_mode()`，不作为最终基线。无 MPSoC 板卡时，PS、DDR、DMA 及 FPGA 系统时延只能标为模型估算或软件实测。
standalone R1 shared-engine 的 VC707/ZU7EV tile1/tile2 CSynth 均无 top 资源报告；ConvIco-only 和 folded Temporal+LayerNorm 的独立 HLS 报告已取得。ZU7EV hierarchical BD `synth_1` 已通过综合并形成资源/时序报告；ZU9EG 的同一 BD 因缺少 `xczu9eg` Synthesis license 被阻断。ZU7EV 报告中 hold 未通过，且没有 PS/DDR shell、placement/routing 或集成 RTL co-sim。两次候选运行分别归档在 `feature_maba/accelerator/artifacts/integrated_zu7ev_bd_synth_20261118/` 和 `feature_maba/accelerator/artifacts/integrated_zu9eg_bd_license_blocked_20261118/`。ZU7EV/ZU9EG MABA-only 2/4-lane 报告保存在
`feature_maba/accelerator/artifacts/zynq_maba_candidate_synth/`，不代表整合 top。
