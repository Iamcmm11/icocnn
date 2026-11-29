# Zynq PS/PL 解耦边界（B0 候选）

## 已实现的最小独立 IP 边界

本节是已打通 MABA wrapper 的最小接入方案，不是最终系统划分。主干已有专用映射研究，R1 共享引擎仍为 PL 主要候选；“先全部 CNN 放 PS”不等于已证明 ARM 执行够快或主干没有贡献。贡献来源、解析索引核查和 R1 候选见 [主干方法定位](BACKBONE_METHOD_POSITION.md)。

将 PHAT 特征准备和 MABA 之前的整段 CNN 放在 PS：R2 learned frontend、PoolIco、4 个 fusion block 和 final block。PL 第一阶段只实现独立的 FeatureMABA 窗口 IP，之后把 MABA 输出交给 PS 完成 channel readout、region max、CleanVertices、SoftArgMax 和 DOA。

```mermaid
flowchart LR
  subgraph PS[Zynq PS]
    A["预计算 PHAT 特征<br/>T×5×4×8"] --> B["B0 输入组装<br/>PHAT + LMS零平面"]
    B --> C["R2 learned frontend<br/>ConvIco / residual / attention"]
    C --> D["PoolIco<br/>R2 → R1"]
    D --> E["4× fusion block + final block<br/>ConvIco / causal temporal / LayerNorm"]
    H["post-MABA readout<br/>linear / max / clean / SoftArgMax"]
    I["DOA"]
    H --> I
  end
  subgraph PL[Zynq PL]
    F["FeatureMABA<br/>位置并行 + 递推状态 + 因果卷积历史"]
  end
  E -- "AXI DMA / shared DDR<br/>6×8×6×5×2×4" --> F
  F -- "MABA refined feature<br/>6×8×6×5×2×4" --> H
```

该切分保留整链参考的层序与 B0 数值语义。新增的 `maba_ps_pl_top` 把输入/输出和权重保留为 AXI master 外存端口，MABA state、convolution history 和权重缓存则保存在 PL 本地；权重只在 `reset=1` 的录音首窗读入。新录音开始时 `reset=1`，尾窗口由 `valid_frames` 指定有效帧数。

## 为什么 R2 暂不放 PL

这里的 R2 是 R=2 空间尺度上的 learned frontend，包含 PHAT/LMS stem ConvIco、残差增强、LayerNorm、shared attention 和分支融合。其 ConvIco 有明确的几何结构，可以研究专用计算映射；不能以“没有递推”判断没有创新价值。当前优先研究 R1 的理由是同通道下其空间规模较小、五个 block 同型且能复用硬件。R2 的最终放置需要测量 PS 成本后决定。

冻结 B0 使用 PHAT-only 输入。零 LMS 平面经过旧模型分支后可折叠为首个 fusion ConvIco 前的时空不变偏置，PyTorch 对照报告的 12 帧 logits 误差为 0；但对应 HLS fold 原型没有通过 MABA 输入对齐。因此 PS 侧先执行冻结模型原路径，不在 PL 里重复实现 LMS 分支，也不把未通过 HLS 对齐的 fold 当作硬件结果。

R2 的 PL 方案可作为“几何索引/重排 + ConvIco 数据流”的候选，旧 `layer0`/`layer1` 报告是已有专用映射工作的一部分；原始七邻域与权重变换本身属于沿用的几何算子。PL 容量紧张时可先留 PS，算法贡献的归属和实现位置分别讨论。

## 为什么当前连 R1 也先放 PS

R1 的 4 个 fusion block 和 final block 计算量不小，已有 `layer2-5` 工程和 C8/T6 诊断 IP 都有参考价值。但当前 C8/T6 FP32 R1 诊断 top 使用中间 AXI 输出，资源为 111,706 LUT、184 BRAM、94 DSP，估计时钟 5.112 ns；它没有通过 5 ns 目标，也不是最终共享调度器。不能把这份报告直接视为可放入 Zynq 的生产 IP。

因此当前全部 pre-MABA CNN 留 PS 仅用于独立 IP 接入。不能根据含调试接口的 FP32 诊断 top 否定已有 layer2-5 定点路线；研究主线继续保留 `PS feature/R2/Pool -> PL shared R1 + MABA -> PS readout`，与最小边界共同评估资源、时序和 PS/PL 总时延。

## MABA 门控递推的算法/硬件方法

论文硬件方法聚焦 MABA 的状态递推，而非单纯的算子搬运。对

```text
h_t = (1 - beta_t) h_(t-1) + beta_t q_t
```

采用等价实现

```text
h_t = h_(t-1) + beta_t (q_t - h_(t-1))
```

其中 `0 <= beta_t <= 1`。此形式节省显式状态加权乘法，并使精确状态保持在前态和候选值的凸包内。硬件设计同时给出量化递推的有限窗口误差传播界；只有实测门控满足 `1-beta_t <= rho < 1` 时，才主张几何收缩，不能泛称无条件收敛。

实现的候选方法包括：4 个位置 lane 并行、每位置独立持久状态与卷积历史、Sigmoid 查表插值、LayerNorm 倒平方根近似，以及由误差预算决定的定点位宽。论文主结果应报告误差界适用条件、量化前后 DOA 变化、Zynq PL 资源和同边界执行时间。

## PS/PL 数据契约

当前 MABA 窗口 IP `maba_window_top` 的外部接口已经能与 CNN 解耦：

| 端口 | 语义 | 当前大小 / 顺序 |
|---|---|---|
| `input` | PS 最后一个 R1 block 的输出 | 6 帧 × C8 × P240，连续 `[T,C,P]`，FP32 11,520 个数，P 展开为 `[R6,chart5,H2,W4]` |
| `weights` | 冻结 B0 MABA 权重 | 864 个 FP32 数；wrapper 仅在 reset 窗口读取并缓存于 PL |
| `valid_frames` | 本窗口有效帧数 | 0–6；无效尾帧输出清零且不更新递推状态 |
| `reset` | 新录音复位 | 清零 MABA state 与 causal convolution history |
| `state` | 每位置递推状态 | `maba_ps_pl_top` 内 1,920 个 18/6 定点状态值；不是 PS/PL 端口，窗口间留在 PL |
| `history` | 每位置卷积历史 | `maba_ps_pl_top` 内 7,680 个 20/7 定点历史值；不是 PS/PL 端口，窗口间留在 PL |
| `output` | MABA refined feature | 与输入相同形状和布局 |

当前 FP32 外接口一窗输入或输出各 46,080 bytes；权重缓存约 3,456 bytes，在录音首窗装载。state/history 不跨 AXI 搬运。这里区分两个 top：旧 `maba_window_top` 显式暴露 FP32 state/history 指针；当前 `maba_ps_pl_top` 使用静态 18/6 state、20/7 history 和量化 `FixedWeights`，只暴露 FP32 feature/weight/output AXI 指针。固定点候选只说明内部 datapath 的数值路线，不代表已完成 Zynq 系统级打包或板级带宽测量。PS/PL 使用 shared DDR 时主要代价是 DMA/DDR 访问、缓冲和启动开销，不应套用离板 PCIe 传输模型。

每个录音独立执行 `reset`；同一录音的后续窗口不得 reset。`valid_frames < 6` 时无效尾帧必须为零且不能推进 state/history。原 `maba_window_top` 有 RTL 协同仿真通过；新 PS/PL wrapper 已通过 4 组完整 103 帧跨窗口 HLS CSim，并通过 scene1 连续两窗的固定点 RTL 协同仿真。

## 现有报告如何使用

- 原 MABA 窗口 IP RTL 协同仿真已通过。新 PS/PL wrapper 的 VC707 HLS 参考报告为 478,559 cycles/window、161,032 LUT、219 DSP、49 BRAM18K、93,312 FF、估计周期 4.048 ns；新增 wrapper 也通过 scene1 连续两窗的固定点 RTL co-simulation，RTL 单窗 `478,468–479,378` cycles。综合目标是 VC707 `xc7vx485tffg1761-2`，不是 Zynq。冻结 eval 的三个录音分别复位、共需39个6帧窗口，按5 ns和478,559 cycles/window估算，MABA核心约93.3 ms，未含PS-CNN、readout和DMA。
- 现有历史 RTX 6000 约 51 ms 的 PHAT-only 软件结果不是同 checkpoint、同 PS/PL 边界的板级实测，不能据此写整网加速结论。
- 完整单体 top 只通过功能 CSim；综合停在代码变换阶段，没有有效整网资源报告。
- `layer0`/`layer1`/`layer2-5` 报告的器件和形状与当前 MABA/目标 Zynq 不同，作为映射选择和历史对照引用，不累加成系统资源。

因此本阶段可以主张“提出并验证 MABA 定点递推映射及其资源结果”，不能主张“Zynq 整网推理加速”。要报告系统加速，必须先冻结具体 Zynq part，再用相同 B0 checkpoint 和输入测 PS-only 与 PS/PL 两条完整路径。

## Zynq MPSoC 候选筛选

已确认目标平台类别为 Zynq UltraScale+ MPSoC，但开发板/part 尚未选定。已通过当前 Vitis Unified Software Platform 2024.2 的 AMD Add Device 安装流程补齐 MPSoC 支持；Vivado `get_parts` 现可识别 1249 个器件并返回 ZU7EV、ZU9EG 候选 package/速度等级。除 MABA-only 2/4-lane HLS 综合外，ZU7EV R1+Temporal/LN+4-lane MABA hierarchical BD 也已完成 Vivado synthesis；LUT/FF/DSP/BRAM 分别使用 45.17%/15.58%/20.60%/34.13%。导出 wrapper IOB 使用率为 92.22%，这是尚未接入 PS 的 DDR AXI/命令端口数，不是板级 pinout；连接 PS shell 后须重评。综合 timing 有 setup WNS `+1.309 ns`，但 hold WHS `-0.269 ns`、14,142 failing endpoints，故 5 ns 尚未闭合。该 BD 无 PS/板级 DDR shell，也没有布局布线结果。

ZU7EV MABA-only 已取得目标 part HLS 估计。2-lane 使用 75,135 LUT、42,937 FF、116 DSP、43 BRAM18K，estimated period 3.650 ns、535,108 worst cycles；4-lane 使用 97,372 LUT、53,179 FF、230 DSP、43 BRAM18K，estimated period 3.650 ns、466,408 cycles。4-lane 四场景 CSim 与 scene1 双窗 RTL co-sim 均通过；4-lane R1+MABA split-chain 三录音 227 帧 HLS CSim 也通过，冻结 readout DOA max coordinate error `1.0243e-4`。hierarchical BD 同样采用 4-lane。它仍未完成整 BD RTL co-sim、PS shell/互连/DMA 或板级实现；两档 MABA-only 报告本身不是系统资源/时序结果。

## 当前状态与剩余工作

1. 冻结 checkpoint 下三录音 227 帧/39 窗 split R1+MABA HLS CSim 已用 2-lane 和 4-lane 分别通过；两者 frozen-readout DOA max coordinate error 都为 `1.0243e-4`。尾窗零值、valid=0 probe 和每段 reset replay 均通过；整 BD RTL co-sim 尚未通过。
2. R1 shared-engine 的 OC tile 1/2 CSim 和 reset/tail replay 通过；拆分 ConvIco-only 与 folded Temporal+LayerNorm IP 的 Task 1 CSim/CSynth，以及 fusion0 两窗 Verilog co-sim 均通过。AXI command sequencer 的 XSim 也通过。
3. ZU7EV、ZU9EG part support 已安装并由 Vivado 查询验证。两个器件的 MABA-only 2/4-lane CSynth 已完成；ZU7EV 2/4 lane scene1 双窗 RTL co-sim、4-lane 四场景 CSim 均通过。该数据不含 R1。
4. 板卡和确切 package/速度等级尚未冻结。ZU7EV hierarchical RTL BD 已验证并综合，导出共享 DDR `M_AXI_DDR`；LUT/FF/DSP/BRAM 低于 80% 筛选线，synthesis hold timing 未通过。导出 wrapper IOB 使用率为 92.22%，板级 PS shell 集成前不能作为 pinout 结论。BD 没有 PS/DDR shell、没有 placement/routing 或 integrated RTL co-sim。相同 BD 的 `xczu9eg` synthesis 因无 Synthesis license 被阻断。
5. RTX 6000 正式 GPU 软件基线已测：三段录音中位数相加 `52.423 ms`，DOA golden max error `7.99e-6`；包括 H2D、B0 forward、同步 D2H。它不构成 FPGA 对 GPU 的实测加速比。

无板卡时 Zynq 数据仍是 HLS 估计；不得写成板级时序、功耗或 FPGA 实测加速。


2026-11-20 source audit: the folded Temporal/LN MAC bias accumulator had been initialized outside the frame loop, which incorrectly accumulated outputs across frames. It is now initialized per valid frame. Corrected O1 passed five-block/four-window T=6 CSim (max error `2.23875e-4`) and fusion0 two-window RTL co-simulation (RTL latency min/avg/max `863,902/867,785/871,668` cycles). Corrected O2 passed the same full-window CSim, with 592,669 HLS cycles but no O2 RTL co-simulation. The 11/19 P2 hierarchy used the earlier Temporal v1 package. Its power scan also used that archived DCP and must not be presented as corrected O1 power; corrected O1 hierarchy was re-synthesized and its matching vectorless power scan is archived with the 11/20 report. See [corrected R1 evidence](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/folded_afterfix_20261120/RESULTS.md) and [PL method/evidence main page](PL_HARDWARE_METHOD_AND_RESULTS.md).


2026-11-20 follow-up: corrected Temporal O1 has now also passed a full 227-frame split-chain CSim (DOA max error 1.0243e-4), and its P2 feature-BRAM hierarchy was re-synthesized. The corrected O1 hierarchy is still timing-unclosed, has no PS/DDR shell or integrated RTL co-sim, and power remains vectorless estimation. See [current PL method and evidence](PL_HARDWARE_METHOD_AND_RESULTS.md).
