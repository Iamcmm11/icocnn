# IFAN-Edge FeatureMABA HLS

这是冻结 PHAT-only B0 的 pre-readout FeatureMABA 独立 HLS IP。它是 PS/PL 分区验证入口，不是整网加速结果。

## 当前候选

- 输入与输出 `[T=6,C=8,P=240]`，`P=[R=6,chart=5,H=2,W=4]`。
- MABA `ACT 20/7, weight 16, accumulator 40/14, variance reciprocal 24/10`；状态 `18/6`，gate `18/1`。LayerNorm 方差累加/rsqrt working format 分别扩展为 signed `42/16` 与 unsigned `36/12`，确保 epsilon `1e-5` 和最高方差范围可表示。227 帧整链 2-lane 和 4-lane split CSim 都通过；ZU7EV hierarchical BD 当前采用 4-lane 资源候选。
- 状态更新：`h = h_prev + beta * (q - h_prev)`，`beta=1-sigmoid(g)`。
- `maba_ps_pl_top` 为 PS/PL wrapper：PS 每 6 帧调用，PL 静态保留 state/history；weights 在 `reset=1` 的新录音首窗载入。尾窗以 `valid_frames` 标识。
- `maba_window_top` 为显式 state/history 外部指针版本；适合独立调用和回归，不用于包装“PS不搬状态”的接口主张。

## 已有证据

旧 FP32-state PS/PL wrapper 对四个 103 帧场景和 scene1 双窗 RTL co-sim 通过。epsilon-preserving 4-lane wrapper 对四场景通过 HLS CSim，DOA 坐标最大偏差不超过 `4.56e-5`；VC707 资源为 `100,634 LUT / 78,063 FF / 219 DSP / 43 BRAM18K`、估计 `4.048 ns / 569,932 cycles/window`。2-lane 是早期共享链数值基线；当前 ZU7EV hierarchy 采用的 4-lane 候选也已通过同一 227 帧 split-chain CSim。在 MPSoC MABA-only 对比中，ZU7EV `xczu7ev-ffvc1156-2-e`、5 ns 下，2-lane 为 `75,135 LUT / 42,937 FF / 116 DSP / 43 BRAM18K`、`3.650 ns / 535,108 worst cycles`；4-lane 为 `97,372 LUT / 53,179 FF / 230 DSP / 43 BRAM18K`、`3.650 ns / 466,408 cycles`；四场景 CSim 与 scene1 双窗 RTL co-sim 均通过，最大 feature error `1.1771e-3`、RMSE `3.3923e-4`。ZU9EG `xczu9eg-ffvb1156-2-e` 两档 lane HLS CSynth 也完成，资源相同：2-lane `75,131 LUT / 42,937 FF / 116 DSP / 43 BRAM18K`，4-lane `97,372 LUT / 53,179 FF / 230 DSP / 43 BRAM18K`；estimated period 均为 `3.650 ns`。ZU9EG 数值/RTL 验证尚未运行。上述 MABA-only 资源均不含 R1。

共享 R1+MABA 的 Task 1 四窗和三录音 227 帧/39 窗 HLS C simulation 均通过；2-lane 与 4-lane frozen-readout DOA 最大坐标误差均为 `1.0243e-4`，中间 MABA feature 最大差 `2.6321e-3`，无效尾帧严格为零。valid=0 状态探针和 reset replay 均由拆分链执行；[2-lane](artifacts/shared_split_csim_227_confirm/RESULTS.md) 与 [4-lane ZU7EV 资源候选](artifacts/shared_split_csim_227_l4/RESULTS.md) 的完整复跑数据已归档。ZU7EV hierarchical BD synthesis 已取得 `104,072 LUT / 71,797 FF / 356 DSP / 106.5 BRAM tiles`；5 ns setup slack 为正，但 hold 有 `14,142` 个 failing endpoints，且尚未接入 PS/DDR shell、片上 ping-pong buffers、placement/routing 或整链 RTL co-sim。原整 top VC707 CSynth 首次尝试超过 4 小时后停止且没有 `csynth.xml`；单个 diagnostic/report 不应替代整链实现证据。

当前已增加独立 R1 shared-engine 接口：Task 1 五个 block × 四窗 HLS CSim 通过（最大节点差 `7.14e-4`、reset replay `3.24e-4`）；ConvIco 与 folded Temporal/LN 各自的 fusion0 两窗 Verilog co-sim 和 AXI sequencer XSim 也通过。R1 shared-engine 单体 CSynth 在 `build-ssdm` 变换阶段运行约 45 分钟后停止，没有资源报告。后续 hierarchical BD 已加入 256 KiB feature scratch BRAM；P2 ConvIco + Temporal/LN + MABA 版本也已综合，但仍无 PS/DDR board shell、descriptor runtime 和多 IP/整链 BD RTL co-sim。详情见 [`r1_block/README.md`](../../r1_block/README.md)、[P2 hierarchy artifact](artifacts/integrated_zu7ev_p2_pingpong_bram_synth_20261119/RESULTS.md) 与 [R1 CSim artifact](artifacts/r1_shared_engine_task1/RESULTS.md)。

RTX 6000 同 checkpoint GPU benchmark 已提供可复现脚本 [benchmark_gpu_b0.py](benchmark_gpu_b0.py)。正式 `torch.inference_mode()` 计时：22/103/102 帧分别中位数 `15.223/18.855/18.345 ms`，合计 `52.423 ms`；DOA golden 最大误差 `7.99e-6`。原始样本和设备快照见 `artifacts/gpu_b0_227_rtx6000_inference.json`。初版 `69.062 ms` 未启用 inference mode，已被正式值取代。计入 H2D、完整 B0 推理、同步 D2H，不计 checkpoint 加载和 PHAT 预处理。

```bash
python benchmark_gpu_b0.py \
  --output artifacts/gpu_b0_227_rtx6000.json \
  --warmup 2 --repeats 10
```

状态递推数学推导、误差界和定点范围见 [OPERATOR_METHOD.md](OPERATOR_METHOD.md)。ConvIco/MABA/整网结果边界见上层 [硬件证据总表](../../HARDWARE_EVIDENCE.md)。

## 复现 CSim 与 RTL co-simulation

从仓库根目录：

```bash
source /mnt/disk2/cmm/IFAN_Edge_outputs/amd_install/vitis/2024.2/settings64.sh
cd hls_src/HLS/stage1_ifan_c8_r2/feature_maba/accelerator
export MABA_PS_PL=1 MABA_FULL_FIXED=1 MABA_LANES=2
export MABA_ACT_WIDTH=20 MABA_ACT_INTEGER=7 MABA_WEIGHT_WIDTH=16
export MABA_ACC_WIDTH=40 MABA_ACC_INTEGER=14
export MABA_VAR_WIDTH=24 MABA_VAR_INTEGER=10
export MABA_DATA="$PWD/artifacts/data_b0_window"
export MABA_WIN_CSIM_WINDOWS=0 MABA_WIN_CSIM_SCENES=4
export MABA_WIN_MODE=csim
vitis_hls -nolog -f run_window.tcl
```

`MABA_WIN_MODE=synth` 会接着跑 C synthesis；`MABA_WIN_MODE=cosim` 会接着对 scene1 两窗口运行 RTL co-simulation。选择目标器件后用 `MABA_PART=<part>` 和 `MABA_CLOCK_NS=<period>` 配置，当前已安装 Zynq MPSoC device support，可用 `xczu7ev-ffvc1156-2-e` 或 `xczu9eg-ffvb1156-2-e` 等 Vivado 可查询 part。

构建的临时文件写到忽略目录 `_work/`；场景导出、校验和、原始报告放在 `artifacts/`。设计改动的配对比较报告写入 `artifacts/COMPARISON.md`，资源结果汇总写入 `artifacts/REPORT.md`。

## 2026-11-19 PL acceleration status

An initial per-node GPU-vs-PL diagnostic is archived in
[`PL_NODE_BENCHMARK_RESULTS.md`](../../PL_NODE_BENCHMARK_RESULTS.md). It shows
the cached ConvIco P2 reduces PL cycles about 4x versus the original ConvIco
mapping, while folded Temporal/LN trades substantially lower resources for
about 80% more cycles. MABA 2-to-4 lane reduces estimated cycles by about 13%.
RTX 6000 node measurements are diagnostic only: another training job raised
GPU utilization during the sample, and GTX 1650 remains the requested formal
baseline.

Two ConvIco window-weight preload variants are now independently synthesized and
two-window RTL co-simulated on ZU7EV. P1/P2 RTL latency is 805,620/467,660
cycles per window; P2 Task 1 CSim covers all five blocks and four windows, with
max ConvIco node error 2.74226e-4. The same P2 package is now included in a
hierarchy synthesis with a 256 KiB feature scratch BRAM: 133,530 LUT / 111,303
FF / 366 DSP / 175 BRAM tiles. Four PL resource classes are below 80%; hold
timing still fails, and wrapper IOB exceeds the package pin count while
PS-facing AXI remains external. Multi-IP RTL co-simulation is still pending.
The base-IP BRAM run is archived separately. Details and archived reports are in
[PL_ACCELERATION_RESULTS.md](../../PL_ACCELERATION_RESULTS.md).

The synchronized GTX 1650 benchmark now supports both PL-boundary
PoolIco-feature-to-MABA-output timing and full B0 input-to-DOA timing on the
same 227 frames. The server currently exposes only a Quadro RTX 6000, so the
GTX 1650 runs remain pending.

Cross-platform comparison rules and examples from LightMamba, FlightLLM and
embedded vision studies are summarized in
[`PL_GPU_COMPARISON_METHOD.md`](../../PL_GPU_COMPARISON_METHOD.md). Cycles are
converted with each platform's achieved clock for latency; energy claims need
measured power over the same inference boundary.
