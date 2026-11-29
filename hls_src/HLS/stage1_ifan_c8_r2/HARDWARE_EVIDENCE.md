# IFAN-Edge 主线硬件证据

Git证据发布（2026-11-29）：本次提交包含硬件源码、复跑脚本、数学说明、图表、独立IP/层次综合的精选原始报告，以及11/28九项实验的完整整理结果。文件身份见[发布清单](feature_maba/accelerator/artifacts/publication_20261129/manifest.json)。生成的RTL/IP工程、DCP、波形、模型权重和批量输入/预测张量保留在原实验归档，不随代码提交；原路径及输入哈希见各run_manifest。11/28的SHA256SUMS在Git副本中可完整核验；更早的SHA清单可能同时登记了未入库的生成工程文件，应按发布清单验证本次提交的文件，保留原SHA清单用于服务器完整归档审计。

论文定位与独立IP实验更新：2026-11-28；集成hierarchy仍为2026-11-20快照，未新增集成RTL或板级测量。当前硬件主评价采用同模型、同器件的初始/优化 PL 映射内部对照，不以上板、PS 软件或超过 GPU 为验收条件。消融数字与缺口见 [硬件结果表](THESIS_HARDWARE_RESULTS.md)。此页只汇总有报告/测试支撑的关键结果；论文硬件方法、算子论证与两张芯片风格图见 [PL 硬件链路与方法论](PL_HARDWARE_METHOD_AND_RESULTS.md)。器件不同、工作负载不同、诊断 top 和最终 IP 不同的数字不能相加或直接排序。详细旧报告备份见数据盘归档索引。

11/28新增内部对照见[实验设计与结果](feature_maba/accelerator/artifacts/thesis_supplement_20261128/RESULTS.md)：ConvIco四级配置20次CSim输出逐字节一致，runtime索引→几何寻址HLS周期4,864,528→1,864,720、LUT81,606→81,403，DSP/BRAM不变；缓存P1/P2同源码复现原综合数字。MABA同一定点计算的FP32/定点驻留对照四场景输出逐字节一致，BRAM18K65→43、LUT102,514→97,372；原生控制测试通过。Temporal O2 fusion0双窗RTL新增Pass，latency min/avg/max为612,382/616,265/620,148 cycles；该O2尚未进入hierarchy。

11/28缓存P2 + corrected Temporal O1 + MABA4的227帧/39窗数值回归通过，补齐旧运行未开启缓存的缺口；全部finite、尾窗/valid=0及三录音reset重放通过，39份输出与无缓存参考逐字节一致，DOA最大坐标误差1.0243058e-4。该结果是软件CSim，不是集成RTL或上板性能；[完整报告](feature_maba/accelerator/artifacts/thesis_supplement_20261128/cached_chain_o1_parallel/doa_report.json)。

## 当前主模型和目标

- B0：PHAT-only、C8、R2 frontend、R2→R1 PoolIco、4 fusion block + final block、pre-readout FeatureMABA、R-pool/readout/SoftArgMax。
- Checkpoint SHA-256：`00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13`。
- 计划硬件目标：ZU7EV 为硬目标，ZU9EG 作为容量备选；确切开发板未定。已向现有 Vitis Unified Software Platform 2024.2 安装补加官方 MPSoC 器件支持。ZU7EV 基础 hierarchy、feature-BRAM hierarchy 及 P2 ConvIco + feature-BRAM hierarchy 均有综合资源报告；都未集成 PS/板级 DDR shell，且综合级 hold timing 未通过。
- 主线 PS/PL 候选：预计算特征/R2/Pool 在 PS；PL 顺序复用一个 R1 ConvIco-temporal-LNorm 引擎并执行 MABA；readout 在 PS。MABA-only PS/PL wrapper 是已打通的独立验证边界，不代表最终分区。

## 有效硬件/对齐证据

| 模块/配置 | 数值对齐和流程 | 综合/时序 | 证据范围 |
|---|---|---|---|
| Layer0（历史版本） | 历史 C/native 对齐 | `xc7k325t-ffg900-2`：3.692M cycles，3.981 ns，212 BRAM18K，147 DSP，31,363 FF，33,114 LUT | 单 Layer0 IP；非本 B0 整链 |
| Layer1（历史版本） | 有 native 验证；综合仅有中途 partial 日志，无完整 top summary | `xc7k325t` 历史日志见到 `ri_partial` II=1；归并 II=4，partial 时序 5.896 ns | 未通过完整 CSynth，不以资源数充当最终报告 |
| Layer2-5 C32/T52 | 历史基线 | `xc7k325t`：261.687M cycles，4.209 ns，64 BRAM18K，72 DSP，43,639 FF，69,382 LUT | 单 ConvIco kernel，旧尺寸 |
| Layer2-5 C8/T6 synthetic | native、HLS CSim 和综合入口通过 | `xc7k325t`：1.957M cycles，4.209 ns，26 BRAM18K，72 DSP，43,579 FF，69,613 LUT | synthetic 参数化 smoke；不能叫真实 IFAN 精度结果 |
| ConvIco 紧凑几何直接映射（FP32） | 五个 B0 block × 4 窗 HLS CSim pass；最大节点误差 `1.20e-6`；映射表逐项与 20,736 个有效位置对齐 | 尚未单独综合 | 去掉 `[8,6,8,6,9,4]`、331,776-byte AXI 参数，换成 54-byte tap table + 方向算术；不能直接把参数减少量写成 BRAM 节省 |
| ConvIco 窗口级权重预载（P1/P2） | ZU7EV、18/4 input、20/4 weight；fusion0 两个连续窗口 CSim/RTL co-sim 均通过，max node error `1.62601e-4` | P1：812,193 cycles、3.650 ns、80,124 LUT、31,670 FF、82 DSP、89 BRAM18K；RTL 805,620 cycles/window。P2：464,457 cycles、3.650 ns、98,826 LUT、45,626 FF、96 DSP、114 BRAM18K；RTL 467,660 cycles/window | 单 ConvIco IP 对照；其余 block 缓存版 RTL 未验证；P1/P2 结果和源快照见 [本轮报告](PL_ACCELERATION_RESULTS.md) |
| 真实 C8/T6 ConvIco 定点节点 | R1 native/HLS CSim 节点复核；原 `14/3` weight、`18/4` input 候选最大 conv error `6.82e-3`；提高到 `20/4` weight 后最大 ConvIco 节点误差低于 `2.75e-4`，最大 block LayerNorm/输出误差约 `7.14e-4` | 共享 R1 IP 独立 CSynth 与集成 top CSynth 尚未完成 | 新候选是精度/资源折中，整段验收以 DOA 和最终集成报告为准 |
| 单个 R1 shared-engine IP | 五个 block × 四个连续窗口 CSim，共 20 次调用；最大输出节点差 `7.14e-4`；4 帧尾输出为零；reset replay `3.24e-4` | VC707 CSynth 在 `build-ssdm` loop transforms 阶段运行约 45 分钟后停止；无 `csynth.xml`，无资源/时序结果，日志和源码快照已归档 | OC tile 2；每个 block 独立 temporal-history bank；VC707 CSim 证据 |
| 单个 R1 shared-engine IP，OC tile 1 | 同一 Task 1 五个 block × 四窗共 20 次 CSim；最大节点差 `7.14e-4`；reset replay `3.24e-4` | ZU7EV CSynth 在 `Presyn 2` 阶段运行约 20 分钟后停止；无 `csynth.xml` 或资源结果，日志已归档 | CSim 与 tile 2 数值一致；Performance step 3 reflow 峰值约 2.09M IR instructions；已转向模块拆分 |
| ConvIco-only R1 IP | Task 1 五 block × 四窗 HLS CSim；有效帧 max error `2.74226e-4`；fusion0 两窗 RTL co-sim pass，max error `1.62601e-4` | ZU7EV `xczu7ev-ffvc1156-2-e`，5 ns：81,405 LUT、33,763 FF、86 DSP、84 BRAM18K；estimated 3.650 ns，1,864,720 cycles/window | HLS CSynth + two-window Verilog co-sim pass；pole/vertex smoothing 放片上 BRAM 后外部输出只写，消除 AXI 读改写 II 违例；窗口 latency 偏高 |
| Temporal+LayerNorm-only R1 IP，folded v1（归档） | Task 1 五 block × 四窗 CSim；max output error 2.23875e-4；fusion0 双窗 RTL pass | ZU7EV，5 ns：25,439 LUT、11,243 FF、34 DSP、133 BRAM18K；823,069 cycles/window | archived v1 IP; 不代表当前 afterfix 源码的周期/集成结果 |
| Temporal+LayerNorm-only R1 IP，folded O1（当前修正版） | Task 1 五 block × 四窗 T=6 CSim；max output error 2.23875e-4；fusion0 双窗 RTL pass，max error 1.00136e-4 | ZU7EV，5 ns：25,496 LUT、11,209 FF、34 DSP、133 BRAM18K；859,549 HLS cycles/window；RTL 双窗 latency min/avg/max 863,902 / 867,785 / 871,668；estimated 3.650 ns | source hash be644681…，history 每帧重置累加器；独立 IP |
| Temporal+LayerNorm-only R1 IP，folded O2（候选） | Task 1 五 block × 四窗 T=6 CSim；max output error 2.23875e-4；11/28 fusion0双窗RTL Pass，max node error 1.00136e-4 | ZU7EV，5 ns：28,667 LUT、12,010 FF、37 DSP、134 BRAM18K；592,669 HLS cycles/window；estimated 3.650 ns；RTL min/avg/max 612,382/616,265/620,148 | 独立O2 IP，尚未进入集成hierarchy；新报告见本轮实验归档 |
| Split R1+MABA，227-frame O1 corrected Temporal HLS CSim | 三录音共 227 帧/39 窗；五个 block 顺序调用 ConvIco-only、corrected folded Temporal+LayerNorm O1，再运行 MABA4 | 39/39 pass；finite 输出；4/1 帧尾窗为零；valid=0 probe 无状态推进；reset replay bit-exact | Frozen-readout DOA max coordinate error `1.0243058e-4`、RMSE `2.0266835e-5`、max angle `0.031667°`；约50分钟 software CSim，不是整链 RTL/FPGA；[当前修正版复跑结果](feature_maba/accelerator/artifacts/shared_split_csim_227_o1_afterfix_20261120/RESULTS.md)
| ZU7EV MABA-only，2 lane | 目标器件 HLS CSynth、scene1 连续双窗 RTL co-sim pass；C post-check max error `9.26e-4`，RMSE `2.82e-4` | `xczu7ev-ffvc1156-2-e`，5 ns；535,108 worst cycles，估计 3.650 ns；75,135 LUT、42,937 FF、116 DSP、43 BRAM18K | 独立 PS/PL MABA wrapper，不含 R1；候选器件 HLS 估计，不是板级结果 |
| ZU7EV MABA-only，4 lane | 四场景 HLS CSim 通过；最大 feature error `1.1771e-3`，RMSE `3.3923e-4`；epsilon/方差边界用例通过 | `xczu7ev-ffvc1156-2-e`，5 ns；466,408 worst cycles，估计 3.650 ns；97,372 LUT、53,179 FF、230 DSP、43 BRAM18K | scene1 双窗 RTL co-sim 通过；独立 MABA IP；不与 2-lane shared-chain 精度结果混称 |
| ZU9EG MABA-only，2 lane | HLS CSynth 完成；同格式数值依据见 ZU7EV CSim/co-sim | `xczu9eg-ffvb1156-2-e`，5 ns；535,108 worst cycles，估计 3.650 ns；75,131 LUT、42,937 FF、116 DSP、43 BRAM18K | 独立 MABA IP，不含 R1；未在 ZU9EG 复跑 CSim/co-sim；HLS 估计非板级结果 |
| ZU9EG MABA-only，4 lane | HLS CSynth 完成；同格式 ZU7EV 四场景 CSim 与双窗 co-sim 通过 | `xczu9eg-ffvb1156-2-e`，5 ns；466,408 worst cycles，估计 3.650 ns；97,372 LUT、53,179 FF、230 DSP、43 BRAM18K | 独立 MABA IP，不含 R1；HLS 估计非板级结果 |
| ZU7EV R1+MABA hierarchical BD | ConvIco + folded Temporal/LN + 4-lane MABA、AXI SmartConnect 与 sequencer；无 PS shell | Vivado 2024.2 synthesis at 5 ns: setup WNS `+1.309 ns`; hold WHS `-0.269 ns` with 14,142 failing endpoints; timing not closed | `104,072 LUT / 71,797 FF / 356 DSP / 106.5 BRAM tiles`; LUT 45.17%, FF 15.58%, DSP 20.60%, BRAM 34.13%; exported-wrapper IOB 332/360 (92.22%) | `synth_1` completed on `xczu7ev-ffvc1156-2-e`; four compute resource classes under 80%, but exported wrapper exceeds 80% IOB until PS-shell integration. No placement/routing or integrated RTL co-sim |
| ZU7EV feature-BRAM hierarchical BD | 基础 ConvIco + folded Temporal/LN + 4-lane MABA 包，新增 256 KiB feature scratch BRAM controller 与 S_AXI_FEATURE 端口；无 PS shell | Vivado 2024.2 `synth_1` pass at 5 ns；setup WNS `+1.309 ns`，hold WHS `-0.269 ns`，14,142 failing endpoints，timing 未闭合 | `112,010 LUT / 83,854 FF / 356 DSP / 170.5 BRAM tiles`；LUT 48.62%、FF 18.20%、DSP 20.60%、BRAM 54.65%；exported-wrapper IOB 530/360 (147.22%) | 片上 feature scratch 进入综合级资源统计；PS-facing AXI 未嵌入 PS shell，IOB 不具板级意义；未连接 P1/P2 ConvIco、未做多 IP RTL co-sim；报告归档于 `artifacts/integrated_zu7ev_pingpong_bram_synth_20261118/` |
| ZU7EV feature-BRAM hierarchy + P2 ConvIco，Temporal O1 corrected | P2 ConvIco + corrected Temporal O1 + MABA4 + SmartConnect/sequencer + 256 KiB scratch；无 PS shell | Vivado 2024.2 synthesis，setup WNS `+1.309 ns`，hold WHS `-0.269 ns`，14,713 failing endpoints | `133,521 LUT / 111,284 FF / 366 DSP / 175 BRAM tiles`; IOB 530/360 (147.22%) | Current corrected O1 hierarchy synthesis; hold fails, exported wrapper IOB exceeds pins, no PS shell or multi-IP RTL co-sim. Archive: `artifacts/integrated_zu7ev_p2_temporal_o1_synth_20261120/`
| ZU7EV feature-BRAM hierarchy + P2 ConvIco（11/19 归档 v1） | P2 ConvIco package + folded Temporal v1 + four-lane MABA；无 PS shell | Vivado 2024.2 synthesis；setup/hold 未闭合 | `133,530 LUT / 111,303 FF / 366 DSP / 175 BRAM tiles`; IOB 530/360 (147.22%) | Archived v1 snapshot，保留作历史对照；不得与当前 O1 周期/功耗混算。`artifacts/integrated_zu7ev_p2_pingpong_bram_synth_20261119/`
| PS/PL control RTL | 单独的 control-only FSM 可仿真 block 0–4、ReLU、ping-pong 地址和 reset/valid；hierarchy 内实际 sequencer 是 AXIS descriptor 驱动的通用 AXI write/poll FSM | `ifan_axi_sequencer` 的写响应、轮询、done/error 通过 XSim；未接 HLS IP runtime，未形成自动五层调度 | 独立控制测试不等于 integrated top RTL co-sim；PS descriptor runtime 与真实 feature 地址事务待实现 |
| Temporal R1 独立模块 | 五个节点 replay/native 对齐；代表性定点 CSim 0.00139 max / 0.000369 RMSE，在当时 0.002/0.001 门限内通过；第一轮结构优化后的 C8/T6 module | 报告目标 5 ns，估计 3.867 ns，0 BRAM、160 DSP、39,465 FF、38,494 LUT；该优化快照未在保留报告中提供可核实 latency | 独立 temporal IP，不含 ConvIco、MABA、系统互连；不可把另一版 330,914 cycles 拼接到这份资源报告 |
| PoolIco R2→R1 FP32 | 独立切片有源码/CSim入口 | VC707 `xc7vx485t-ffg1761-2`：197,224 cycles，5.106 ns，260 BRAM18K、18 DSP、35,928 FF、38,528 LUT | BRAM高、估计时序未过5 ns；独立切片，非已集成全链 |
| R1 C8/T6 FP32 diagnostic block，OC_PAR=2 | 独立诊断 top | VC707：6.479M worst cycles，5.112 ns，184 BRAM18K、94 DSP、108,631 FF、111,706 LUT | 含 intermediate AXI debug outputs；不是最终共享调度器，未过5 ns |
| MABA `maba_window_top` 全定点4-lane | 4个场景native 103帧；HLS CSim；scene1两窗 Verilog co-sim Pass | VC707：478,670 HLS worst cycles，4.048 ns，15 BRAM18K、219 DSP、84,326 FF、161,606 LUT；RTL单窗约478,468–479,530 cycles | MABA窗口IP，不含主干、readout及系统带宽 |
| MABA PS/PL FP32-resident 历史 wrapper | 4 场景全定点 HLS CSim；scene1 两窗 RTL co-sim；窗口状态/history 与权重 FP32 驻留 | VC707：478,559 cycles，4.048 ns，49 BRAM18K、219 DSP、93,312 FF、161,032 LUT | 历史资源基线；非最终权重/state 存储 |
| MABA range-guarded 4-lane | 四个 103 帧场景 HLS CSim；constant / near-constant / variance=1900 LayerNorm 测试通过；DOA max coord `4.56e-5` | VC707：569,932 cycles，4.048 ns，43 BRAM18K、219 DSP、78,063 FF、100,634 LUT | epsilon `1e-5` 保留；state、卷积 history、MABA 权重定点常驻；variance accumulator 42/16，rsqrt working input 36/12 |
| MABA range-guarded 2-lane | 同一 42/16 variance accumulator、36/12 rsqrt input；CSim 2-lane shared top 运行 39 窗 | MABA-only VC707：649,972 cycles，4.048 ns，43 BRAM18K、113 DSP、59,674 FF、77,945 LUT | 单 IP HLS report；39 窗 MABA feature max error `2.63e-3`，整段 DOA 仍通过 `5e-4` 门限 |
| 共享 R1 + MABA top | Task 1 四窗及三录音 227 帧/39 窗 HLS CSim 通过；各录音 reset；无效尾帧为零；frozen readout DOA max coord `1.0243e-4`、RMSE `2.03e-5`，max angle `0.0317°` | VC707 shared top CSynth 首次尝试在超过 4 小时后停止；卡在 HLS 调度/绑定及大型 IR 变换，无 `csynth.xml`，无资源/时序结果；日志和源码快照已归档 | R1 input 18/4、weight 20/4、activation 24/8、acc 40/18；MABA 2 lane。39 窗 MABA feature 最大中间误差 `2.6321e-3`，feature RMSE task1/task3/task5 为 `3.25e-4/3.69e-4/3.78e-4`，整链 DOA 通过；非 Zynq 部署结果 |
| 完整 B0 功能参考 top | 连续12帧C仿真通过；8/12有效帧尾窗通过；DOA坐标差小于`5e-4` | 单体综合在VC707 5 ns运行40分钟后仍未进入完整调度/绑定，已停止，无有效整网资源/周期报告 | C reference/regression，不是可接受的综合结果 |

## 性能结论边界

跨平台比较用实际 latency/throughput，不横比 raw cycles；能效则另需同边界 power/
energy measurement。目标频率 cycle 折算不能替代实现后时钟。方法与论文例子见
[PL/GPU 比较方法](PL_GPU_COMPARISON_METHOD.md)。

- RTX 6000 正式计时使用 `torch.inference_mode()`：task1/3/5 三段中位数相加 `52.423 ms`，计入 H2D、整网前向和同步 D2H，不含 checkpoint 载入与 PHAT 预计算；DOA golden 最大差 `7.99e-6`。正式原始记录见 `feature_maba/accelerator/artifacts/gpu_b0_227_rtx6000_inference.json`；初版 `69.062 ms` 已被取代。该数是 GPU 软件基线，不是 FPGA 加速比。

- ConvIco 窗口级预载 P1/P2 把独立 RTL transaction latency 降至 `805,620/467,660` cycles。11/19 folded Temporal v1 对应的 archived O1 链拼接预算为 1.346 s；11/20 修正版 Temporal O1 standalone HLS cycles 更新后，227 帧预算为 1.3819 s。两者均为 200 MHz 目标时钟的独立 IP 拼接，不是 achieved-clock 或集成延迟；与 GPU 全模型边界不同，不据此报告 speedup。GTX 1650 节点基线待空闲目标主机实测。

- Corrected O1 Temporal 已进入重新综合的 P2 feature-BRAM hierarchy：`133,521 LUT / 111,284 FF / 366 DSP / 175 BRAM tiles`；setup WNS `+1.309 ns`、hold WHS `-0.269 ns`（14,713 endpoints）、IOB 530/360。hold 未闭合，无 PS shell 或 multi-IP RTL co-sim。报告见 [corrected O1 hierarchy](feature_maba/accelerator/artifacts/integrated_zu7ev_p2_temporal_o1_synth_20261120/RESULTS.md)；同一 hierarchy vectorless power estimate 为 `3.675/3.688/3.712 W`，DCP SHA-256 `bae27821…`，不是实测能耗；旧 `3.684/3.697/3.721 W` 扫描使用 11/19 DCP，已标为过期归档。

- 11月19日 RTX 6000 节点样本受训练任务争用，旧GPU周期/倍率作废。11月20日重新测得 RTX 6000 PL子链 21.395 ms/227帧，但它是 PoolIco feature→MABA feature 的边界，不是整网 DOA。同期 NVML 功率积分与累计能量计偏差约18–20%，能耗无效；没有 FPGA 实测功耗。详见 [单节点对比](PL_NODE_BENCHMARK_RESULTS.md) 与 [RTX6000 遥测记录](feature_maba/accelerator/artifacts/rtx6000_nodes_pl_energy_20261120/RESULTS.md)。

- 旧 Layer0/1/2-5 主要报告为 XC7K325；当前 MABA/R2 Pool/R1 diagnostic 为 VC707 XC7VX485T。禁止把跨器件、跨 top 的资源直接加起来作为 Zynq 资源预算。
- 独立模块的 HLS 周期不等于共享调度后的系统周期；更不包含 PS 执行、DDR、DMA、CPU调用和完整调度开销。
- 227帧约39个6帧窗口。MABA-only按5ns和约478.6k cycles/window估算约93.3ms（38满窗按5ns约90.9ms；39调用和尾窗需按真实调度计入），不含CNN/readout/传输；此模块估计不能替代完整系统时延。
- 当前修正版 O1 standalone HLS worst-case 拼接 5 个 ConvIco P2、5 个 Temporal/LN 和 4-lane MABA：39 个完整窗口、5 ns 目标周期下约 1.3819 s/227帧。O2 standalone cycles 可给出 1.1216 s 预算，11/28已补独立双窗RTL；两种预算均不是集成事务测量。11/19 旧 Temporal v1 加 ConvIco P2 的 1.346 s 预算只作归档对照。
- 当前 2-lane range-guarded MABA 的 649,972 cycles 是新 HLS worst-case per-window；用 39 次最坏窗口粗算约 126.7 ms。尾窗 shorter-workload 收益、PS/DDR/DMA 及其他 block 均未纳入，此数不是整网时延。
- ZU7EV R1+MABA 层次 BD 已取得综合级资源报告；ZU9EG 版本因无该器件 Synthesis license 未能综合。两者都没有 PS/DDR board shell；尚无布局布线 Fmax、功耗、集成 RTL co-sim 或 FPGA 整网加速结果。

## 主干当前研究任务

2026-11-28 起，优先级调整为补齐同配置内部消融、最终缓存配置 227 帧回归，以及论文拟主张范围内的 PL RTL 验证。PS/DDR 软件、GTX 1650 实测和上板功耗不属于当前收尾要求；以下历史状态继续作为证据边界保留。

1. 原 shared 与拆分版 R1+MABA 三录音 227 帧 HLS CSim 均通过 frozen-readout DOA max error `1.0243e-4`；split-chain 还通过 valid=0 probe、尾窗和 bit-exact reset replay。集成 RTL co-sim 尚未完成。
2. ConvIco P1/P2 与 Temporal+LayerNorm 独立 IP 的归档 CSynth、单 IP RTL 证据已保存。2026-11-20修复累加器后O1回归通过；11/28补齐O2双窗RTL与几何/MABA受控消融。11/19的P2 hierarchy仍为旧Temporal v1；11/20 corrected O1 hierarchy未被本轮独立IP结果替代。
3. 11月19日单节点 RTX 6000 GPU 样本受外部训练占用，旧节点时间及倍率无效；11月20日重测的 PL 子链时延为 21.395 ms/227帧，输入/输出边界不同于整网，不能作为 DOA 整链时间。该轮 NVML 能量计与功率积分偏差约18–20%，能耗结果作废；GTX 1650与 FPGA 板级功耗仍无有效测量。见 [RTX6000 重测](feature_maba/accelerator/artifacts/rtx6000_nodes_pl_energy_20261120/RESULTS.md)。当前不作 GPU/FPGA 性能或能效加速声明。

本页的整链综合进度以本文件记录为准；旧文档中的综合运行进度均已过期。论文主线的数学推导、芯片风格数据通路图和证据状态见 [PL 硬件链路与方法论](PL_HARDWARE_METHOD_AND_RESULTS.md)、[系统级 SVG](ifan_edge_pl_system_architecture.svg) 与 [算子级 SVG](ifan_edge_pl_operator_datapath.svg)；细分资源对照见 [硬件结果页](THESIS_HARDWARE_RESULTS.md)。

延迟、吞吐、功耗和能效的可比口径见 [PL/GPU 比较方法](PL_GPU_COMPARISON_METHOD.md)。

2026-11-20补充：corrected O1 hierarchy 已完成 Vivado report_power 的三档输入活动率扫描，
总片上 vectorless 估计为3.675/3.688/3.712W；扫描使用与层次综合相同的 DCP，SHA-256 为 `bae27821…`。无真实 workload SAIF、无布局布线和时钟树，且临时
wrapper IOB超容量，不能作为上板功耗或与GPU板卡功率直接比较；完整报告与限制见
[本轮能耗评估](feature_maba/accelerator/artifacts/pl_energy_assessment_20261120/RESULTS.md)。
RTX6000节点/PL子链功率与能量遥测已执行，但累计能量计与功率积分一致性检查失败，不纳入能效结论；GTX1650和FPGA板级能量仍无有效实测。当前跨平台结论与主架构以本文件开头链接的综合说明为准。

可复现命令、数据格式和接口语义见[HLS总览](../README.md)、[stage1 README](README.md)、[PS/PL边界](ZYNQ_PS_PL_BOUNDARY.md)与[MABA算子方法](feature_maba/accelerator/OPERATOR_METHOD.md)。
