# IFAN-Edge PL 单节点比较

2026-11-20：已补充节点GPU能量采样工具及ZU7EV集成网表的功率假设扫描，见
[比较方法与运行命令](PL_GPU_COMPARISON_METHOD.md) 和
[本轮评估结果](feature_maba/accelerator/artifacts/pl_energy_assessment_20261120/RESULTS.md)。
功率扫描为综合后vectorless估计，GTX1650实测及FPGA板级能量仍缺失。以下旧GPU
争用样本的结论边界保持不变。

## RTX6000本次重测（2026-11-20）

同一227帧、FP32、三段录音连续前向，包含H2D和同步D2H；warmup10次、计时30次。

| GPU边界 | 中位时延 ms/227帧 | 功率轨迹均值 W | 功率积分 J/227帧（待校验） |
|---|---:|---:|---:|
| ConvIco fusion0 | 3.030 | 71.62 | 0.2183 |
| Temporal/LN fusion0 | 1.004 | 120.34 | 0.1207 |
| MABA | 6.795 | 96.50 | 0.6600 |
| 完整PL子链：五个R1 block + MABA | 21.395 | 80.37 | 1.7399 |

功率/能量测量连续重复20秒，未检测到其它compute进程。但NVML累计能量计与
功率积分偏差18%～20%，能量质量校验未通过：上述能量仅作诊断，不计算能效收益。
完整原始轨迹、两路能量和限制见[RTX6000重测归档](feature_maba/accelerator/artifacts/rtx6000_nodes_pl_energy_20261120/RESULTS.md)。
21.395ms的输入是PoolIco输出，输出是MABA特征；不能当成整网DOA结果。

## 11/20 folded Temporal/LN 源码修正与回归

完整 T=6 窗口审计发现，当前工作区的 folded accumulator 曾在时间循环外初始化，导致跨帧累加。已修正为每个有效帧重置 bias 累加器。修正版 OC=1 的 Task 1 五 block × 四窗 CSim 最大误差 `2.23875e-4`，fusion0 两窗 RTL co-sim 通过；RTL latency min/avg/max 为 `863,902/867,785/871,668`。OC=2 的五 block × 四窗 CSim 同样通过，HLS CSynth 为 `592,669 cycles/window`，尚无此档 RTL co-sim。11/19 hierarchy 使用 archived folded v1；11/20 已重新综合 P2 + corrected O1 hierarchy，见 [报告](feature_maba/accelerator/artifacts/integrated_zu7ev_p2_temporal_o1_synth_20261120/RESULTS.md)。

修正版 OC=1/2 的完整 CSim、CSynth、source SHA 和 OC=1 RTL co-sim 报告分别归档于 [O1](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/folded_afterfix_20261120/RESULTS.md) 与 [O2](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/folded_afterfix_oc2_20261120/RESULTS.md)。

本比较固定 PHAT-only B0 checkpoint
`00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13` 和 LOCATA
task1/task3/task5 recording1 golden，共 227 帧、39 个六帧窗口。先看节点本身，
不含整网 R2 前端、PS runtime、DDR 系统流量或读出路径。

## 当前判断

ConvIco 缓存 P2 已确认有 FPGA 内部周期收益：单模块 HLS worst-case 从
1,864,720 降到 464,457 cycles/window，约 4.01x；fusion0 RTL 双窗从
2,349,858 降到 467,660 cycles/window，约 5.02x。P2 Task 1 五个 block × 四窗
CSim 通过，最大节点误差 2.74226e-4。

这轮无法判断 FPGA 单节点是否快于 GPU。服务器只能用 Quadro RTX 6000 诊断，且
正式测量期间另一个训练进程将 GPU 利用率从 0% 推到 41%，结束后仍有外部训练
占用约 15 GB 显存。GPU 计时被并发负载污染，本表中的 GPU 绝对延迟和
FPGA/GPU 倍率**无效，不能作为性能结论**；节点输出的数值核验仍然有效。

## FPGA 节点结果

下表的 HLS 时间按 39 次六帧窗口、5 ns **目标时钟**换算。目标时钟没有经
placement/routing 验证，不是实际运行频率。RTL 数字来自双窗 co-sim，
重复乘 39 只用来显示量级，不是 227 帧 RTL 实测。

| PL 节点 / 候选 | HLS cycles/window | RTL cycles/window | 39-window HLS / RTL 折算 | LUT / FF / DSP / BRAM18K |
|---|---:|---:|---:|---|
| ConvIco 原 P1 | 1,864,720 | 2,349,858 | 363.62 / 458.22 ms | 81,403 / 33,763 / 86 / 84 |
| ConvIco 缓存 P1 | 812,193 | 805,620 | 158.38 / 157.10 ms | 80,124 / 31,670 / 82 / 89 |
| ConvIco 缓存 P2 | 464,457 | 467,660 | 90.57 / 91.19 ms | 98,826 / 45,626 / 96 / 114 |
| Temporal/LN 原未折叠 | 458,201 | 未测 RTL | 89.35 ms / 未知 | 124,082 / 43,177 / 151 / 198 |
| Temporal/LN folded v1（归档） | 823,069 | 824,345 avg RTL | 160.50 / 160.75 ms | 25,439 / 11,243 / 34 / 133 |
| Temporal/LN folded O1（修正版） | 859,549 | min/avg/max 863,902 / 867,785 / 871,668（仅双窗 RTL） | 167.61 / 不外推 | 25,496 / 11,209 / 34 / 133 |
| Temporal/LN folded O2（修正版候选） | 592,669 | 未测 RTL | 115.57 / 未知 | 28,667 / 12,010 / 37 / 134 |
| MABA ZU7EV 2 lanes | 535,108 | 本候选无 RTL latency 报表 | 104.35 ms / 未知 | 75,135 / 42,937 / 116 / 43 |
| MABA ZU7EV 4 lanes | 466,408 | 双窗 RTL pass，当前记录未导出 cycles 表 | 90.95 ms / 未知 | 97,372 / 53,179 / 230 / 43 |

Temporal/LN folded v1 是历史资源/周期对照。修正版 O1 相对 un-folded 参考 LUT 减少约79.4%、DSP 减少约77.5%，cycles 增加约87.6%；O2 cycles 再低至592,669，但多用3 DSP/约3.2k LUT，且尚无RTL。MABA从2 lane增到4 lane的约13%周期收益来自另一组独立IP报告。ConvIco P2仍是当前已具备双窗RTL证据的主干加速点。

## GPU 同节点诊断

RTX 6000 使用 warmup 10、重复 30，输入节点已在 host；计时分别给出算子纯计算
和一次 H2D + 算子 + 同步 D2H。下表的原始记录在
`feature_maba/accelerator/artifacts/gpu_nodes_rtx6000_20261119.json`。
正式运行期间另一 Python 训练作业使 GPU 利用率从 0% 升至 41%；因此这里保留
数字供重复实验核对，但 GPU 时间与任何 FPGA/GPU 倍率都不进入性能结论。

| GPU 节点 | 纯计算，三录音中位数和 | 含 H2D/D2H 中位数和 | FP32 golden 最大误差 |
|---|---:|---:|---:|
| ConvIco fusion0，争用样本 | 2.42 ms | 2.99 ms | 1.91e-6 |
| Temporal/LN fusion0，争用样本 | 0.44 ms | 1.01 ms | 1.19e-6 |
| R1 fusion0 block，争用样本 | 2.89 ms | 3.49 ms | 2.15e-6 |
| MABA，争用样本 | 6.39 ms | 6.89 ms | 9.54e-7 |

上表仅展示被争用污染的诊断样本，正式 GPU 性能比较不应使用。该运行没有启用
GPU 板卡功率计量，也没有 FPGA 板卡/电源计量；该旧争用样本没有有效功耗、能耗或
GOPS/W 结果。当前修正版 Temporal 与 P2 hierarchy 综合后 vectorless 功耗估计见 [本轮能耗评估](feature_maba/accelerator/artifacts/pl_energy_assessment_20261120/RESULTS.md)，仍非实测能耗。

暂不基于这次 GPU 时间给出 FPGA/GPU 倍率。FPGA 周期折算只用于暴露节点周期量级，
并与 GPU 污染诊断并列存档。正式速度比较需要 GPU 空闲重复测量；正式能效比较还
需板级输入输出边界内的功率计量。

RTX 节点 benchmark 能按固定批次重跑：

```bash
python feature_maba/accelerator/benchmark_gpu_nodes.py \
  --require-gtx1650 \
  --output feature_maba/accelerator/artifacts/gpu_nodes_gtx1650_20261119.json
```

脚本会拒绝非 GTX 1650 设备。当前服务器仅枚举 Quadro RTX 6000；要得到 GTX 1650
对比，需要在实际 GTX 1650 主机运行同脚本。
原始 GPU 记录包含设备采样前后的利用率和显存快照，并将运行状态标为诊断记录。

## 比较边界

- GPU 每个节点以 task1/task3/task5 三录音的 FP32 连续时间张量执行；每个录音各自
  做一次 H2D 和一次同步 D2H。FPGA 以每个 6 帧 window 的 HLS worst-case latency
  外推到 39 次。RTL co-sim 仅是特定融合块的两个连续窗口，不等于 227 帧 RTL。
- P2 GPU 与 FPGA 数值路径并不相同：GPU 是 FP32，PL 候选输入/权重走定点格式；
  数值验收另看 golden 节点误差。benchmark 当前验证的是 GPU 结果，而非 P2 RTL
  输出误差。
- R1 block 是 GPU 一次融合算子；FPGA 周期把独立 ConvIco P2 和 Temporal/LN HLS
  latency 相加，没有共享调度或融合流水。因此只用于量级诊断。
- 节点时间显示目前即使不整合，硬件节点也尚未胜过 RTX 6000 诊断。后续先研究
  ConvIco 与 Temporal/LN 的数据复用、访存和流水周期，再去排查多 IP 整链集成。

只要 GPU 仍有其它训练任务占用或运行在 RTX 6000，结果就保留设备与争用标签；
后续 GTX 1650 同节点实测才进入正式的节点加速对照。

关于频率、延迟、功耗/能耗和论文常用比较口径，见
[PL/GPU 比较方法](PL_GPU_COMPARISON_METHOD.md)。
