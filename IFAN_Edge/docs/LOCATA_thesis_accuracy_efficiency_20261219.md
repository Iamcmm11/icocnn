# LOCATA 论文对比中的定位精度与部署成本

## 2026-12-20 补实验结论

V20 补实验覆盖 Task 1 的 13 段门控诊断、全部 23 段录音的同宽与外部对照，以及 Task 3/5 十段录音的增量跟踪。已将结果写进论文第 5.5、5.6 节的更新稿。这份稿件包含门控消融、同宽比较、实际可用方向对照和 GAMF-H 静态定位表。 [论文更新稿](../outputs/v20_locata_comparison_20261220/paper_tables_zh.md) · [逐项结果](../outputs/v20_locata_comparison_20261220/RESULTS.md) · [核验记录](../outputs/v20_locata_comparison_20261220/audit.json) · [服务器执行说明](V20_LOCATA_COMPARISON_SERVER_GUIDE.md)

- **输入门控。** 固定 C8 pre-MABA 在相同 52 个 Task 1 活动点上，阵列 WebRTC 输入门控为 15.00°，关闭输入门控为 6.26°，参考源语音门控为 5.56°。独立开发集上前两个配置为 10.92° 与 7.62°，因此正式重评锁定关闭特征图输入门控。 [开发集决策](../outputs/v20_locata_comparison_20261220/gate_decision.json) · [逐录音诊断](../outputs/v20_locata_comparison_20261220/p0_per_recording.csv)
- **离线同点评分。** 261 个共同活动点上，F1-C32、无 MABA 的 C8、C8 pre-MABA 和 Neural-SRP 的球面 MAE 分别为 5.82°、6.67°、7.31° 和 3.38°。C8 pre-MABA 的 P90 为 10.91°，低于无 MABA 的 11.98°。历史模型配对均值差为 +0.64°，95% 录音自举区间为 [−0.25°, +1.83°]。同一增强检查点内旁路 MABA 后为 9.51°。 [精度表](../outputs/v20_locata_comparison_20261220/p1_summary.csv) · [配对区间](../outputs/v20_locata_comparison_20261220/p1_paired_bootstrap.json)
- **动态跟踪。** 从相同的 16 kHz 波形起点按真实 CPU 增量服务时间回放，每 192 ms 使用当时最新可用的方向。在 922 个共同活动查询上，C8 pre-MABA 和 Neural-SRP 的球面 MAE 分别为 10.76° 与 18.04°，可用覆盖率为 99.14% 与 88.23%，估计信息年龄中位数为 192 ms 与 3072 ms。两者首个输出的 CPU 回放中位数约为 278 ms 与 3162 ms。40 条增量轨迹与整段结果的最大角差为 0.02602°。 [增量跟踪表](../outputs/v20_locata_comparison_20261220/p2_summary.csv) · [轨迹校验](../outputs/v20_locata_comparison_20261220/stream/offline_parity.csv)
- **静态三维文献对照。** 在锁定的阵列输入规则下，12 通道 C8 pre-MABA 的 Task 1 球面 MAE 为 6.10°。GAMF-H 的 6 通道和 8 通道原文为 5.23° 与 3.76°。比较表保留了录音数、分段、质心参考与通道条件。 [静态对照表](../outputs/v20_locata_comparison_20261220/gamf_task1_summary.csv) · [GAMF-H 原文](https://arxiv.org/html/2609.34216v1#S3)

## 2026-12-19 初次统一重评与成本归档

统一重评与 CPU 实验已完成。可直接引用的正文、表 A 至 E 及表注见[论文结果稿](../outputs/locata_thesis_comparison_20261219/paper_tables_zh.md)。对应数据覆盖 23 段录音、三模型共同的 261 个活动时间点和 690 次正式计时。下文保留实验设计和历史结果的核对信息。 [核验记录](../outputs/locata_thesis_comparison_20261219/audit.json)

主张采用两个已有模型的实测取舍。F1-C32 是容量参照，原 C8 pre-MABA best 是部署候选。C8 将可训练参数从 500,096 降到 32,353，减少 93.53%。同输入形状下，后端卷积和线性的乘加数减少 93.69%。LOCATA 23 段录音的活动帧平均球面 RMSAE 增加 0.46°，含静音平均增加 0.60°。两份检查点代表完整模型配置的取舍，宽度、前端细节、读出、MABA 和训练选模都有差异。既有 IcoCNN 三任务精度表直接引用。 [已有主表](../outputs/stage3/analysis/locata_four_model_compare.md)

## 表 1　后端压缩的精度代价

| 模型 | 可训练参数 | FP32 权重 KiB | 后端 MMAC / 6 个输出 | 活动帧平均 RMSAE ↓ | 含静音平均 RMSAE ↓ |
|---|---:|---:|---:|---:|---:|
| F1-C32，epoch 80 | 500,096 | 1,953.50 | 2,330.91 | 6.241° | 7.106° |
| 原 C8 pre-MABA best，epoch 52 | 32,353 | 126.38 | 147.17 | 6.703° | 7.708° |
| C8 相对 C32 | −93.53% | −93.53% | −93.69% | +0.461° | +0.601° |

FP32 权重列为参数裸存储量。卷积和线性计数来自输入形状 `[1, 2, 6, 5, 4, 8]` 的实际前向调用，IcoConv 每个有效位置使用 7 个邻接系数，两路特征各调用一次共享注意力。C32 的 IcoConv、因果 Conv1D 分别为 2,294,046,720 和 36,864,000 MAC。C8 的 IcoConv、因果 Conv1D、线性和 MABA 深度卷积分别为 143,861,760、2,304,000、933,120 和 69,120 MAC。计算边界为网络卷积与线性，PHAT/LMS 特征生成、归一化、状态逐点运算、读出归约和数据搬移有各自的运行开销。已有通用估算器的共享注意力调用次数与实际前向有差异，表中采用实际调用计数。 [网络前向](../ifan_edge/models/placeholders.py#L550) · [C32 权重登记](../outputs/stage3/analysis/locata_four_model_compare_selection_20261219.json) · [C8 权重与重放](../outputs/locata_history_c8_pre_maba_replay_20261218/verification.json)

两份预测逐段核对了实际输入哈希、目标、VAD、时间戳和评分起点。已有表中活动帧总体 Acc@10° 为 89.030% 与 89.400%，含静音为 86.403% 与 86.319%。在任务内按录音配对重采样，活动帧 RMSAE 增量的 95% 区间约为 [−0.04°, +0.98°]，含静音约为 [+0.10°, +1.11°]。这些区间描述两份固定权重在这批录音上的波动。 [C32 逐录音结果](../outputs/f1_c32_reference_scratch80_20261218/locata/unified_per_recording.csv) · [C8 逐录音结果](../outputs/locata_history_c8_pre_maba_replay_20261218/per_recording.csv)

## 表 2　LOCATA eval Task 3 的方位与仰角误差

| 方法 | 统计范围 | 方位 MAE ↓ | 方位 MedAE ↓ | 仰角 MAE ↓ | 仰角 MedAE ↓ |
|---|---|---:|---:|---:|---:|
| Dynamic-Pruning 论文的 SRP-PHAT | 论文公布 | 9.93° | 7.46° | 1.34° | 1.22° |
| Pruned GCC+OPAST | 论文公布 | 6.76° | 6.04° | 5.41° | 4.61° |
| Dynamic-Pruning Ours-24 | 论文公布 | 6.16° | 5.11° | 5.10° | 4.12° |
| F1-C32 | 289 个共同活动窗 | 5.08° | 4.09° | 2.36° | 2.12° |
| 原 C8 pre-MABA best | 289 个共同活动窗 | 5.40° | 4.99° | 2.75° | 2.23° |
| F1-C32 | 初始化后 511 个窗 | 6.15° | 4.38° | 2.37° | 2.07° |
| 原 C8 pre-MABA best | 初始化后 511 个窗 | 6.49° | 4.98° | 2.82° | 2.09° |

同为 Benchmark2 的 12 通道 Task 3。本文各行来自五段 eval 录音，方位误差采用圆周距离，活动窗以 VAD 占比至少三分之二确定，所选窗逐帧汇总。文献值按原文摘录，论文的活动筛选、初始化和汇总细节披露有限。C8 在两种评分范围的仰角误差均低于 Ours-24 的报告值，方位结论随计分范围改变。论文中的普通 SRP-PHAT 提供了更低的仰角参考。 [Dynamic-Pruning Table 4](https://www.mdpi.com/1424-8220/26/13/4281#sensors-26-04281-t004) · [C32 预测目录](../outputs/f1_c32_reference_scratch80_20261218/locata/predictions/F1_C32_last80/) · [C8 重放数据](../outputs/locata_history_c8_pre_maba_replay_20261218/predictions.pt)

## 表 3　外部学习方法对照的实验安排

首选 Neural-SRP，另一个部署导向的参照是 Cross3D-Edge。正文的统一重评表使用「方法、麦克风数、可训练参数、方位 MAE、仰角 MAE、球面误差 P90、输出覆盖率」。同一硬件完成重测时增加「网络延迟 P50/P95、端到端延迟 P50/P95」，同步注明输入窗与输出周期。有关实时性的阐述以对应设备的实测为依据。

| 方法 | 原文条件与报告结果 | 可训练参数 | 实验安排 |
|---|---|---:|---|
| Neural-SRP SimSW | NAO 12ch，Task 1/3/5 合并，Table 3 报 4.70° | 约 920,000 | 第一优先。用发布权重在相同 23 段录音上重评，C8 参数约为其 1/28.4。 [论文 Tables 3/6](https://lirias.kuleuven.be/retrieve/87a645c7-fa3a-449d-9070-c40304750906) · [公开模型](https://github.com/egrinstein/neural_srp) |
| Cross3D-Edge-Medium | NAO 12ch，LOCATA dev Task 3 三段，16×32 配置报告 MAE 6.22° | 199,844 | 最贴近边缘部署的文献参照。若能获得相应权重，在 eval 上重跑。也可在其 dev 三段上按论文评分复算自己的两组模型。C8 参数约为该配置的 1/6.18。 [论文 Tables 4/6](https://arxiv.org/pdf/2503.02046#page=21) |
| TF-Mamba | DICIT 2ch，Task 3/5 合并，180° 方位 MAE 3.20° | 约 1,800,000 | 文献附表保留阵列、角度范围和双向时序。C8 参数约为其 1/55.6。 [论文 §4、Table 3](https://www.isca-archive.org/interspeech_2025/xiao25_interspeech.pdf) |
| GAMF-H 8ch | NAO 子阵列，Task 1 共 16 段，球面 MAE 3.76° | — | 静态三维定位参考。保留阵列子集和分段说明。 [论文 §3、Table 2](https://arxiv.org/html/2609.34216v1#S3) |

### 统一重评

1. 冻结录音清单、两份自有权重、外部权重和时间匹配规则。各方法接收相同录音和通道，保存原生时间戳、方向、输出有效标志。先用共同参考活动掩码评测定位，再给出每个系统的活动窗输出覆盖率。流式模式以可用输出时间定义匹配，记录迟到和缺失，避免把未来输出当作当前预测。
2. 以 Neural-SRP 为第一组统一重评。其论文把 Table 3 的角误差称作 RMSAE，公开代码使用活动窗球面角均值并按录音总输出帧数加权。统一重评直接在共同帧上算相同公式。若加入 SRP-DNN，则在 Task 3/5 的十段录音中使用同一活动与匹配定义。 [Neural-SRP 评分代码](https://github.com/egrinstein/neural_srp/blob/0ec639f028987ca3d9d3764331f6d65ff455f9a8/visualize_locata.py) · [公开权重的独立重评](https://www.mdpi.com/1424-8220/26/21/7004)
3. 在同一设备、精度和线程设置下，至少测 F1-C32 与原 C8。以 batch 1 对整段录音连续推理，保留历史状态，记录热身后的 P50/P95、实时因子和峰值运行内存。分别记录特征生成、网络和端到端时间。端到端包含音频入缓冲到方向可用的时间，登记实际输出周期和首帧等待。对能在同设备运行的外部方法沿用相同测量方法。
4. 硬件章节采用已核验的实现边界。一组论文级板端数字对应同一模型权重、特征前端、精度和计时边界。现有 11 月 HLS 补充对应另一份 PHAT-only 冻结权重，适合用于 IP 级资源、周期和定点一致性分析。 [HLS 实验报告](../../hls_src/HLS/stage1_ifan_c8_r2/feature_maba/accelerator/artifacts/thesis_supplement_20261128/RESULTS.md)

如需一张图，用横轴为参数量对数、纵轴为同协议球面误差的散点图展示精度与规模取舍。以近似的端到端部署条件为前提，可再用实测 P95 延迟作横轴。外部论文各自报告的数字在附表保留原评测条件。
