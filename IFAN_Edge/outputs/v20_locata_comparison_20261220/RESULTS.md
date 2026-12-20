# V20 LOCATA 补实验结果

P0 已核对 13 段 Task 1，P1 已对比 23 段的冻结模型，P2 已复核 Task 3/5 十段四模型的实际增量执行。全部原始记录位于本目录。 [论文更新稿](paper_tables_zh.md) · [实验协议](protocol.json)

## P0 与 P1

| 冻结 C8 pre-MABA 输入 | 共同活动点 | 活动点中输入图置零 | 球面 MAE / ° |
| --- | --- | --- | --- |
| 阵列 WebRTC | 52 | 16 | 15.00 |
| 关闭输入门控 | 52 | 0 | 6.26 |
| 参考源语音门控 | 52 | 0 | 5.56 |

在独立的 9 段 dev 录音上，相同 C8 pre-MABA 权重的录音等权球面 MAE 为 10.92°（阵列门控）和 7.62°（关闭输入门控）。据此在读取正式录音前锁定**关闭输入门控**，三套 IFAN 复用该规则。LOCATA 参考活动仍用于评分。 [开发集逐录音评分](p1_dev_gate_selection.csv) · [决策记录](gate_decision.json)

| 模型 | 球面 MAE / ° | 球面 P90 / ° | 球面 Acc@10° / % | 共同计分 / 参考活动 | 原生有效输出 / % |
| --- | --- | --- | --- | --- | --- |
| F1-C32 | 5.82 | 10.34 | 89.56 | 261/261 | 100.00 |
| 原 C8 无 MABA | 6.67 | 11.98 | 85.26 | 261/261 | 100.00 |
| 原 C8 pre-MABA best | 7.31 | 10.91 | 87.96 | 261/261 | 100.00 |
| Neural-SRP omni | 3.38 | 6.74 | 98.80 | 261/261 | 100.00 |
| 同权重旁路 MABA | 9.51 | 14.88 | 65.99 | 261/261 | 100.00 |

同一阵列输入和评分点上，原 C8 pre-MABA 的球面 MAE 为 **7.31°**，原 C8 无 MABA 为 **6.67°**，Neural-SRP 为 **3.38°**。C8 加入 MABA 的历史配置相比无 MABA 的历史配置，逐录音配对差为 +0.64°，95% 录音自举区间为 [-0.25°, +1.83°]，改善 10 段，退化 13 段。Task 3 的配对差为 -0.70°，Task 5 为 +0.70°。两份独立训练检查点的选模轮次分别为 52 和 64。在原增强权重内部旁路 MABA 后，球面 MAE 为 9.51°，反映该检查点对已训练模块的依赖。 [分任务与总体](p1_summary.csv) · [录音配对差与区间](p1_paired_bootstrap.json)

## P2

| 模型 | 共同球面 MAE / ° | 共同球面 P90 / ° | 可用覆盖率 / % | 仅音频首出 P50 / ms | CPU 首出 P50 / ms | CPU 年龄 P50 / P95（ms） |
| --- | --- | --- | --- | --- | --- | --- |
| F1-C32 | 10.75 | 16.64 | 98.28 | 256 | 325 | 384 / 384 |
| 原 C8 无 MABA | 10.72 | 16.40 | 99.14 | 256 | 278 | 192 / 192 |
| 原 C8 pre-MABA best | 10.76 | 15.82 | 99.14 | 256 | 278 | 192 / 192 |
| Neural-SRP omni | 18.04 | 39.85 | 88.23 | 3136 | 3162 | 3072 / 3456 |

在实际增量调用的 CPU 回放上，C8 pre-MABA 与 Neural-SRP 共享的活动查询上球面 MAE 为 10.76° 与 18.04°，共同评分 922 个活动查询，C8 相对 Neural-SRP 的误差差值为 -7.28°。C8 pre-MABA 的预测信息年龄中位数为 192 ms，Neural-SRP 为 3072 ms。分任务看，Task 3 上两者球面 MAE 为 10.03° 和 15.76°，Task 5 上为 11.50° 和 20.32°。首个输出时间以准备好的 16 kHz 音频首样点为原点。CPU 完成时刻由逐步真实服务时间按音频到达节奏串行回放，对应当前实现及单线程平台。实时采集设备和 FPGA 的墙钟端到端延迟采用各自的实测边界。 [P2 分任务与转向、恢复切片](p2_summary.csv) · [逐查询结果](stream/query_results.csv) · [逐事件 CPU 计时](stream/incremental_timings.csv)

## GAMF-H

| 模型 | 通道与测试条件 | 球面 MAE / ° | 方位 MAE / ° | 仰角 MAE / ° | 球面 Acc@10° / % |
| --- | --- | --- | --- | --- | --- |
| GAMF-H（6ch） | 原文，16 段 | 5.23 | 4.16 | 2.54 | 94.10 |
| GAMF-H（8ch） | 原文，16 段 | 3.76 | 2.87 | 1.86 | 98.80 |
| F1-C32 | 12ch，开发集锁定规则 | 5.13 | 3.63 | 3.00 | 91.59 |
| 原 C8 无 MABA | 12ch，开发集锁定规则 | 5.78 | 4.14 | 3.46 | 90.34 |
| 原 C8 pre-MABA best | 12ch，开发集锁定规则 | 6.10 | 4.73 | 3.84 | 93.06 |
| C8 pre-MABA | 12ch，Task 1 参考源音频门控诊断 | 5.37 | 3.63 | 3.33 | 94.62 |
| C8 pre-MABA | 12ch，阵列 WebRTC 门控诊断 | 16.20 | 13.76 | 14.29 | 81.81 |

## 复算命令

```bash
cd /home/cmm/icocnn
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/cmm/miniconda3/envs/icocnn/bin/python -B IFAN_Edge/scripts/run_v20_locata_comparison.py
/home/cmm/miniconda3/envs/icocnn/bin/python -B IFAN_Edge/scripts/run_v20_locata_streaming.py
/home/cmm/miniconda3/envs/icocnn/bin/python -B IFAN_Edge/scripts/summarize_v20_locata_comparison.py
```
