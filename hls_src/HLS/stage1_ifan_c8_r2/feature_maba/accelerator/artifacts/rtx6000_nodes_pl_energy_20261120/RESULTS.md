# RTX 6000 节点与PL子链测量（2026-11-20）

冻结PHAT-only B0；task1/3/5三段录音，共227帧。GPU按三段连续FP32前向执行；不是39次六帧GPU流式请求。
每个边界包含H2D、该边界计算及同步D2H；不含checkpoint载入、PHAT准备。
warmup 10次、计时30次；测能量前等待并测空闲基线，再进行3秒相同负载预热，持续重复20秒。

## 时延与遥测诊断

| 边界 | 中位时延 ms/227帧 | P95 ms | NVML功率轨迹均值 W | 功率积分 J/227帧 | 累计计数器 J/227帧 | 两路偏差 |
|---|---:|---:|---:|---:|---:|---:|
| ConvIco（fusion0） | 3.030 | 3.056 | 71.62 | 0.2183 | 0.1783 | 18.3% |
| Temporal + LN（fusion0） | 1.004 | 1.031 | 120.34 | 0.1207 | 0.0963 | 20.2% |
| MABA | 6.795 | 6.907 | 96.50 | 0.6600 | 0.5386 | 18.4% |
| PL子链：5个R1 block + MABA | 21.395 | 21.521 | 80.37 | 1.7399 | 1.3914 | 20.0% |

**功率和两路能量均为遥测诊断值，能量质量校验未通过，不是最终能耗基线。**
所有边界中，累计能量计与功率积分偏差约18%～20%，原因尚未确认；部分边界的累计计数器换算功率低于空闲功率。
两路数据均保留，不任意选取有利读数。脚本将energy_j_per_workload和energy_j_per_frame置为null；不得据此计算FPGA/GPU能效比。
GPU计量边界为NVML GPU及关联板上电路，含显存，不含主机；现有FPGA数值只是vectorless片上估计，两者不能直接比较。
运行期间未检测到其它compute进程；桌面图形/后台活动仍是测量限制。

## 与已有整网数字的关系

旧整网52.423ms是PHAT/LMS特征输入→DOA，包含R2和readout。新21.395ms是PoolIco输出→五个R1 block→MABA输出。
两者边界不同；21.395ms不是整网DOA时延，52.423ms没有同步能量轨迹，不能用本轮功率与旧整网时延相乘估计能耗。

## 复现

```bash
python feature_maba/accelerator/benchmark_gpu_energy.py \
  --nodes convico temporal_norm maba pl --boundary h2d_d2h \
  --warmup 10 --repeats 30 --duration-s 20 --idle-s 5 \
  --output /path/to/rtx6000_nodes_pl_energy.json
```

实际服务器Python环境：`/home/cmm/miniconda3/envs/icocnn/bin/python`。
原始轨迹及数值对齐结果见[measurement.json](measurement.json)；该轮属于RTX6000数据，不能替代GTX1650结果。
