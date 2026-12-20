# LOCATA 对比实验复现

目录内的 `upstream_verified/provenance.json` 记录 Neural-SRP 提交 `0ec639f028987ca3d9d3764331f6d65ff455f9a8` 的源文件和发布权重校验值。测评使用 `neural-srp-omni.bin`，位置元数据采用作者评测入口使用的阵列局部坐标，GCC-PHAT 前端来自该提交。按其 LOCATA 说明设置 4096 点窗和 0.75 步长比例。其余网络配置来自该提交的 `params.json`，时间池化为 `[5,1,1]`。两份 IFAN 权重路径和哈希由运行器校验。 [Neural-SRP 仓库](https://github.com/egrinstein/neural_srp)

依赖为本机 `icocnn` 环境的 Python 3.8、PyTorch 2.3.1，以及独立装入本目录 `deps/` 的匹配版 TorchAudio 2.3.1。执行入口使用 CPU。

云端归档提供论文表、CSV、逐录音记录、配置、校验值和本轮运行脚本。下列命令在实验工作区执行，依赖现有的 LOCATA 数据、两份 IFAN 检查点与支持代码、原 23 段预测，以及按上述提交和校验值准备的 Neural-SRP 实现与权重。

从仓库根目录运行。正式重测用新的运行目录，原始结果目录可直接重新生成表格。

```bash
archive=IFAN_Edge/outputs/locata_thesis_comparison_20261219
new_run=IFAN_Edge/outputs/locata_thesis_comparison_remeasure
python_bin=/home/cmm/miniconda3/envs/icocnn/bin/python
"$python_bin" IFAN_Edge/scripts/run_locata_thesis_comparison.py \
  --output "$new_run" \
  --upstream "$archive/upstream_verified" \
  --dependencies "$archive/deps" --cpu 6
```

下面的命令直接复算本轮归档数据。分析需要归档目录中的 `upstream_verified/` 以核验阵列坐标，也需要仓库原 23 段预测用于复算表 A 和表 C。汇总重测结果时，将 `--output` 指向新运行目录，并以 `--upstream` 指定归档的源码目录。

```bash
archive=IFAN_Edge/outputs/locata_thesis_comparison_20261219
/home/cmm/miniconda3/envs/icocnn/bin/python \
  IFAN_Edge/scripts/summarize_locata_thesis_comparison.py --output "$archive"
```

## 数据阅读顺序

- `protocol.json`、`model_profiles.json` 固定录音、权重、CPU 绑定、输入处理和输出周期。
- `records/` 保存逐录音原始方向、参考活动比例、共同时间点和每次计时。首窗从振幅触发裁剪之后开始，时间轴仍可回溯到重采样后的原始 WAV。
- `initial_neural_geometry/` 保存初次接入尝试。发现 Neural-SRP 元数据坐标错误后重新执行其推理和测速。最终数据中 `retained_ifan` 为已比对录音、目标、权重和 CPU 配置的两份 IFAN 结果，`neural_retest` 为对应录音的 Neural-SRP 重测，`three_model` 为三个模型轮换测速的录音。
- `native_directions_and_timestamps.csv` 给出三种方法的原生方向与采样点。Neural-SRP 的参考时间取对应五窗组的中央窗，适用于本文的离线精度对比。
- `paper_tables_zh.md` 包含五张论文表和可直接引用的分析。对应 CSV 和 `audit.json` 用于检查分母、实验身份和最终数值。
