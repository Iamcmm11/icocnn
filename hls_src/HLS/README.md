# HLS 工作区入口

本目录含 icoCNN Layer0/1/2-5 的历史 HLS IP，以及当前 IFAN-Edge B0/C8 硬件切片。主线状态先看：

- [IFAN-Edge 主干与 MABA 资源/对齐证据](stage1_ifan_c8_r2/HARDWARE_EVIDENCE.md)
- [IFAN-Edge PL 硬件链路、数学方法与论文结果](stage1_ifan_c8_r2/PL_HARDWARE_METHOD_AND_RESULTS.md)
- [ConvIco 主干方法定位](stage1_ifan_c8_r2/BACKBONE_METHOD_POSITION.md)
- [Zynq MPSoC PS/PL 边界](stage1_ifan_c8_r2/ZYNQ_PS_PL_BOUNDARY.md)

## 当前 HLS 入口

| 用途 | 代码/说明 |
|---|---|
| B0 整链功能参考（非综合 top） | [full_stage1_legacy](stage1_ifan_c8_r2/full_stage1_legacy/B0_FULL_CHAIN_STATUS.md) |
| R2 frontend、PoolIco、R1 block 切片 | [stage1 README](stage1_ifan_c8_r2/README.md) |
| FeatureMABA 窗口 IP 与复现命令 | [MABA HLS README](stage1_ifan_c8_r2/feature_maba/accelerator/README.md) |
| MABA 算子公式、误差界、定点契约 | [MABA 算子方法](stage1_ifan_c8_r2/feature_maba/accelerator/OPERATOR_METHOD.md) |
| Layer0/1/2-5 历史单 IP | 各自目录中的 C/C++ testbench 和 `run_hls.tcl` |

## 当前目标器件边界

历史 Layer0/1/2-5 主要针对 Kintex-7 `xc7k325t`；当前独立 IP 也保留 VC707 `xc7vx485t` 结果。候选目标为 ZU7EV `xczu7ev-ffvc1156-2-e`，ZU9EG 作容量备选；服务器已安装并由 Vivado 查询确认 MPSoC part 支持。ZU7EV hierarchy 有 synthesis 资源报告，但 hold 未闭合且没有 PS/DDR shell、placement/routing 或集成 RTL co-sim。不得跨器件或跨 top 累加资源，也不得把 HLS/综合目标周期称为板上结果。

查看所有摘要：[主线硬件证据](stage1_ifan_c8_r2/HARDWARE_EVIDENCE.md)。
