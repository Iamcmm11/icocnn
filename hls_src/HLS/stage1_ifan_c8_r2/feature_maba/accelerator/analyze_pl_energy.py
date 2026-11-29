"""Build a traceable PL latency/power assessment; never invent GPU results."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CHECKPOINT_SHA256 = "00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13"
SOURCES = {
    "conv_original": "r1_convico_task1/reports/csynth.xml",
    "conv_cached_p1": "integrated_zu7ev_pingpong_bram_synth_20261118/reports/conv_cache_p1_csynth.xml",
    "conv_cached_p2": "integrated_zu7ev_p2_pingpong_bram_synth_20261119/reports/conv_cache_p2_csynth.xml",
    "temporal_unfolded": "r1_temporal_norm_task1/reports/csynth.xml",
    "temporal_folded": "r1_temporal_norm_task1/folded_afterfix_20261120/csynth.xml",
    "maba_l2": "zynq_maba_candidate_synth/zu7ev_ffvc1156_2e_l2/csynth.xml",
    "maba_l4": "zynq_maba_candidate_synth/zu7ev_ffvc1156_2e_l4/csynth.xml",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def report_cell(text, label):
    match = re.search(r"^\|\s*" + re.escape(label) + r"\s*\|\s*([^|]+)\|", text, re.M)
    if match is None:
        raise ValueError(f"Missing report field: {label}")
    return match.group(1).strip()


def read_power(path):
    text = path.read_text()
    return {"source": str(path.resolve()), "sha256": sha256(path),
            "total_on_chip_w": float(report_cell(text, "Total On-Chip Power (W)")),
            "dynamic_w": float(report_cell(text, "Dynamic (W)")),
            "device_static_w": float(report_cell(text, "Device Static (W)")),
            "io_w": float(report_cell(text, "I/O")),
            "confidence": report_cell(text, "Confidence Level"),
            "ambient_c": float(report_cell(text, "Ambient Temp (C)")),
            "airflow_lfm": float(report_cell(text, "Airflow (LFM)")),
            "implementation_confidence": report_cell(text, "Design implementation state")}


def read_node(path, windows=39, target_period_ns=5.0):
    root = ET.parse(path).getroot()
    if root.findtext("UserAssignments/Part") != "xczu7ev-ffvc1156-2-e":
        raise ValueError(f"Unexpected target part: {path}")
    period = float(root.findtext("UserAssignments/TargetClockPeriod"))
    if period != target_period_ns:
        raise ValueError(f"Unexpected target period: {path}")
    cycles = int(root.findtext("PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency"))
    resources = root.find("AreaEstimates/Resources")
    return {"source": str(path.resolve()), "sha256": sha256(path),
            "hls_worst_cycles_per_window": cycles,
            "target_clock_period_ns": period, "windows": windows,
            "hypothetical_227_frame_time_s": cycles * windows * period * 1e-9,
            "resources": {key: int(resources.findtext(key)) for key in ("LUT", "FF", "DSP", "BRAM_18K")}}


def energy_break_even(gpu_energy_j, pl_time_s, gain=1.0):
    if min(gpu_energy_j, pl_time_s, gain) <= 0:
        raise ValueError("Energy, time and gain must be positive")
    return gpu_energy_j / (pl_time_s * gain)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--power-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hierarchy-dir", type=Path,
                        default=ARTIFACTS / "integrated_zu7ev_p2_temporal_o1_synth_20261120")
    parser.add_argument("--dcp", type=Path, default=None,
                        help="synthesized checkpoint used for the power scan; defaults to hierarchy-dir/integrated_synth.dcp")
    args = parser.parse_args()
    hierarchy_dir = args.hierarchy_dir.resolve()
    dcp = (args.dcp or (hierarchy_dir / "integrated_synth.dcp")).resolve()
    hierarchy_report = hierarchy_dir / "reports" / "utilization.rpt"
    assumptions_file = args.power_dir / "assumptions.txt"
    if not assumptions_file.is_file():
        assumptions_file = args.power_dir / "../assumptions.txt"
    if not assumptions_file.is_file():
        assumptions_file = hierarchy_dir / "assumptions.txt"
    if not dcp.is_file():
        raise FileNotFoundError(f"Missing synthesized checkpoint: {dcp}")
    if not hierarchy_report.is_file():
        raise FileNotFoundError(f"Missing hierarchy resource report: {hierarchy_report}")
    dcp_sha256 = sha256(dcp)
    if assumptions_file.is_file():
        assumption_text = assumptions_file.read_text()
        checkpoint_line = next((line.split("=", 1)[1].strip() for line in assumption_text.splitlines()
                                if line.startswith("checkpoint=")), None)
        if checkpoint_line:
            checkpoint_path = Path(checkpoint_line)
            if checkpoint_path.is_file() and sha256(checkpoint_path) != dcp_sha256:
                raise ValueError("Power assumptions checkpoint does not match --dcp")
    nodes = {name: read_node(ARTIFACTS / relative) for name, relative in SOURCES.items()}
    powers = []
    for tag, toggle in (("6p25", 6.25), ("12p5", 12.5), ("25p0", 25.0)):
        entry = read_power(args.power_dir / f"power_toggle_{tag}.rpt")
        entry["input_toggle_percent"] = toggle
        powers.append(entry)
    hls = {key: value["hls_worst_cycles_per_window"] for key, value in nodes.items()}
    total_cycles = 39 * (5 * (hls["conv_cached_p2"] + hls["temporal_folded"]) + hls["maba_l4"])
    time_s = total_cycles * 5e-9
    phases = {"5x ConvIco P2": 5 * hls["conv_cached_p2"],
              "5x Temporal/LN folded": 5 * hls["temporal_folded"], "MABA L4": hls["maba_l4"]}
    hierarchy_identity = {"directory": str(hierarchy_dir),
                          "resources_report": str(hierarchy_report.resolve()),
                          "resources_report_sha256": sha256(hierarchy_report),
                          "dcp": str(dcp), "dcp_sha256": dcp_sha256,
                          "power_assumptions": str(assumptions_file.resolve()) if assumptions_file.is_file() else None}
    report = {"schema": 2, "checkpoint_sha256": CHECKPOINT_SHA256, "frames": 227, "windows": 39,
              "status": "synthesis_vectorless_sensitivity_only", "nodes": nodes, "power_sensitivity": powers,
              "integrated_hierarchy_identity": hierarchy_identity,
              "cycle_model_temporal_source": "corrected O1, source SHA256 recorded with folded_afterfix_20261120",
              "power_hierarchy_temporal_source": "corrected O1 P2 hierarchy; resources and power from same synthesis snapshot",
              "standalone_cycle_sum": {"cycles": total_cycles, "hypothetical_time_s_at_200mhz": time_s,
                                       "phase_fraction": {key: value / sum(phases.values()) for key, value in phases.items()}},
              "gpu_gtx1650_measurement": None, "fpga_board_measurement": None,
              "gpu_speedup": None, "energy_efficiency_ratio": None,
              "limitations": ["5 ns is a target; hold closure and routed clock absent",
                              "Standalone-IP cycle sum is not integrated transaction latency",
                              "Power uses vectorless input activity, no workload SAIF, no duty-cycle schedule",
                              "External wrapper IO exceeds device capacity; no deployable pinout",
                              "Power excludes running PS, external DDR, regulators and host",
                              "Input toggle sweep is not a conservative range or a statistical confidence interval",
                              "Clock trees are not inserted; synthesized clock power is not a board-clock estimate"]}
    original = hls["conv_original"]
    lines = ["# PL 节点与能耗评估（2026-11-20）", "",
             "主口径：同精度验收门限、同输入输出边界下，同时报告时延、资源和能耗。GPU使用FP32，PL保留已验证定点格式。当前先完成 PL 节点与 PL 子链；PS 前后端不计入此表。", "",
             f"冻结 B0 checkpoint：`{CHECKPOINT_SHA256}`。工作量为三段录音 227 帧、39 窗。", "",
             "## 已有节点证据", "",
             "以下由归档 CSynth XML 读取，时间按 5 ns 目标周期换算，不是上板结果。", "",
             "| 节点 | HLS cycles/window | 39窗理论时间 (ms) | LUT | DSP | BRAM18K |", "|---|---:|---:|---:|---:|---:|"]
    for name, node in nodes.items():
        r = node["resources"]
        lines.append(f"| {name} | {node['hls_worst_cycles_per_window']:,} | {node['hypothetical_227_frame_time_s'] * 1000:.3f} | {r['LUT']:,} | {r['DSP']} | {r['BRAM_18K']} |")
    lines += ["", f"ConvIco 原版→缓存P2 的 HLS 周期改善为 **{original / hls['conv_cached_p2']:.3f}×**。",
              "各行是独立 IP 资源，不相加冒充集成资源。", "", "## 当前集成设计功耗假设扫描", "",
             "Vivado 2024.2，ZU7EV，综合后 P2 feature-BRAM hierarchy；不是布局布线后结果。资源、切换率功耗均来自 11/20 corrected O1 hierarchy；周期预算使用匹配的 standalone HLS O1 reports。功耗仍为 vectorless synthesis estimate，不能与该周期相乘声称实测能量。", "",
              "| 外部输入 toggle 假设 | 片上总功率 (W) | 动态 (W) | 器件静态 (W) | 外露I/O (W) |", "|---|---:|---:|---:|---:|"]
    for p in powers:
        lines.append(f"| {p['input_toggle_percent']}% | {p['total_on_chip_w']:.3f} | {p['dynamic_w']:.3f} | {p['device_static_w']:.3f} | {p['io_w']:.3f} |")
    lines += ["", f"同一 hierarchy DCP SHA-256：`{dcp_sha256}`；utilization report SHA-256：`{sha256(hierarchy_report)}`。",
              "功耗报告与资源报告来自同一 corrected O1 hierarchy；其文件身份另存于 `summary.json`。",
              "", "工具总体 confidence 为 Medium，但 design implementation state 的 confidence 为 Low。",
              "输入概率0.5、reset不触发、内部活动由vectorless传播。默认环境25°C、250 LFM风量和中等散热器，尚未对应目标板。",
              "窄范围只反映外部输入活动假设变化，不能当成真实推理功耗区间。尚未插入真实时钟树，Clocks <0.001W也不能当成实现后时钟功耗。",
              "临时wrapper有530/360 IOB，未接PS shell；表中功率含外露IO，未含实际PS/DDR/板级电源。", "",
              "因此不把这个功率表乘以串行周期预算，写成已验证的J/227帧或GPU能效比。", "",
              "## 串行周期预算与下一优化对象", "",
              f"`39 × [5 × ({hls['conv_cached_p2']:,} + {hls['temporal_folded']:,}) + {hls['maba_l4']:,}] = {total_cycles:,} cycles`。",
              f"5ns下为 **{time_s:.6f}s/227帧**。这忽略集成仲裁、DMA和启动开销，尾窗仍按完整六帧计。", "",
              "| 阶段 | 拼接周期占比 |", "|---|---:|"]
    for name, value in phases.items():
        lines.append(f"| {name} | {value / sum(phases.values()) * 100:.2f}% |")
    lines += ["", "Temporal/LN 已成为最大计算预算项。优先研究其MAC复用、片上读取和与ConvIco的流式衔接；增加MABA lane不能解决大部分周期。", "",
              "## 用能量门槛约束后续工作", "",
              "同边界下 `E = ∫P(t)dt`，`GPU能效收益 = E_GPU / E_PL`。要节能1.2倍：", "",
              "```text", "P_PL_avg <= E_GPU / (1.2 × T_PL)", "```", "",
              "目前E_GPU和实现后T_PL都未测，因此没有GTX1650或板级能效结论。下面只是代数例子，不是1650性能估计：",
              f"若GPU同边界平均40W、耗时50ms，则E_GPU=2J；假设PL时间为{time_s:.6f}s，",
              f"节能1.2倍要求同边界PL平均功率≤{energy_break_even(2, time_s, 1.2):.3f}W。低瓦数并不自动等于低能耗。", "",
              "当前GPU与FPGA功率边界不同，不能用本页片上3.xW替代上述同边界PL平均功率。", "",
              "## 执行顺序", "",
              "1. 用真实GTX1650运行节点功率脚本；同样的227帧、冻结权重、同步输入输出，先记录ConvIco、Temporal/LN、MABA。",
              "2. 维持节点内原版/优化版周期与资源对照；先压缩Temporal/LN周期并验证误差，再做整合。",
              "3. 完成集成RTL事务、时序实现；取得真实顺序调度的SAIF，重新估计功耗。",
              "4. 有板后测同电源边界的功率轨迹、J/frame和J/227帧，最后判断时延与能效收益。", "",
              "原始功率报告、源码身份和可复现命令见同目录；主方法见[PL/GPU比较方法](../../../../PL_GPU_COMPARISON_METHOD.md)。"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "RESULTS.md").write_text("\n".join(lines) + "\n")
    reports_out = args.output_dir.resolve() / "vivado_reports"
    reproduce = ["Run from the IFAN-Edge HLS workspace with Vitis/Vivado 2024.2 available:",
                 "", "```bash", "source /mnt/disk2/cmm/IFAN_Edge_outputs/amd_install/vitis/2024.2/settings64.sh",
                 f"vivado -mode batch -source r1_block/report_pl_power.tcl -tclargs {dcp} {reports_out}",
                 f"python feature_maba/accelerator/analyze_pl_energy.py --power-dir {reports_out} \\",
                 f"  --hierarchy-dir {hierarchy_dir} --dcp {dcp} \\",
                 f"  --output-dir {args.output_dir.resolve()}", "```", "",
                 f"Power reports were generated from DCP SHA-256 `{dcp_sha256}`."]
    (args.output_dir / "REPRODUCE.txt").write_text("\n".join(reproduce) + "\n")
    print(json.dumps({"power_total_w": [p["total_on_chip_w"] for p in powers],
                      "cycle_budget_s": time_s, "phase_fraction": report["standalone_cycle_sum"]["phase_fraction"]}, indent=2))


if __name__ == "__main__":
    main()
