#!/usr/bin/env python3
"""Plot the archived internal ablations; read every value from primary evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    data_path = args.archive / "results.json"
    results = json.loads(data_path.read_text())
    data = results["experiments"]
    conv_keys = ("conv_indexed", "conv_geometry", "conv_cached_p1", "conv_cached_p2")
    for key in conv_keys + ("maba_fp32", "maba_fixed", "temporal_o2_rtl"):
        assert data[key]["status"] == "passed", key
    older = args.archive.parent / "r1_temporal_norm_task1/folded_afterfix_20261120/csynth.xml"
    root = ET.parse(older).getroot()
    o1_hls = int(root.find(".//Worst-caseLatency").text)
    # Parse the primary O1 RTL report rather than copying a prose summary.
    o1_report = args.archive.parent / "r1_temporal_norm_task1/folded_afterfix_20261120/ifan_r1_temporal_norm_top_cosim.rpt"
    import re
    match = re.search(r"\|\s*Verilog\s*\|\s*Pass\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)", o1_report.read_text())
    assert match, "O1 RTL identity changed; recheck the original report"
    o1_rtl_max = int(match.group(3))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.hashsalt": "ifan-thesis-supplement-20261128"})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    colors = ["#64748b", "#2563eb", "#0f766e", "#d97706"]
    labels = ["Index table", "Geometry", "Cache P1", "Cache P2"]
    values = np.array([data[k]["HLS_cycles"] for k in conv_keys]) / 1e6
    bars = axes[0, 0].bar(labels, values, color=colors, width=0.62)
    axes[0, 0].bar_label(bars, fmt="%.3f", padding=3)
    axes[0, 0].set(title="(a) ConvIco address / cache ablation", ylabel="HLS cycles per window (million)")
    axes[0, 0].set_ylim(0, 5.6)
    positions = np.arange(4)
    for offset, metric, color in ((-0.18, "LUT", "#2563eb"), (0.18, "BRAM18K", "#d97706")):
        ratios = [data[k][metric] / data["conv_indexed"][metric] for k in conv_keys]
        axes[0, 1].bar(positions + offset, ratios, 0.34, color=color, label=metric)
    axes[0, 1].axhline(1, color="#475569", linestyle="--", linewidth=0.8)
    axes[0, 1].set_xticks(positions, labels)
    axes[0, 1].set(title="(b) ConvIco resource tradeoff", ylabel="Normalized to index-table baseline", ylim=(0, 1.6))
    axes[0, 1].legend(frameon=False)
    metrics = ("LUT", "FF", "DSP", "BRAM18K", "HLS_cycles")
    positions = np.arange(len(metrics))
    axes[1, 0].bar(positions - 0.18, np.ones(len(metrics)), 0.34, color="#64748b", label="FP32 residency")
    ratios = [data["maba_fixed"][key] / data["maba_fp32"][key] for key in metrics]
    bars = axes[1, 0].bar(positions + 0.18, ratios, 0.34, color="#0f766e", label="Fixed residency")
    axes[1, 0].bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axes[1, 0].set_xticks(positions, ["LUT", "FF", "DSP", "BRAM18", "Cycles"])
    axes[1, 0].set(title="(c) MABA: identical fixed arithmetic", ylabel="Normalized to FP32-resident baseline", ylim=(0, 1.35))
    axes[1, 0].legend(frameon=False, loc="upper right", fontsize=9)
    positions = np.arange(2)
    o2 = data["temporal_o2_rtl"]
    axes[1, 1].bar(positions - 0.18, np.array([o1_hls, o2["HLS_cycles"]]) / 1e6,
                   0.34, color="#2563eb", label="HLS worst case")
    axes[1, 1].bar(positions + 0.18,
                   np.array([o1_rtl_max, o2["RTL_latency_min_avg_max"][2]]) / 1e6,
                   0.34, color="#d97706", label="RTL max (two windows)")
    axes[1, 1].set_xticks(positions, ["Temporal O1", "Temporal O2"])
    axes[1, 1].set(title="(d) Temporal/LN channel parallelism", ylabel="Cycles per window (million)", ylim=(0, 1.1))
    axes[1, 1].legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e2e8f0", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("IFAN-Edge PL internal ablations", fontsize=15, y=0.99)
    fig.text(0.5, 0.015, "ZU7EV; 5 ns constraint; C8/T6. Standalone HLS / RTL evidence; no board measurements.",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=2)
    output = args.archive / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "pl_internal_ablations.svg", metadata={"Date": None})
    fig.savefig(output / "pl_internal_ablations.pdf", metadata={"CreationDate": None, "ModDate": None})
    if args.preview:
        fig.savefig(args.preview, dpi=140)
    write = {"results_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
             "o1_csynth_sha256": hashlib.sha256(older.read_bytes()).hexdigest(),
             "o1_rtl_summary_sha256": hashlib.sha256(o1_report.read_bytes()).hexdigest(),
             "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / "figure_sources.json").write_text(json.dumps(write, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
