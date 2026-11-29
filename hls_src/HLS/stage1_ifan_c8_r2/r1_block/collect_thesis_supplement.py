#!/usr/bin/env python3
"""Collect primary HLS reports and reproducible internal-ablation evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET


EXPERIMENTS = ("conv_indexed", "conv_geometry", "conv_cached_p1", "conv_cached_p2",
               "maba_fp32", "maba_fixed", "temporal_o2_rtl",
               "maba_controls_exact", "cached_chain_o1_parallel")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def metrics(path):
    root = ET.parse(path).getroot()
    get = lambda key: root.find(".//" + key).text
    assert get("Part") == "xczu7ev-ffvc1156-2-e"
    assert float(get("TargetClockPeriod")) == 5
    return {"LUT": int(get("LUT")), "FF": int(get("FF")),
            "DSP": int(get("DSP")), "BRAM18K": int(get("BRAM_18K")),
            "HLS_cycles": int(get("Worst-caseLatency")),
            "estimated_clock_ns": float(get("EstimatedClockPeriod")),
            "report_sha256": sha256(path)}


def compare_outputs(root, baseline, candidate, count):
    left = {p.name: sha256(p) for p in (root / baseline / "outputs").glob("*.bin")}
    right = {p.name: sha256(p) for p in (root / candidate / "outputs").glob("*.bin")}
    assert len(left) == len(right) == count, (baseline, candidate, len(left), len(right))
    assert left == right, (baseline, candidate, "output mismatch")
    return {"baseline": baseline, "candidate": candidate, "files": count,
            "byte_identical": True, "output_sha256": left}


def row(name, values):
    keys = ("LUT", "FF", "DSP", "BRAM18K", "HLS_cycles")
    return "| " + name + " | " + " | ".join("{:,}".format(values[k]) for k in keys) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    archive = args.archive.resolve()
    archive.mkdir(parents=True, exist_ok=True)
    results = {"date": "2026-11-28", "part": "xczu7ev-ffvc1156-2-e",
               "clock_target_ns": 5, "tool": "Vitis HLS 2024.2",
               "scope": "PL internal ablations; no integrated RTL, PS or board measurement",
               "external_run_root": str(args.runs.resolve()), "experiments": {}, "comparisons": []}
    manifests = {}
    for name in EXPERIMENTS:
        directory = args.runs / name
        path = directory / "run_manifest.json"
        if not path.is_file():
            results["experiments"][name] = {"status": "missing"}
            continue
        manifest = json.loads(path.read_text())
        manifests[name] = manifest
        destination = archive / name
        destination.mkdir(exist_ok=True)
        for obsolete in ("functional_summary.log", "warnings.log", "controls.log"):
            old = destination / obsolete
            if old.is_file():
                old.unlink()
        shutil.copy2(str(path), str(destination / path.name))
        entry = {"status": manifest["status"], "scope": manifest["scope"]}
        results["experiments"][name] = entry
        if manifest["status"] != "passed":
            continue
        reports = list(directory.glob("*/sol1/syn/report/csynth.xml"))
        if name not in ("maba_controls_exact", "cached_chain_o1_parallel"):
            assert len(reports) == 1, (name, "missing/ambiguous primary synthesis report")
        if reports:
            assert len(reports) == 1
            entry.update(metrics(reports[0]))
            shutil.copy2(str(reports[0]), str(destination / "csynth.xml"))
        logs = list(directory.glob("*.console.log")) + list(directory.glob("recording_*.csim.log"))
        selected = []
        warnings = []
        for log in logs:
            contents = log.read_text(errors="replace")
            if "All loop constraints were NOT satisfied" in contents:
                entry["loop_constraints_satisfied"] = False
            elif "All loop constraints were satisfied" in contents:
                entry["loop_constraints_satisfied"] = True
            for line in contents.splitlines():
                if line.startswith("WARNING:"):
                    warnings.append(line)
                if line.startswith(("CONV ", "R1_CONVICO_SUMMARY", "TEMP_NORM ",
                                    "R1_TEMP_NORM_SUMMARY", "CASE ", "SUMMARY ",
                                    "LAYERNORM_EDGE_CASES", "WINDOW ", "RESET_REPLAY ",
                                    "SHARED_R1_MABA_SUMMARY")) or "co-simulation finished:" in line:
                    selected.append(line)
        if selected:
            (destination / "functional_summary.txt").write_text("\n".join(selected) + "\n")
        errors = [float(m.group(1)) for line in selected
                  for m in [re.search(r"max_abs=([0-9.eE+-]+)", line)] if m]
        if errors:
            entry["functional_max_abs"] = max(errors)
        entry["raw_log_sha256"] = {p.name: sha256(p) for p in logs}
        if warnings:
            (destination / "warnings.txt").write_text("\n".join(warnings) + "\n")
        if name == "temporal_o2_rtl":
            report = next(directory.glob("*/sol1/sim/report/*_cosim.rpt"))
            text = report.read_text()
            match = re.search(r"\|\s*Verilog\s*\|\s*Pass\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)", text)
            assert match, "RTL report is not Pass"
            entry["RTL_latency_min_avg_max"] = list(map(int, match.groups()))
            shutil.copy2(str(report), str(destination / "cosim.rpt"))
            transaction = next(directory.glob("*/sol1/sim/report/verilog/result.transaction.rpt"))
            shutil.copy2(str(transaction), str(destination / "result.transaction.rpt"))
        if name == "maba_controls_exact":
            text = (directory / "controls.log").read_text()
            assert "MABA_RESIDENCY_CONTROLS bit_exact=1" in text
            shutil.copy2(str(directory / "controls.log"), str(destination / "controls.txt"))
            shutil.copy2(str(directory / "build_command.json"), str(destination / "build_command.json"))
        if name == "cached_chain_o1_parallel":
            entry["doa"] = json.loads((directory / "doa_report.json").read_text())
            entry["cache_comparison"] = json.loads((directory / "cache_comparison.json").read_text())
            assert entry["doa"]["frames"] == 227 and entry["doa"]["max_abs_coord"] <= 5e-4
            assert len(entry["cache_comparison"]) == 39
            assert all(x["identical_to_uncached"] for x in entry["cache_comparison"])
            for filename in ("doa_report.json", "cache_comparison.json"):
                shutil.copy2(str(directory / filename), str(destination / filename))

    done = lambda n: results["experiments"][n]["status"] == "passed"
    for candidate in ("conv_geometry", "conv_cached_p1", "conv_cached_p2"):
        if done("conv_indexed") and done(candidate):
            # All ConvIco variants use identical compute source and input files.
            for relative in ("full_stage1_legacy/ifan_stage1_engines.cpp", "r1_block/test_ifan_r1_convico.cpp"):
                assert manifests["conv_indexed"]["source_sha256"][relative] == manifests[candidate]["source_sha256"][relative]
            assert manifests["conv_indexed"]["fixture_sha256"] == manifests[candidate]["fixture_sha256"]
            results["comparisons"].append(compare_outputs(args.runs, "conv_indexed", candidate, 20))
    if done("maba_fp32") and done("maba_fixed"):
        for relative in ("feature_maba/accelerator/maba_ps_pl_top.cpp", "feature_maba/accelerator/maba_fixed_window.cpp", "feature_maba/accelerator/maba_fixed_types.hpp"):
            assert manifests["maba_fp32"]["source_sha256"][relative] == manifests["maba_fixed"]["source_sha256"][relative]
        assert manifests["maba_fp32"]["fixture_sha256"] == manifests["maba_fixed"]["fixture_sha256"]
        results["comparisons"].append(compare_outputs(args.runs, "maba_fp32", "maba_fixed", 4))
    complete = all(done(n) for n in EXPERIMENTS)
    results["status"] = "complete" if complete else "incomplete"
    write_json(archive / "results.json", results)
    fields = ("experiment", "status", "scope", "LUT", "FF", "DSP", "BRAM18K",
              "HLS_cycles", "estimated_clock_ns", "RTL_min", "RTL_avg", "RTL_max")
    with (archive / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, entry in results["experiments"].items():
            record = {key: entry.get(key, "") for key in fields}
            record["experiment"] = name
            for key, value in zip(("RTL_min", "RTL_avg", "RTL_max"), entry.get("RTL_latency_min_avg_max", [])):
                record[key] = value
            writer.writerow(record)

    lines = ["# PL 内部消融与验证补充（2026-11-28）", "",
             "固定 PHAT-only B0，checkpoint SHA-256 `00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13`。",
             "Vitis HLS 2024.2；ZU7EV `xczu7ev-ffvc1156-2-e`；目标周期 5 ns；C8/T6。",
             "本轮只评价 PL 仿真与综合，不包含 PS、板级测量或集成 RTL。所有资源来自独立 top 的 CSynth XML，不求和作为整链资源。", "",
             "## 实验设计", "",
             "1. ConvIco：恢复通用 runtime 展开索引的受控基线、几何寻址、窗口缓存 P1、缓存 P2。展开索引版使用仓库现有stage_ico_main_weight_tile重建原始索引表达，是11/28新生成的对照，不冒充历史已综合top。固定输入18/4、权重20/4、累加40/18与输出24/8；索引组仅改变地址来源，缓存/并行组另行分步比较。五个 block × 四窗逐项对齐，并比较各版完整输出的 SHA-256。",
             "2. MABA：保持同一个四 lane 定点计算引擎、epsilon=1e-5和方差工作格式，仅切换跨窗口 FP32/定点驻留表示。FP32 基线在调用间保存 float state/history/raw weights，每次转入同一个定点引擎；优化版保留量化 state/history/weights，reset 时装载权重。它不是 FP32 算术模型。两版均运行四个103帧场景，并做字节级输出对照。",
             "3. Temporal O2：对已有 corrected O2 候选执行 fusion0 连续两个六帧窗口的 Verilog co-sim；保留实际 RTL 事务周期。",
             "4. 缓存 P2 + corrected Temporal O1 + MABA4：三录音227帧/39窗回归，覆盖reset、valid=0、4/1帧尾窗，并用冻结readout复核DOA。录音之间互相reset，可独立运行；同一录音内部严格串行保持历史。并行仅缩短软件仿真等待，不作为硬件吞吐收益。", "",
             "## 本轮结果", "",
             "| 独立 IP 配置 | LUT | FF | DSP | BRAM18K | HLS cycles/window |",
             "|---|---:|---:|---:|---:|---:|"]
    labels = {"conv_indexed": "ConvIco runtime 展开索引 P1", "conv_geometry": "ConvIco 几何寻址 P1",
              "conv_cached_p1": "ConvIco 几何寻址 + 缓存 P1", "conv_cached_p2": "ConvIco 几何寻址 + 缓存 P2",
              "maba_fp32": "MABA FP32 驻留 / 定点计算", "maba_fixed": "MABA 定点驻留 / 相同定点计算",
              "temporal_o2_rtl": "Temporal/LN corrected O2"}
    for name, label in labels.items():
        values = results["experiments"][name]
        if "LUT" in values:
            lines.append(row(label, values))
    if done("conv_indexed") and done("conv_geometry"):
        a, b = [results["experiments"][n] for n in ("conv_indexed", "conv_geometry")]
        lines += ["", "几何寻址相对 runtime 展开索引：HLS 周期减少 {:.2f}%（{:.3f}× 周期改善），LUT 减少 {:.3f}%；DSP、BRAM 不变。索引表原为AXI参数，不是331,776-byte片上BRAM，不能把表示容量比当作BRAM节省比。该 baseline 的索引与权重共用 gmem1，收益与这个端口/调度选择有关；不外推为所有索引缓存架构的固定倍率。".format(
            (a["HLS_cycles"]-b["HLS_cycles"])/a["HLS_cycles"]*100, a["HLS_cycles"]/b["HLS_cycles"], (a["LUT"]-b["LUT"])/a["LUT"]*100),
            "", "展开索引版存在目标II未满足的调度警告，几何寻址版满足本次loop约束；实际调度周期已包含在表中，不把请求II=1当作实现结果。警告摘要与原始日志SHA随报告保存。"]
    if done("maba_fp32") and done("maba_fixed"):
        a, b = [results["experiments"][n] for n in ("maba_fp32", "maba_fixed")]
        lines += ["", "定点驻留相对FP32驻留：LUT减少 {:.2f}%、FF减少 {:.2f}%、BRAM18K减少 {:.2f}%、HLS周期减少 {:.2f}%；DSP不变。四场景输出逐字节一致，LN常量/近常量/高方差用例均通过。FP32基线包含格式转换和工作缓冲，因此这是驻留表示及转换调度的整体取舍，不把全部BRAM差值归为单纯位宽比例。".format(
            *[(a[k]-b[k])/a[k]*100 for k in ("LUT", "FF", "BRAM18K", "HLS_cycles")])]
    if done("temporal_o2_rtl"):
        v = results["experiments"]["temporal_o2_rtl"]["RTL_latency_min_avg_max"]
        error = results["experiments"]["temporal_o2_rtl"]["functional_max_abs"]
        lines += ["", "Temporal O2 Verilog co-sim Pass：两窗 latency min/avg/max = {:,}/{:,}/{:,} cycles，transaction 0/1 见原报告；max C/RTL node error `{:.6g}`。它仍是独立 fusion0 IP，未进入已归档的 O1 hierarchy。".format(*(v + [error]))]
    if done("maba_controls_exact"):
        lines += ["", "MABA原生HLS类型控制测试通过：两版字节级一致、valid=0不推进状态、4/1帧尾窗为零、reset重放一致、非reset权重变化被忽略而reset后生效。"]
    chain = results["experiments"]["cached_chain_o1_parallel"]
    if done("cached_chain_o1_parallel"):
        doa = chain["doa"]
        lines += ["", "缓存P2整链数值回归通过：227帧/39窗，DOA最大坐标误差 `{:.9g}`、RMSE `{:.9g}`，最大角差 `{:.7g}°`。39份MABA输出与11/20无缓存参考逐字节一致；这是软件CSim，不是整链RTL或硬件时延。".format(doa["max_abs_coord"], doa["coord_rmse"], doa["max_angle_deg"])]
    else:
        lines += ["", "缓存P2整链数值回归状态：`{}`；尚不作为已通过结果。".format(chain["status"])]
    if (archive / "figures/pl_internal_ablations.svg").is_file():
        lines += ["", "![PL内部消融](figures/pl_internal_ablations.svg)", "",
                  "[论文图PDF](figures/pl_internal_ablations.pdf)。图由plot_thesis_supplement.py读取本轮汇总和O1原始报告生成，数据身份见figures/figure_sources.json。"]
    lines += ["", "## 证据边界与复现", "",
              "本轮没有重做集成BD、布局布线或多IP RTL；已有O1 hierarchy的hold/IOB限制继续保留。ConvIco与MABA新增基线的周期为HLS估计；不能与另版RTL周期混比。", "",
              "运行器：`r1_block/run_thesis_supplement.py EXPERIMENT --output /new/run/path`；实验名见`--help`。cached_chain可加`--parallel-recordings`；maba_controls为原生控制测试。所有运行使用独立源码快照、宏和输入哈希；禁止覆盖旧目录。", "",
              "以下命令从stage1_ifan_c8_r2目录执行，supplement_runs必须为新的运行根目录；运行器会自行加载Vitis设置。", "",
              "```bash",
              "supplement_runs=/mnt/disk2/cmm/IFAN_Edge_outputs/thesis_supplement_new",
              "for experiment in conv_indexed conv_geometry conv_cached_p1 conv_cached_p2 maba_fp32 maba_fixed temporal_o2_rtl; do",
              '  python3 r1_block/run_thesis_supplement.py "$experiment" --output "$supplement_runs/$experiment"',
              "done",
              'python3 r1_block/run_thesis_supplement.py maba_controls --output "$supplement_runs/maba_controls_exact"',
              'python3 r1_block/run_thesis_supplement.py cached_chain --parallel-recordings --output "$supplement_runs/cached_chain_o1_parallel"',
              "```", "",
              "收集器：`r1_block/collect_thesis_supplement.py --runs /run/root --archive /archive/path`；默认要求全部九项完成。[results.json](results.json)和[results.csv](results.csv)为机器可读汇总，各子目录保存manifest、primary XML、功能摘要及RTL报告。生成项目与波形保留在manifest中的外部运行目录。", "",
              "本轮汇总状态：**{}**。".format(results["status"]), ""]
    (archive / "RESULTS.md").write_text("\n".join(lines))
    checksums = [sha256(p) + "  " + str(p.relative_to(archive)) for p in sorted(archive.rglob("*"))
                 if p.is_file() and p.name != "SHA256SUMS"]
    (archive / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
    print(json.dumps({"status": results["status"], "archive": str(archive),
                      "passed": sum(done(n) for n in EXPERIMENTS), "total": len(EXPERIMENTS)}))
    return 0 if complete or args.allow_incomplete else 1


if __name__ == "__main__":
    raise SystemExit(main())
