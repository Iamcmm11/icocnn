"""Produce thesis tables from the frozen IFAN predictions and the CPU comparison."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from IFAN_Edge.scripts.run_locata_thesis_comparison import (
    FROZEN, HOP, MODES, MODELS, OUTPUTS, RATE, WINDOW, IfanRunner, digest, read_json, write_json,
)


PAPER_A = [
    ("SRP-PHAT", 9.93, 7.46, 1.34, 1.22),
    ("Pruned GCC+OPAST", 6.76, 6.04, 5.41, 4.61),
    ("Dynamic-Pruning Ours-24", 6.16, 5.11, 5.10, 4.12),
]
SOURCE_DYNAMIC = "https://www.mdpi.com/1424-8220/26/13/4281"
SOURCE_NEURAL = "https://lirias.kuleuven.be/retrieve/87a645c7-fa3a-449d-9070-c40304750906"
LITERATURE = [
    ("Neural-SRP SimSW", "NAO 12ch", "Tasks 1/3/5 合并", "三维，原文标 RMSAE", "4.70°", "~920,000", SOURCE_NEURAL),
    ("Cross3D-Edge-Medium（16×32）", "NAO 12ch", "dev Task 3，3 段", "定位 MAE", "6.22°", "199,844",
     "https://arxiv.org/pdf/2503.02046#page=21"),
    ("TF-Mamba", "DICIT 2ch", "Tasks 3/5 合并", "180° 方位 MAE", "3.20°", "~1,800,000",
     "https://www.isca-archive.org/interspeech_2025/xiao25_interspeech.pdf"),
    ("GAMF-H", "NAO 8ch 子阵列", "Task 1，16 段", "球面 MAE", "3.76°", "—",
     "https://arxiv.org/html/2609.34216v1#S3"),
]


def csv_out(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(columns, rows):
    return "\n".join(
        ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def angles(predicted, target):
    """Return unsigned azimuth, elevation and full spherical separation in degrees."""
    az = np.arctan2(predicted[:, 1], predicted[:, 0]) - np.arctan2(target[:, 1], target[:, 0])
    az = np.abs(np.arctan2(np.sin(az), np.cos(az)))
    el = np.abs(np.arcsin(np.clip(predicted[:, 2], -1, 1)) - np.arcsin(np.clip(target[:, 2], -1, 1)))
    sphere = np.arctan2(np.linalg.norm(np.cross(predicted, target), axis=-1),
                        np.einsum("ij,ij->i", predicted, target))
    return np.rad2deg(np.column_stack((az, el, sphere)))


def archived_results():
    import torch
    from utils import cart2sph

    source32 = OUTPUTS / "f1_c32_reference_scratch80_20261218/locata"
    source8 = OUTPUTS / "locata_history_c8_pre_maba_replay_20261218"
    saved8 = torch.load(source8 / "predictions.pt", map_location="cpu", weights_only=False)
    reference = {
        MODELS[0]: read_json(source32 / "unified_summary.json")["F1_C32_last80"],
        MODELS[1]: read_json(source8 / "verification.json")["summary"],
    }
    values = defaultdict(dict)
    for rec, c8 in saved8.items():
        c32 = torch.load(source32 / "predictions/F1_C32_last80" / (rec + ".pt"),
                         map_location="cpu", weights_only=False)
        if (not all(torch.equal(c32[k], c8[k]) for k in ("doa", "fraction", "time"))
                or any(c32[k] != c8[k] for k in ("input_sha256", "scoring_start"))):
            raise ValueError(f"Archived predictions are not paired: {rec}")
        for name, data in zip(MODELS[:2], (c32, c8)):
            xyz = data["prediction"].reshape(-1, 3)
            # Preserve the historical coordinate conversion for the archived data.
            pred = cart2sph(xyz).double().numpy()
            target = data["doa"].double().numpy().reshape(-1, 2)
            az_delta = pred[:, 1] - target[:, 1]
            az = np.abs(np.arctan2(np.sin(az_delta), np.cos(az_delta)))
            el = np.abs(pred[:, 0] - target[:, 0])
            dot = (np.cos(pred[:, 0]) * np.cos(target[:, 0])
                   + np.sin(pred[:, 0]) * np.sin(target[:, 0]) * np.cos(az_delta))
            sphere = np.arccos(np.clip(dot, -0.99999, 0.99999))
            error = np.rad2deg(np.column_stack((az, el, sphere)))
            task = int(rec.split("_", 1)[0][4:])
            activity = data["fraction"].numpy() >= 2 / 3
            keep = np.arange(len(error)) >= data["scoring_start"]
            if np.any(activity & ~keep):
                raise ValueError(f"Lost archived active frame before initialization: {rec}")
            values[name, "active"][rec] = (task, error[activity])
            values[name, "all"][rec] = (task, error[keep])
    result_rows = []
    rms_delta = {}
    for (name, mask), recorded in values.items():
        if Counter(task for task, _ in recorded.values()) != {1: 13, 3: 5, 5: 5}:
            raise ValueError("Incorrect archived recording count")
        assert sum(len(v) for _, v in recorded.values()) == (1218 if mask == "active" else 1973)
        rms = np.mean([np.sqrt(np.mean(v[:, 2] ** 2)) for _, v in recorded.values()])
        rms_delta[name, mask] = abs(rms - reference[name]["overall"][mask])
        if rms_delta[name, mask] > 1e-4:
            raise ValueError("Failed to reproduce the archived average RMSAE")
        task3 = np.concatenate([v for task, v in recorded.values() if task == 3], axis=0)
        assert len(task3) == (289 if mask == "active" else 511)
        result_rows.append(dict(method=name, mask=mask, frames=len(task3),
                                az_mae=task3[:, 0].mean(), az_median=np.median(task3[:, 0]),
                                el_mae=task3[:, 1].mean(), el_median=np.median(task3[:, 1])))
    rng = np.random.default_rng(20261219)
    bootstrap = {}
    for mask in ("active", "all"):
        left, right = (values[name, mask] for name in MODELS[:2])
        grouped = []
        for task in (1, 3, 5):
            a = np.array([np.sqrt(np.mean(right[k][1][:, 2] ** 2))
                          - np.sqrt(np.mean(left[k][1][:, 2] ** 2))
                          for k in sorted(left) if left[k][0] == task])
            grouped.append(rng.choice(a, size=(100000, len(a)), replace=True).sum(axis=1))
        bootstrap[mask] = np.quantile(sum(grouped) / 23, [.025, .975]).tolist()
    return reference, result_rows, bootstrap, max(rms_delta.values())


def model_costs(archived):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    rows = []
    for name, expected in zip(MODELS[:2], (2330910720, 147168000)):
        model = IfanRunner(name).model
        counts = defaultdict(int)
        causal_paths = {key for key, layer in model.named_modules() if type(layer).__name__ == "CausConv1d"}

        def count(layer, _inputs, output):
            kind = type(layer).__name__
            if kind == "ConvIco":
                units = layer.Cin * layer.Rin * 7
            elif kind == "CausConv1d":
                units = layer.conv.weight[0].numel()
            elif isinstance(layer, nn.Linear):
                units = layer.in_features
            else:
                units = layer.weight[0].numel()
            counts[kind] += output.numel() * units

        for key, layer in model.named_modules():
            if any(key.startswith(parent + ".") for parent in causal_paths):
                continue
            if type(layer).__name__ in {"ConvIco", "CausConv1d"} or isinstance(layer, (nn.Conv1d, nn.Linear)):
                layer.register_forward_hook(count)
        with torch.inference_mode():
            assert model(torch.zeros(1, 2, 6, 5, 4, 8)).shape == (1, 6, 3)
        if sum(counts.values()) != expected:
            raise ValueError(f"Changed MAC accounting for {name}: {counts}")
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        rows.append(dict(model=name, parameters=params, fp32_weights_kib=params * 4 / 1024,
                         backend_mac_per_six=expected, active_rmsae=archived[name]["overall"]["active"],
                         all_rmsae=archived[name]["overall"]["all"], **counts))
    keys = list(dict.fromkeys(key for row in rows for key in row))
    return [{key: row.get(key, 0) for key in keys} for row in rows]


def evaluate(out, plan, profiles):
    per_record, trials, raw_errors, native_timestamps = [], [], {}, []
    native = ("c32", "c8", "neural")
    for rec in plan["recordings"]:
        info = read_json(out / "records" / (rec + ".json"))
        with np.load(out / "records" / (rec + ".npz"), allow_pickle=False) as f:
            if not np.array_equal(f["target_samples_16k"], info["start_16k_sample"] + f["anchors"] * HOP + WINDOW // 2):
                raise ValueError(f"Unexpected alignment: {rec}")
            mask = f["reference_activity"][f["anchors"]] >= 2 / 3
            xyz = [f[key][f["anchors"]] if key != "neural" else f[key] for key in native]
            valid = [np.isfinite(xyz_view).all(axis=-1) for xyz_view in xyz]
            scored = mask & np.logical_and.reduce(valid)
            if info["shared_active_queries"] != int(mask.sum()):
                raise ValueError(f"Active query count changed: {rec}")
            for name, view, is_valid in zip(MODELS, xyz, valid):
                target = f["target"][f["anchors"][scored]]
                errors = angles(view[scored], target)
                spherical_check = np.rad2deg(np.arccos(np.clip((view[scored] * target).sum(-1), -1, 1)))
                if not np.allclose(errors[:, 2], spherical_check, atol=1e-4, rtol=0):
                    raise ValueError(f"Spherical scoring implementations differ: {rec} {name}")
                raw_errors[name, rec] = errors
                means = errors.mean(axis=0) if len(errors) else (None, None, None)
                per_record.append(dict(
                    model=name, task=info["task"], recording=rec, native_outputs=info["output_frames"][name],
                    reference_active_windows=int((f["reference_activity"] >= 2 / 3).sum()),
                    shared_schedule=len(mask), active_queries=int(mask.sum()),
                    valid_active_outputs=int((mask & is_valid).sum()), scored_queries=int(scored.sum()),
                    az_mae=means[0], el_mae=means[1], sphere_mae=means[2],
                    sphere_p90=np.quantile(errors[:, 2], .9) if len(errors) else None,
                ))
            shared = f["anchors"]
            period = {name: profiles[name]["temporal_stride"] for name in MODELS}
            for name, key in zip(MODELS, native):
                indices = shared if key == "neural" else np.arange(len(f[key]))
                for ordinal, (index, vector) in enumerate(zip(indices, f[key])):
                    center = info["start_16k_sample"] + int(index) * HOP + WINDOW // 2
                    finite = np.isfinite(vector).all()
                    native_timestamps.append(dict(
                        recording=rec, model=name, output_index=ordinal, period_ms=1000 * HOP * period[name] / RATE,
                        center_16k_sample=center, timestamp_s=center / RATE,
                        valid=int(finite), x=vector[0] if finite else "", y=vector[1] if finite else "",
                        z=vector[2] if finite else "",
                    ))
        per_mode = Counter((row["model"], row["mode"]) for row in info["timings"])
        assert per_mode == {(name, mode): plan["timed_repeats_per_recording"] for name in MODELS for mode in MODES}
        for t in info["timings"]:
            assert t["total_ns"] == t["network_ns"] + t["frontend_ns"]
            trials.append(dict(recording=rec, task=info["task"], duration_s=info["duration_s"], **t))

    accuracy = []
    for name in MODELS:
        for task in (0, 1, 3, 5):
            rows = [r for r in per_record if r["model"] == name and (not task or r["task"] == task)]
            errors = np.concatenate([raw_errors[name, r["recording"]] for r in rows])
            active, valid = (sum(r[key] for r in rows) for key in ("active_queries", "valid_active_outputs"))
            contributing = [r for r in rows if r["scored_queries"]]
            if not len(errors):
                raise ValueError(f"No common activity in scope {task}")
            accuracy.append(dict(
                model=name, scope="overall" if not task else f"Task {task}",
                parameters=profiles[name]["parameters"], recordings=len(rows), scored_recordings=len(contributing),
                native_outputs=sum(r["native_outputs"] for r in rows), active_queries=active,
                scored_active_queries=len(errors), valid_coverage_pct=100 * valid / active,
                **{key: float(np.mean([r[key] for r in contributing])) for key in ("az_mae", "el_mae", "sphere_mae")},
                sphere_p90=float(np.quantile(errors[:, 2], .9)),
            ))
    return per_record, accuracy, trials, native_timestamps


def timing(trials, profiles):
    groups = defaultdict(list)
    for row in trials:
        groups[row["model"], row["mode"], row["recording"]].append(row)
    records, summary = [], []
    for (name, mode, rec), rows in groups.items():
        duration = rows[0]["duration_s"]
        record = dict(model=name, mode=mode, recording=rec, duration_s=duration)
        for field in ("frontend", "network", "total"):
            record[field + "_median_ms"] = median(r[field + "_ns"] for r in rows) / 1e6
        record["rtf"] = record["total_median_ms"] / (1000 * duration)
        record["peak_rss_mib"] = max(row["peak_rss_kib"] for row in rows) / 1024
        records.append(record)
    for name in MODELS:
        for mode in MODES:
            rows = [r for r in records if r["model"] == name and r["mode"] == mode]
            p50, p95 = np.quantile([r["rtf"] for r in rows], [.5, .95])
            summary.append(dict(
                model=name, mode=mode, recordings=len(rows),
                output_period_ms=1000 * profiles[name]["input_hop_samples"] * profiles[name]["temporal_stride"] / RATE,
                rtf_p50=float(p50), rtf_p95=float(p95),
                duration_weighted_rtf=sum(r["total_median_ms"] for r in rows) / (1000 * sum(r["duration_s"] for r in rows)),
                frontend_rtf_p50=median(r["frontend_median_ms"] / (r["duration_s"] * 1000) for r in rows),
                peak_rss_mib=max(r["peak_rss_mib"] for r in rows),
            ))
    return records, summary


def task1_vad_context(out, accuracy):
    """Rescore the two historical predictions on Table B's exact Task 1 points."""
    import torch
    from utils import cart2sph

    archived = OUTPUTS / "locata_history_c8_pre_maba_replay_20261218/predictions.pt"
    c8 = torch.load(archived, map_location="cpu", weights_only=False)
    c32 = OUTPUTS / "f1_c32_reference_scratch80_20261218/locata/predictions/F1_C32_last80"
    groups = defaultdict(list)
    for key in sorted(k for k in c8 if k.startswith("task1_")):
        c32_prediction = torch.load(c32 / (key + ".pt"), map_location="cpu", weights_only=False)["prediction"]
        with np.load(out / "records" / (key + ".npz"), allow_pickle=False) as record:
            indices = record["anchors"]
            valid = (record["reference_activity"][indices] >= 2 / 3)
            valid &= np.isfinite(record["c32"][indices]).all(-1) & np.isfinite(record["c8"][indices]).all(-1)
            valid &= np.isfinite(record["neural"]).all(-1)
            if not valid.any():
                continue
            for name, prediction in zip(MODELS[:2], (c32_prediction, c8[key]["prediction"])):
                pred = cart2sph(prediction).numpy().reshape(-1, 2)[indices[valid]]
                unit = np.column_stack((np.sin(pred[:, 0]) * np.cos(pred[:, 1]),
                                        np.sin(pred[:, 0]) * np.sin(pred[:, 1]), np.cos(pred[:, 0])))
                groups[name].append(angles(unit, record["target"][indices[valid]])[:, 2])
    rows = []
    for name in MODELS[:2]:
        common = next(r for r in accuracy if r["scope"] == "Task 1" and r["model"] == name)
        assert sum(len(x) for x in groups[name]) == common["scored_active_queries"]
        rows.append(dict(model=name, recordings=len(groups[name]), active_queries=common["scored_active_queries"],
                         archived_source_vad_sphere_mae=float(np.mean([e.mean() for e in groups[name]])),
                         new_array_vad_sphere_mae=common["sphere_mae"]))
    return rows


def thesis_text(task3, accuracy, costs, cpu, reference, bootstrap, profiles, plan, trials, vad_context):
    overall = {r["model"]: r for r in accuracy if r["scope"] == "overall"}
    cpu = {(r["model"], r["mode"]): r for r in cpu}
    c32, c8, neural = MODELS
    cost32, cost8 = costs
    reduction_params = 100 * (1 - cost8["parameters"] / cost32["parameters"])
    reduction_macs = 100 * (1 - cost8["backend_mac_per_six"] / cost32["backend_mac_per_six"])
    original_masks = {"active": "共同活动窗", "all": "初始化后全部窗"}
    table_a = [
        (name, "原文报告", "—", *(f"{x:.2f}" for x in a))
        for name, *a in PAPER_A
    ]
    for scope in original_masks:
        table_a.extend(
            (r["method"], original_masks[scope], r["frames"],
             *(f"{r[key]:.2f}" for key in ("az_mae", "az_median", "el_mae", "el_median")))
            for r in task3 if r["mask"] == scope)
    table_b = [
        (r["model"], f'{r["parameters"]:,}', f'{r["az_mae"]:.2f}', f'{r["el_mae"]:.2f}',
         f'{r["sphere_mae"]:.2f}', f'{r["sphere_p90"]:.2f}', f'{r["valid_coverage_pct"]:.2f}',
         f'{r["scored_active_queries"]}/{r["active_queries"]}')
        for r in overall.values()
    ]
    table_c = [
        (r["model"], f'{r["parameters"]:,}', f'{r["fp32_weights_kib"]:.2f}',
         f'{r["backend_mac_per_six"]/1e6:,.2f}', f'{r["active_rmsae"]:.3f}', f'{r["all_rmsae"]:.3f}')
        for r in costs
    ]
    table_c.append(("C8 相对 C32", f"−{reduction_params:.2f}%", f"−{reduction_params:.2f}%",
                    f"−{reduction_macs:.2f}%", f'{cost8["active_rmsae"]-cost32["active_rmsae"]:+.3f}',
                    f'{cost8["all_rmsae"]-cost32["all_rmsae"]:+.3f}'))
    table_d = []
    for name in MODELS:
        net, pipe = (cpu[name, mode] for mode in MODES)
        table_d.append((name, f'{pipe["output_period_ms"]:.0f}',
                        f'{net["rtf_p50"]*1000:.2f} / {net["rtf_p95"]*1000:.2f}',
                        f'{pipe["rtf_p50"]:.3f} / {pipe["rtf_p95"]:.3f}',
                        f'{pipe["peak_rss_mib"]:.1f}'))
    table_e = [(*row[:-1], f"[原文]({row[-1]})") for row in LITERATURE]
    active = {r["method"]: r for r in task3 if r["mask"] == "active"}
    all_c8 = next(r for r in task3 if r["mask"] == "all" and r["method"] == c8)
    c8_tasks = {r["scope"]: r for r in accuracy if r["model"] == c8 and r["scope"] != "overall"}
    neural_tasks = {r["scope"]: r for r in accuracy if r["model"] == neural and r["scope"] != "overall"}
    worst_gap = max(c8_tasks, key=lambda task: abs(c8_tasks[task]["sphere_mae"] - neural_tasks[task]["sphere_mae"]))
    task_gap = c8_tasks[worst_gap]["sphere_mae"] - neural_tasks[worst_gap]["sphere_mae"]
    params_ratio = profiles[neural]["parameters"] / profiles[c8]["parameters"]
    n32, n8, nn = (cpu[name, "network"] for name in MODELS)
    p32, p8, pn = (cpu[name, "pipeline"] for name in MODELS)
    active_interval = bootstrap["active"]
    retained = len({r["recording"] for r in trials if r["timing_phase"] == "retained_ifan"})
    acquisition_note = (
        f"其中 {retained} 段沿用首轮已经核验的两组 IFAN 结果，Neural-SRP 在修正为阵列局部坐标后"
        "在同一 CPU 设置重测。其余录音按三个模型轮换执行。"
        if retained else "三个模型轮换执行。"
    )
    c8_vad = vad_context[1]
    return "\n\n".join([
        "# 硕士论文 LOCATA 外部对照与轻量化分析",
        "模型固定为 F1-C32 第 80 轮、原 C8 pre-MABA best 第 52 轮和 Neural-SRP omni 作者发布权重。"
        "已有的 IcoCNN、F1-C32、C8 三任务 RMSAE 与 Acc@10° 作为基础精度表引用。"
        "下文的表 A 至 E 分别对应传统方法、统一精度重评、模型压缩、CPU 实测和文献附表。"
        " [已有三任务主表](../stage3/analysis/locata_four_model_compare.md)",
        "## 第 5.5 节　LOCATA 真实数据结果",
        "### 表 A　Benchmark2 Task 3 的方位与仰角定位误差",
        markdown(("方法", "计分范围", "本地窗数", "方位 MAE / °", "方位 MedAE / °",
                  "仰角 MAE / °", "仰角 MedAE / °"), table_a),
        "表注。自有模型使用 LOCATA eval 的 Benchmark2 12 通道五段录音和已归档的同一输入。"
        "方位采用圆周绝对误差，仰角采用绝对差，逐窗汇总平均值和中位数。活动窗为 289 个，初始化后全部窗为 511 个。"
        "文献数据来自 Table 4，活动筛选、初始化和聚合细节披露有限。"
        f" [Dynamic-Pruning Table 4]({SOURCE_DYNAMIC}) · [可复核数据](table_a_task3.csv)",
        "在阵列和测试任务相同的条件下，轻量化 C8 的活动帧方位和仰角 MAE 分别为"
        f" {active[c8]['az_mae']:.2f}° 和 {active[c8]['el_mae']:.2f}°，均低于 Ours-24 的文献报告值。"
        f"纳入初始化之后的静音窗，C8 的仰角 MAE 仍为 {all_c8['el_mae']:.2f}°，"
        f"方位 MAE {all_c8['az_mae']:.2f}° 则略高于 Ours-24 的 6.16°。"
        "同表的 SRP-PHAT 在仰角方向达到 1.34°，体现了不同方法在两个角度分量上的误差分布差异。",
        "### 表 B　三种学习模型在共同活动时间点的误差与规模",
        markdown(("模型", "可训练参数", "方位 MAE / °", "仰角 MAE / °", "球面 MAE / °",
                  "球面 P90 / °", "有效输出覆盖率 / %", "共同计分 / 活动点"), table_b),
        "表注。三模型接收同样的 LOCATA eval 23 段 Benchmark2 12 通道 16 kHz 录音。"
        "IFAN 使用由阵列计算的 WebRTC mode 1 输入门控，LOCATA 阵列 VAD 标注只进入评分。"
        "以 Neural-SRP 公布实现的五输入窗时间池化建立共同时间轴，在每组五个窗的中央窗对齐。"
        "该时间戳约定服务于离线定位打分，各模型的实际输出间隔见表 D。语音占比至少三分之二的时间点进入评分集合，"
        "各方法按其方向输出的有效性登记覆盖率，角度指标采用三模型共同有效的活动点。"
        "MAE 先在录音内平均再对录音等权，P90 对共同活动点逐帧汇总。"
        " [逐任务结果](table_b_accuracy_by_task.csv) · [逐录音结果](accuracy_per_recording.csv)",
        f"在统一活动评分点上，C8 的球面 MAE 为 {overall[c8]['sphere_mae']:.2f}°，"
        f"Neural-SRP 为 {overall[neural]['sphere_mae']:.2f}°，差值为 "
        f"{overall[c8]['sphere_mae']-overall[neural]['sphere_mae']:+.2f}°。"
        f"两者球面 P90 分别为 {overall[c8]['sphere_p90']:.2f}° 和 {overall[neural]['sphere_p90']:.2f}°，"
        f"C8 的参数量约为 Neural-SRP 的 1/{params_ratio:.1f}。"
        f"三个单项任务中，球面 MAE 的方法差值绝对值在 {worst_gap} 最大，C8 相对 Neural-SRP 的差值为 {task_gap:+.2f}°。"
        "论文自身的角度误差采用其报告协议，附录单独列示。",
        "表 B 采用阵列音频门控，与已有三任务主表使用的源语音门控存在协议差异。"
        f"将原归档 C8 方向和本次 C8 方向放在 Task 1 的相同 {c8_vad['active_queries']} 个时间点上，"
        f"球面 MAE 分别为 {c8_vad['archived_source_vad_sphere_mae']:.2f}° 和 "
        f"{c8_vad['new_array_vad_sphere_mae']:.2f}°。这个诊断说明同一权重的静态成绩对门控和推理协议敏感。"
        " [同点评分诊断](task1_vad_protocol_context.csv)",
        "## 第 5.6 节　轻量化模型的精度与运行成本",
        "### 表 C　从 F1-C32 到 C8 的模型压缩及精度变化",
        markdown(("模型", "可训练参数", "FP32 权重 / KiB", "后端 MMAC / 6 个输出",
                  "活动 RMSAE / °", "含静音 RMSAE / °"), table_c),
        "表注。权重体积按纯 FP32 参数计算。MAC 为固定六窗输入的卷积和线性乘加，按实际调用计数。"
        "IcoConv 每个有效位置计七邻接系数，两路输入各调用一次共享注意力。"
        "运行时间另计特征生成、归一化、逐点状态更新和数据处理。活动帧与含静音 RMSAE 引用原 23 段主表评分口径。"
        " [运算分项](table_c_model_cost.csv)",
        f"相对 F1-C32，C8 的可训练参数减少 {reduction_params:.2f}%，后端卷积与线性乘加减少 {reduction_macs:.2f}%。"
        f"活动帧与含静音的平均球面 RMSAE 分别增加 {cost8['active_rmsae']-cost32['active_rmsae']:.3f}°"
        f" 和 {cost8['all_rmsae']-cost32['all_rmsae']:.3f}°。"
        f"活动帧总体 Acc@10° 由 {reference[c32]['overall']['acc_active']:.2f}% 变为 "
        f"{reference[c8]['overall']['acc_active']:.2f}%。固定权重按任务内录音配对重采样后，"
        f"活动帧 RMSAE 增量的 95% 区间为 [{active_interval[0]:+.2f}°, {active_interval[1]:+.2f}°]。"
        "这些数值体现两套模型整体的精度与规模取舍，包含宽度、特征融合、读出和 MABA 等结构差异。",
        "### 表 D　同一 CPU 上的整段软件处理开销",
        markdown(("模型", "输出间隔 / ms", "网络 / ms 每音频秒（P50/P95）",
                  "音频到方向 RTF（P50/P95）", "管线峰值 RSS（MiB）"), table_d),
        f"表注。平台为 {plan['cpu_name']}，FP32、batch 1、单线程，固定逻辑 CPU {plan['cpu']}。"
        "每段两次预热、五次计时，先求段内中位数再对 23 段求 P50/P95。"
        "RTF 是处理时间除以输入音频时长。网络从已计算的特征开始。管线从内存中的 16 kHz 波形开始，"
        "计入分帧、特征、适用的输入门控及方向输出。文件读取、重采样、初始裁剪、模型加载和评分在计时之外。"
        "RSS 是独立整段管线进程的峰值，包含运行时和输入缓冲。"
        + acquisition_note +
        " [全部计时记录](cpu_trials.csv) · [逐录音汇总](cpu_per_recording.csv)",
        f"由录音时长加权的处理中位时间计算，C8 的纯网络时间为 F1-C32 的 "
        f"{100*n8['duration_weighted_rtf']/n32['duration_weighted_rtf']:.1f}%，"
        f"音频到方向处理时间为 F1-C32 的 {100*p8['duration_weighted_rtf']/p32['duration_weighted_rtf']:.1f}%。"
        f"C8 相对 Neural-SRP 的网络处理时间比例为 {100*n8['duration_weighted_rtf']/nn['duration_weighted_rtf']:.1f}%，"
        f"音频到方向处理时间比例为 {100*p8['duration_weighted_rtf']/pn['duration_weighted_rtf']:.1f}%。"
        f"C8 的前端每音频秒处理时间中位数为 {p8['frontend_rtf_p50']*1000:.1f} ms，"
        "网络压缩对整段运行成本的影响需结合这一前端开销理解。以上测量对应整段 CPU 软件实现。"
        "硬件章节的 FPGA 综合和仿真数据采用独立冻结的 PHAT-only 权重。"
        " [HLS 边界](../../../hls_src/HLS/stage1_ifan_c8_r2/feature_maba/accelerator/artifacts/thesis_supplement_20261128/RESULTS.md)",
        "## 附录　表 E　各论文的原评测条件与报告值",
        markdown(("方法", "阵列", "任务及录音范围", "原文指标", "报告值", "参数量", "来源"), table_e),
        "Neural-SRP 原文的 4.70° 采用其报告协议，公开评分函数对活动角误差求平均并按各录音的总输出帧加权。"
        "Cross3D-Edge 为边缘部署参考，TF-Mamba 为双麦半平面定位参考，GAMF-H 为静态三维定位参考。"
        "表 E 的场景与指标定义随论文而定。 [附表 CSV](table_e_literature.csv)",
        "## 本章小结",
        f"本章通过 Benchmark2 三任务评估与同机软件测量，量化了 F1-C32 向 C8 的轻量化取舍。"
        f"C8 以 {cost8['parameters']:,} 个参数完成三维声源跟踪，相对容量参照减少约 "
        f"{reduction_macs:.1f}% 的后端卷积与线性运算。"
        "传统方法报告值用于解释 Task 3 的方位和仰角表现，统一重评用于刻画与 Neural-SRP 的精度和规模差异，"
        "CPU 结果用于量化当前软件实现实际承担的运行开销。硬件章节依据现有的独立 IP 综合和仿真结果讨论映射优化。",
    ]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, help="Verified Neural-SRP source directory")
    args = parser.parse_args()
    out = args.output
    plan, profiles = (read_json(out / name) for name in ("protocol.json", "model_profiles.json"))
    assert read_json(out / "status.json") == {"state": "complete", "recordings": 23}
    assert plan["warmups_per_recording"] == 2 and plan["timed_repeats_per_recording"] == 5
    assert digest(FROZEN) == plan["frozen_manifest_sha256"]
    runner_src = Path(__file__).with_name("run_locata_thesis_comparison.py")
    assert digest(runner_src) == plan["runner_sha256"]
    from acousticTrackingDataset import benchmark2_array_setup

    geometry = (
        "import json; from datasets.array_setup import ARRAY_SETUPS; "
        "print(json.dumps(ARRAY_SETUPS['benchmark2']['mic_pos'].tolist()))"
    )
    upstream = np.asarray(read_geometry(args.upstream or out / "upstream_verified", geometry))
    local = np.asarray(benchmark2_array_setup.mic_pos, dtype=np.float64)
    assert local.shape == upstream.shape == (12, 3)
    assert np.allclose(local, upstream, atol=1e-7, rtol=0)
    reference, task3, bootstrap, error_bound = archived_results()
    costs = model_costs(reference)
    assert [r["parameters"] for r in costs] == [500096, 32353]
    per_record, accuracy, trials, timestamps = evaluate(out, plan, profiles)
    assert len(per_record) == 69 and len(trials) == 690
    vad_context = task1_vad_context(out, accuracy)
    records, cpu = timing(trials, profiles)
    paper_rows = [
        dict(method=name, mask="paper", frames="", az_mae=az, az_median=az_med,
             el_mae=el, el_median=el_med)
        for name, az, az_med, el, el_med in PAPER_A
    ]
    keys = ("method", "array", "tasks", "metric", "reported", "parameters", "source")
    files = {
        "table_a_task3.csv": paper_rows + task3,
        "table_b_accuracy_by_task.csv": accuracy,
        "accuracy_per_recording.csv": per_record,
        "native_directions_and_timestamps.csv": timestamps,
        "task1_vad_protocol_context.csv": vad_context,
        "table_c_model_cost.csv": costs,
        "table_d_cpu_summary.csv": cpu,
        "cpu_trials.csv": trials,
        "cpu_per_recording.csv": records,
        "table_e_literature.csv": [dict(zip(keys, row)) for row in LITERATURE],
    }
    for filename, rows in files.items():
        csv_out(out / filename, rows)
    headings = thesis_text(task3, accuracy, costs, cpu, reference, bootstrap, profiles, plan, trials, vad_context)
    (out / "paper_tables_zh.md").write_text(headings)
    write_json(out / "audit.json", {
        "status": "verified", "recordings_per_model": 23, "model_recordings": len(per_record),
        "timed_trials": len(trials), "archived_rmsae_max_abs_delta_deg": error_bound,
        "timings_by_collection_phase": dict(Counter(r["timing_phase"] for r in trials)),
        "benchmark2_geometry_max_abs_delta_m": float(np.max(np.abs(local - upstream))),
        "recording_bootstrap_95_percent_ci_c8_minus_c32_deg": bootstrap,
        "table_outputs_sha256": {p: digest(out / p) for p in (*files, "paper_tables_zh.md")},
    })
    print(f"Verified 23 recordings per model and {len(trials)} CPU timings. See {out / 'paper_tables_zh.md'}.")


def read_geometry(directory, command):
    import json

    result = subprocess.check_output([sys.executable, "-c", command], cwd=directory, text=True)
    return json.loads(result)


if __name__ == "__main__":
    main()
