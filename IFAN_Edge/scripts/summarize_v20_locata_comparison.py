"""Generate the V20 LOCATA thesis text from the verified frozen measurements."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from IFAN_Edge.scripts.run_locata_thesis_comparison import digest, read_json, write_json
from IFAN_Edge.scripts.run_v20_locata_comparison import ARCHIVE, DESTINATION, LITE, MABA, NAMES, NEURAL
from IFAN_Edge.scripts.summarize_locata_thesis_comparison import angles, csv_out, markdown


LABELS = {
    NAMES[0]: "F1-C32",
    LITE: "原 C8 无 MABA",
    MABA: "原 C8 pre-MABA best",
    NEURAL: "Neural-SRP omni",
    "C8 pre-MABA bypass": "同权重旁路 MABA",
}
GAMF = "https://arxiv.org/html/2609.34216v1#S3"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def average(rows, key):
    values = [float(r[key]) for r in rows if r[key] not in ("", None)]
    return float(np.mean(values)) if values else None


def field(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def p1_summaries(out, recordings, rows):
    raw_errors = defaultdict(list)
    for item in recordings:
        rec, task = item["recording"], item["task"]
        f = out / "predictions" / item["path"]
        if digest(f) != item["sha256"]:
            raise ValueError(f"Prediction archive changed: {rec}")
        with np.load(f, allow_pickle=False) as data:
            idx = data["anchors"]
            unit = {key:data[key][idx] if key != NEURAL else data[key] for key in NAMES}
            unit["C8 pre-MABA bypass"] = data["c8_bypass"][idx]
            mask = data["reference_activity"][idx] >= 2/3
            mask &= np.logical_and.reduce([np.isfinite(unit[n]).all(-1) for n in NAMES])
            for name, vectors in unit.items():
                valid = mask & np.isfinite(vectors).all(-1)
                errors = angles(vectors[valid], data["target"][idx[valid]])[:, 2]
                for scope in (str(task), "overall"):
                    raw_errors[name, scope].append(errors)
    stats = []
    for scope in ("overall", "1", "3", "5"):
        for model in LABELS:
            sub = [x for x in rows if x["model"] == model and (scope == "overall" or x["task"] == scope)]
            ref = sum(int(r["common_reference_active"]) for r in sub)
            scored = sum(int(r["frames"]) for r in sub)
            valid = sum(int(r["valid_on_reference_active"]) for r in sub)
            native = sum(int(r["native_output_count"]) for r in sub)
            native_valid = sum(int(r["native_valid_output_count"]) for r in sub)
            errors = np.concatenate(raw_errors[model,scope])
            if scored != len(errors):
                raise ValueError("P1 frame-level P90 and recording summaries disagree")
            stats.append(dict(scope=scope, model=model, recordings=len(sub), common_active=ref, scored=scored,
                              coverage_pct=100*valid/ref, native_outputs=native,
                              native_valid_pct=100*native_valid/native,
                              sphere_mae=average(sub,"sphere_mae"), sphere_rmsae=average(sub,"sphere_rmsae"),
                              sphere_p90=float(np.quantile(errors, .9)), acc10_pct=average(sub,"acc10_pct"),
                              az_mae=average(sub,"az_mae"), el_mae=average(sub,"el_mae")))
    return stats


def p2_summaries(rows, mode):
    results = []
    for task in ("overall", "3", "5"):
        for model in NAMES:
            selected = [r for r in rows if r["model"] == model and
                        (task == "overall" or r["task"] == task) and r["rule"] == mode]
            # Unique recordings for startup. Error and age below use active queries.
            first = list({row["recording"]:float(row["first_available_ms"]) for row in selected}.values())
            selected = [r for r in selected if r["active"] == "1"]
            for segment in ("all_active", "rapid_turn", "speech_recovery"):
                part = selected if segment == "all_active" else [r for r in selected if r[segment] == "1"]
                if not part:
                    continue
                available = [r for r in part if r["available"] == "1"]
                common = [r for r in part if r["all_models_available"] == "1"]
                per_rec = defaultdict(list)
                for r in common:
                    per_rec[r["recording"]].append(float(r["sphere_error_deg"]))
                pooled = [v for rec in per_rec.values() for v in rec]
                ages = [float(r["estimate_age_ms"]) for r in available]
                results.append(dict(
                    clock=mode, task=task, model=model, segment=segment, reference_active=len(part),
                    available=len(available), common=len(common), coverage_pct=100*len(available)/len(part),
                    common_sphere_mae=float(np.mean([np.mean(x) for x in per_rec.values()])) if common else None,
                    common_sphere_p90=float(np.quantile(pooled, .9)) if pooled else None,
                    age_p50_ms=float(np.median(ages)) if ages else None,
                    age_p95_ms=float(np.quantile(ages, .95)) if ages else None,
                    first_p50_ms=float(np.median(first)), first_p95_ms=float(np.quantile(first,.95)),
                ))
    return results


def gamf_table(rows):
    names = (
        (NAMES[0], "12ch，开发集锁定规则"),
        (LITE, "12ch，开发集锁定规则"),
        (MABA, "12ch，开发集锁定规则"),
        ("C8 pre-MABA historical source gate", "12ch，Task 1 参考源音频门控诊断"),
        ("C8 pre-MABA array WebRTC", "12ch，阵列 WebRTC 门控诊断"),
    )
    results = [
        dict(model="GAMF-H（6ch）", condition="原文，16 段", recordings=16, frames="",
             sphere_mae=5.23, az_mae=4.16, el_mae=2.54, acc10_pct=94.10),
        dict(model="GAMF-H（8ch）", condition="原文，16 段", recordings=16, frames="",
             sphere_mae=3.76, az_mae=2.87, el_mae=1.86, acc10_pct=98.80),
    ]
    for model, condition in names:
        sub = [r for r in rows if r["model"] == model]
        if len(sub) != 13:
            raise ValueError("GAMF-H comparison must use 13 local Task 1 recordings")
        results.append(dict(model=LABELS.get(model,MABA), condition=condition, recordings=len(sub),
                            frames=sum(int(x["frames"]) for x in sub),
                            **{k: average(sub,k) for k in ("sphere_mae","az_mae","el_mae","acc10_pct")}))
    return results


def render(out, choice, p0, p1, p2, gamf, paired, stream):
    p0_table = []
    gate_names = {"array_webrtc": "阵列 WebRTC", "pass": "关闭输入门控", "source_oracle": "参考源语音门控"}
    for rule, label in gate_names.items():
        records = [r for r in p0 if r["gate"] == rule]
        if len(records) != 13:
            raise ValueError("P0 must cover all 13 Task 1 recordings")
        p0_table.append((label, str(sum(int(x["frames"]) for x in records)),
                         str(sum(int(x["gate_zeroed_shared"]) for x in records)),
                         field(average(records,"sphere_mae"))))
    headline = {r["model"]:r for r in p1 if r["scope"]=="overall"}
    cpu_rows = {r["model"]:r for r in p2 if r["task"]=="overall" and r["clock"]=="cpu_replay"
                and r["segment"]=="all_active"}
    alg_rows = {r["model"]:r for r in p2 if r["task"]=="overall" and r["clock"]=="audio_requirement"
                and r["segment"]=="all_active"}
    dynamic = {(r["task"], r["model"]): r for r in p2 if r["task"] in ("3", "5")
               and r["clock"] == "cpu_replay" and r["segment"] == "all_active"}
    p1_table = [(LABELS[name],field(r["sphere_mae"]),field(r["sphere_p90"]),field(r["acc10_pct"]),
                 f'{r["scored"]}/{r["common_active"]}',field(r["native_valid_pct"])) for name,r in headline.items()]
    p2_table = [(LABELS[name],field(r["common_sphere_mae"]),field(r["common_sphere_p90"]),field(r["coverage_pct"]),
                 field(alg_rows[name]["first_p50_ms"],0),field(r["first_p50_ms"],0),
                 f'{field(r["age_p50_ms"],0)} / {field(r["age_p95_ms"],0)}') for name,r in cpu_rows.items()]
    gamf_rows = [(x["model"], x["condition"],
                  *(field(x[k]) for k in ("sphere_mae","az_mae","el_mae","acc10_pct"))) for x in gamf]
    gamf_maba = next(row for row in gamf if row["model"] == LABELS[MABA])
    overall_pair = paired["overall"]
    low, high = overall_pair["paired_recording_ci95_deg"]
    difference = cpu_rows[MABA]["common_sphere_mae"] - cpu_rows[NEURAL]["common_sphere_mae"]
    replay = read_csv(out/"p0_array_replay.csv")
    tiny_active = sum(int(r["reference_tiny_shared"]) for r in replay)
    gate_text = ("在独立的 9 段 dev 录音上，相同 C8 pre-MABA 权重的录音等权球面 MAE 为"
                 f" {choice['macro_sphere_mae_deg']['array_webrtc']:.2f}°（阵列门控）和 "
                 f"{choice['macro_sphere_mae_deg']['pass']:.2f}°（关闭输入门控）。"
                 f"据此在读取正式录音前锁定**{gate_names[choice['selected']]}**，三套 IFAN 复用该规则。"
                 "LOCATA 参考活动仍用于评分。 [开发集逐录音评分](p1_dev_gate_selection.csv) · [决策记录](gate_decision.json)")
    p1_analysis = (
        f"同一阵列输入和评分点上，原 C8 pre-MABA 的球面 MAE 为 **{headline[MABA]['sphere_mae']:.2f}°**，"
        f"原 C8 无 MABA 为 **{headline[LITE]['sphere_mae']:.2f}°**，Neural-SRP 为 **{headline[NEURAL]['sphere_mae']:.2f}°**。"
        f"C8 加入 MABA 的历史配置相比无 MABA 的历史配置，逐录音配对差为 "
        f"{overall_pair['c8_maba_minus_lite_mae_deg']:+.2f}°，95% 录音自举区间为 [{low:+.2f}°, {high:+.2f}°]，"
        f"改善 {overall_pair['improved']} 段，退化 {overall_pair['worse']} 段。"
        f"Task 3 的配对差为 {paired['Task 3']['c8_maba_minus_lite_mae_deg']:+.2f}°，"
        f"Task 5 为 {paired['Task 5']['c8_maba_minus_lite_mae_deg']:+.2f}°。"
        "两份独立训练检查点的选模轮次分别为 52 和 64。"
        f"在原增强权重内部旁路 MABA 后，球面 MAE 为 {headline['C8 pre-MABA bypass']['sphere_mae']:.2f}°，"
        "反映该检查点对已训练模块的依赖。"
        " [分任务与总体](p1_summary.csv) · [录音配对差与区间](p1_paired_bootstrap.json)"
    )
    p2_analysis = (
        "在实际增量调用的 CPU 回放上，C8 pre-MABA 与 Neural-SRP 共享的活动查询上球面 MAE 为 "
        f"{cpu_rows[MABA]['common_sphere_mae']:.2f}° 与 {cpu_rows[NEURAL]['common_sphere_mae']:.2f}°，"
        f"共同评分 {cpu_rows[MABA]['common']} 个活动查询，C8 相对 Neural-SRP 的误差差值为 {difference:+.2f}°。"
        "C8 pre-MABA 的预测信息年龄中位数为 "
        f"{cpu_rows[MABA]['age_p50_ms']:.0f} ms，Neural-SRP 为 {cpu_rows[NEURAL]['age_p50_ms']:.0f} ms。"
        f"分任务看，Task 3 上两者球面 MAE 为 {dynamic['3', MABA]['common_sphere_mae']:.2f}° 和 "
        f"{dynamic['3', NEURAL]['common_sphere_mae']:.2f}°，Task 5 上为 "
        f"{dynamic['5', MABA]['common_sphere_mae']:.2f}° 和 {dynamic['5', NEURAL]['common_sphere_mae']:.2f}°。"
        "首个输出时间以准备好的 16 kHz 音频首样点为原点。CPU 完成时刻由逐步真实服务时间按音频到达节奏串行回放，"
        "对应当前实现及单线程平台。实时采集设备和 FPGA 的墙钟端到端延迟采用各自的实测边界。"
        " [P2 分任务与转向、恢复切片](p2_summary.csv) · [逐查询结果](stream/query_results.csv) · [逐事件 CPU 计时](stream/incremental_timings.csv)"
    )
    sections = [
        "### 表 B1　Task 1 输入门控配对消融",
        markdown(("冻结 C8 pre-MABA 输入", "共同活动点", "活动点中输入图置零", "球面 MAE / °"),p0_table),
        "同一权重和原始录音产生的 PHAT/LMS 图只在输入门控处替换，继续让全部时间步通过网络。"
        "使用 Neural-SRP 发布实现的中央窗时间点和固定参考活动掩码，指标按 13 段等权。"
        f"阵列门控重放有 {tiny_active} 个共同活动点的原始方向向量模长小于 10⁻⁴，"
        "这些点保留在评分中，并记录归一化后方向的复算差异。参考源语音门控为诊断条件。"
        " [逐窗门控与误差](p0_gate_per_window.csv) · [逐录音评分](p0_per_recording.csv) · [旧评分重放误差](p0_array_replay.csv)",
        gate_text,
        "### 表 B2　锁定部署输入后的同宽对照和 Neural-SRP 外部精度",
        markdown(("模型", "球面 MAE / °", "球面 P90 / °", "球面 Acc@10° / %",
                  "共同计分 / 参考活动", "原生有效输出 / %"),p1_table),
        p1_analysis,
        "### 表 B3　Task 3/5 在共同查询时刻的增量跟踪",
        markdown(("模型", "共同球面 MAE / °", "共同球面 P90 / °", "可用覆盖率 / %",
                  "仅音频首出 P50 / ms", "CPU 首出 P50 / ms", "CPU 年龄 P50 / P95（ms）"),p2_table),
        "每 192 ms 在参考窗中心发起一次查询，并沿用已完成的最近一个方向。所有方法均有有效方向的参考活动查询用于比较误差。"
        "方法自身的活动查询用于计算覆盖率和信息年龄。Neural-SRP 原生时序经过五窗池化及三层对称时域卷积，"
        "流式执行仅在对应的后续窗已到达时输出，右补零尾部在收到录音结束时计算。"
        f"四模型增量与整段输出的最大角差为 {stream['max_angle']:.5f}°。 [增量输出等价性](stream/offline_parity.csv)",
        p2_analysis,
        "### 表 B4　GAMF-H 的 Task 1 静态三维定位文献对照",
        markdown(("模型", "通道与测试条件", "球面 MAE / °", "方位 MAE / °", "仰角 MAE / °", "球面 Acc@10° / %"),gamf_rows),
        "同为 NAO 机器人头阵列 Task 1。GAMF-H 使用选定的 6/8 路、16 段、250 ms 非重叠窗及有效麦克风质心。"
        "本地使用 12 路、13 段 eval、256 ms 窗及 192 ms 帧移，参考活动比例 ≥50% 时计分。"
        "角度与命中率先逐录音计算再等权平均。按选定的阵列输入口径，原 C8 pre-MABA 的球面 MAE "
        f"为 {gamf_maba['sphere_mae']:.2f}°，GAMF-H 6 路和 8 路的原文报告值分别为 5.23° 和 3.76°。"
        f" [GAMF-H Table 2 与协议]({GAMF}) · [本地复算与文献值](gamf_task1_summary.csv)",
    ]
    original_text = (ARCHIVE / "paper_tables_zh.md").read_text().replace(
        "### 表 B　三种学习模型在共同活动时间点的误差与规模",
        "### 表 B　采用阵列 WebRTC 输入门控的初次重评",
    )
    original_text = re.sub(r"\]\(([A-Za-z0-9_]+\.csv)\)",
                           r"](../locata_thesis_comparison_20261219/\1)",original_text)
    marker = "## 第 5.6 节"
    intro, rest = original_text.split(marker, 1)
    rest = rest.split("## 本章小结",1)[0]
    summary = ("## 本章小结\n\n"
               "F1-C32 到原 C8 的轻量化价值由统一精度、参数、MAC 与同机 CPU 实验量化。"
               "历史输入门控对静态定位有显著影响，因此将可部署规则固定后重评同宽 C8 与 Neural-SRP，"
               "同时以真正可用的输出时刻分析动态任务。GAMF-H 补充了同类阵列静态三维定位的文献基准。\n")
    (out/"paper_tables_zh.md").write_text(intro+"\n\n".join(sections)+"\n\n"+marker+rest+summary)
    results = [
        "# V20 LOCATA 补实验结果",
        "P0 已核对 13 段 Task 1，P1 已对比 23 段的冻结模型，P2 已复核 Task 3/5 十段四模型的实际增量执行。"
        "全部原始记录位于本目录。 [论文更新稿](paper_tables_zh.md) · [实验协议](protocol.json)",
        "## P0 与 P1",
        sections[1],gate_text,sections[5],p1_analysis,
        "## P2",
        sections[8],p2_analysis,
        "## GAMF-H",
        sections[12],
        "## 复算命令",
        """```bash
cd /home/cmm/icocnn
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/cmm/miniconda3/envs/icocnn/bin/python -B IFAN_Edge/scripts/run_v20_locata_comparison.py
/home/cmm/miniconda3/envs/icocnn/bin/python -B IFAN_Edge/scripts/run_v20_locata_streaming.py
/home/cmm/miniconda3/envs/icocnn/bin/python -B IFAN_Edge/scripts/summarize_v20_locata_comparison.py
```""",
    ]
    (out/"RESULTS.md").write_text("\n\n".join(results)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    out = parser.parse_args().output
    assert read_json(out/"p0_p1_status.json")["recordings"] == 23
    stream = read_json(out/"stream/status.json")
    assert stream["recordings"] == 10
    assert stream["gate_decision_sha256"] == digest(out/"gate_decision.json")
    parity = read_csv(out/"stream/offline_parity.csv")
    assert len(parity) == 40
    stream["max_angle"] = max(float(x["max_offline_difference_deg"]) for x in parity)
    rows = read_csv(out/"p1_paired_per_recording.csv")
    assert len(rows) == 115
    p1 = p1_summaries(out,read_json(out/"prediction_index.json"),rows)
    queries = read_csv(out/"stream/query_results.csv")
    p2 = p2_summaries(queries,"audio_requirement")+p2_summaries(queries,"cpu_replay")
    gamf = gamf_table(read_csv(out/"gamf_task1_per_recording.csv"))
    for path, data in (("p1_summary.csv",p1),("p2_summary.csv",p2),("gamf_task1_summary.csv",gamf)):
        csv_out(out/path,data)
    render(out,read_json(out/"gate_decision.json"),read_csv(out/"p0_per_recording.csv"),p1,p2,gamf,
           read_json(out/"p1_paired_bootstrap.json"),stream)
    related = ("RESULTS.md","paper_tables_zh.md","p1_summary.csv","p2_summary.csv","gamf_task1_summary.csv",
               "p0_gate_per_window.csv","p0_array_replay.csv","p1_paired_per_recording.csv","stream/query_results.csv",
               "stream/incremental_timings.csv","stream/offline_parity.csv")
    write_json(out/"audit.json",dict(state="verified",task1_recordings=13,eval_recordings=23,
                                    dynamic_recordings=10,incremental_traces=len(parity),
                                    max_stream_offline_angle_deg=stream["max_angle"],
                                    sha256={f:digest(out/f) for f in related}))
    print(out/"paper_tables_zh.md", flush=True)


if __name__=="__main__":
    main()
