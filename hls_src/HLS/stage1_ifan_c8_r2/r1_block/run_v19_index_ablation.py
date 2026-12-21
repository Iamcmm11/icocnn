#!/usr/bin/env python3
"""Compare the runtime, BRAM-preloaded, and geometric IcoConv index paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from collect_thesis_supplement import compare_outputs, metrics

CASES = ("conv_indexed", "conv_indexed_cached", "conv_geometry")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run(root, name):
    command = [sys.executable, str(Path(__file__).with_name("run_thesis_supplement.py")),
               name, "--output", str(root / name)]
    with (root / f"{name}.log").open("w") as stream:
        return subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT)


def collect(root):
    estimates = {}
    for name in CASES:
        report_directory = root / name / name / "sol1/syn/report"
        report = report_directory / "csynth.xml"
        if not report.is_file():
            continue
        estimates[name] = metrics(report)
        estimate = estimates[name]
        estimate["report"] = str(report)
        summary = report_directory / "csynth.rpt"
        estimate["index_axi_read_schedule"] = [line.strip() for line in summary.read_text().splitlines()
                                               if "m_axi_gmem1" in line and "| kernel_idx " in line]
        if name == "conv_indexed_cached":
            engine = report_directory / "ico_conv_r1_main_engine_impl_true_s_csynth.xml"
            candidates = [ET.parse(path) for path in report_directory.glob("ifan_r1_convico_indexed_top_Pipeline*_csynth.xml")]
            (preload_xml, loop), = [(xml, element) for xml in candidates
                                     for element in xml.findall(".//SummaryOfLoopLatency/*")
                                     if element.tag.endswith("preload_index")]
            estimate.update(preload_module_cycles=int(preload_xml.findtext(".//Worst-caseLatency")),
                            preload_loop_ii=int(loop.findtext("PipelineII")),
                            preload_loop_iterations=int(loop.findtext("TripCount")),
                            compute_module_cycles=int(ET.parse(engine).findtext(".//Worst-caseLatency")))
    comparisons = [compare_outputs(root, CASES[0], name, 20) for name in CASES[1:]]
    write_json(root / "results.json", dict(estimates=estimates, comparisons=comparisons,
                                          index_table_bytes=331776,
                                          scope="single-IP HLS CSim and CSynth"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    if args.collect_only:
        collect(root)
        return
    root.mkdir(parents=True)
    status = {"stage": "csim_and_csynth", "cases": {}}
    write_json(root / "status.json", status)
    try:
        with ThreadPoolExecutor(max_workers=len(CASES)) as pool:
            jobs = {name: pool.submit(run, root, name) for name in CASES}
            for name, job in jobs.items():
                status["cases"][name] = job.result()
                write_json(root / "status.json", status)
        collect(root)
        status["stage"] = "complete" if all(code == 0 for code in status["cases"].values()) else "incomplete"
    except Exception as error:
        status.update(stage="failed", error=str(error))
        raise
    finally:
        write_json(root / "status.json", status)


if __name__ == "__main__":
    main()
