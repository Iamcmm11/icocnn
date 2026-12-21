#!/usr/bin/env python3
"""Run isolated, traceable PL experiments without changing the frozen model."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


SOURCE = Path(__file__).resolve().parents[1]
ACCELERATOR = SOURCE / "feature_maba/accelerator"
FIXTURE = ACCELERATOR / "artifacts/data_b0_full_chain/locata_task135_recording1_227"
MABA_DATA = ACCELERATOR / "artifacts/data_b0_window"
CHECKPOINT_SHA = "00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13"
R1_FLAGS = [
    "-DIFAN_STAGE1_INPUT_W=18", "-DIFAN_STAGE1_INPUT_I=4",
    "-DIFAN_STAGE1_WEIGHT_W=20", "-DIFAN_STAGE1_WEIGHT_I=4",
    "-DIFAN_STAGE1_ACT_W=24", "-DIFAN_STAGE1_ACT_I=8",
    "-DIFAN_STAGE1_ACC_W=40", "-DIFAN_STAGE1_ACC_I=18",
    "-DIFAN_OC_PAR_FACTOR=2", "-DIFAN_R1_OC_PAR_FACTOR=2",
    "-DIFAN_TEMPORAL_FOLDED=1",
]
MABA_FLAGS = [
    "-DMABA_LANES=4", "-DMABA_FULL_FIXED=1",
    "-DMABA_ACT_WIDTH=20", "-DMABA_ACT_INTEGER=7",
    "-DMABA_WEIGHT_WIDTH=16", "-DMABA_ACC_WIDTH=40",
    "-DMABA_ACC_INTEGER=14", "-DMABA_VAR_WIDTH=24",
    "-DMABA_VAR_INTEGER=10", "-DMABA_VAR_ACC_WIDTH_EXTRA=2",
    "-DMABA_VAR_ACC_INTEGER_EXTRA=2", "-DMABA_VAR_WORK_WIDTH_EXTRA=12",
    "-DMABA_VAR_WORK_INTEGER_EXTRA=2", "-DMABA_LINEAR_UNROLL=1",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def snapshot(destination):
    identities = {}
    for directory in ("r1_block", "full_stage1_legacy", "feature_maba/accelerator"):
        for path in sorted((SOURCE / directory).iterdir()):
            if path.suffix not in (".cpp", ".hpp", ".tcl", ".py") or not path.is_file():
                continue
            target = destination / path.relative_to(SOURCE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(path), str(target))
            identities[str(path.relative_to(SOURCE))] = sha256(target)
    shutil.copy2(str(SOURCE / "run_hls.tcl"), str(destination / "run_hls.tcl"))
    identities["run_hls.tcl"] = sha256(destination / "run_hls.tcl")
    return identities


def run_tool(settings, script, environment, directory, log_name):
    command = ["bash", "-c", 'source "$1" && shift && exec "$@"', "bash",
               str(settings), "vitis_hls", "-l", str(directory / (log_name + ".log")),
               "-f", str(script)]
    with (directory / (log_name + ".console.log")).open("w") as log:
        return subprocess.call(command, cwd=str(directory), env=environment,
                               stdout=log, stderr=subprocess.STDOUT)


def run_residency_controls(settings, sources, directory):
    include = settings.parent / "Vitis/2024.2/include"
    accelerator = sources / "feature_maba/accelerator"
    command = ["g++", "-std=c++14", "-O2", "-DMABA_FIXED_STATE=1",
               "-DMABA_GATE_LUT=1", "-DMABA_PS_PL=1"] + MABA_FLAGS + [
                   "-I" + str(include), str(accelerator / "test_maba_residency.cpp"),
                   str(accelerator / "maba_fixed_window.cpp"), "-o", str(directory / "controls")]
    write_json(directory / "build_command.json", command)
    with (directory / "build.log").open("w") as log:
        code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)
    if code:
        return code
    with (directory / "controls.log").open("w") as log:
        return subprocess.call([str(directory / "controls"), str(MABA_DATA)],
                               stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("cached_chain", "temporal_o2_rtl",
                                                "maba_fixed", "maba_fp32", "maba_controls",
                                                "conv_indexed", "conv_indexed_cached", "conv_geometry",
                                                "conv_cached_p1", "conv_cached_p2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel-recordings", action="store_true",
                        help="cached_chain only: replay independent recording resets in separate CSim processes")
    parser.add_argument("--settings", type=Path,
                        default=Path("/mnt/disk2/cmm/IFAN_Edge_outputs/amd_install/vitis/2024.2/settings64.sh"))
    parser.add_argument("--python", type=Path,
                        default=Path("/home/cmm/miniconda3/envs/icocnn/bin/python"))
    args = parser.parse_args()
    if args.parallel_recordings and args.experiment != "cached_chain":
        parser.error("--parallel-recordings applies only to cached_chain")
    output = args.output.resolve()
    if output.exists():
        parser.error("output must be a new directory; previous runs are never overwritten")
    fixture_manifest = json.loads((FIXTURE / "manifest.json").read_text())
    checkpoint = Path(fixture_manifest["checkpoint"])
    if fixture_manifest["checkpoint_sha256"] != CHECKPOINT_SHA or sha256(checkpoint) != CHECKPOINT_SHA:
        parser.error("frozen checkpoint identity mismatch")
    if not args.settings.is_file():
        parser.error("Vitis settings script is missing")
    output.mkdir(parents=True)
    sources = output / "source"
    source_hashes = snapshot(sources)
    input_hashes = {str(p.relative_to(FIXTURE)): sha256(p)
                    for p in sorted(FIXTURE.rglob("*")) if p.is_file()}
    input_hashes["maba_weights.bin"] = sha256(MABA_DATA / "weights.bin")
    if args.experiment.startswith("maba_"):
        input_hashes.update({"maba/" + p.name: sha256(p)
                             for p in sorted(MABA_DATA.iterdir()) if p.is_file()})
    flags = list(R1_FLAGS)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("ICO_HLS_", "MABA_")):
            del env[key]
    env.update({"ICO_HLS_SOURCE_DIR": str(sources), "ICO_HLS_PROJECT_ROOT": str(output),
                "ICO_HLS_PROJECT": args.experiment, "ICO_HLS_PART": "xczu7ev-ffvc1156-2-e",
                "ICO_HLS_CLOCK": "5.0"})
    script = sources / "run_hls.tcl"
    if args.experiment == "cached_chain":
        flags += ["-DIFAN_SPLIT_PIPELINE=1", "-DIFAN_R1_CACHE_CONV_WEIGHT=1",
                  "-DIFAN_TEMPORAL_OC_PAR_FACTOR=1"] + MABA_FLAGS
        (output / "outputs").mkdir()
        env.update({"ICO_HLS_MODULE": "shared_split", "ICO_HLS_MODE": "csim",
                    "ICO_HLS_TOP_OVERRIDE": "ifan_shared_r1_maba_top",
                    "ICO_HLS_TEST_DATA": " ".join(map(str, (FIXTURE, MABA_DATA, output / "outputs")))})
        if args.parallel_recordings:
            env["ICO_HLS_TEST_DATA"] += " 0"
    elif args.experiment == "temporal_o2_rtl":
        flags += ["-DIFAN_QUICK_COSIM=1", "-DIFAN_TEMPORAL_OC_PAR_FACTOR=2"]
        env.update({"ICO_HLS_MODULE": "r1_temporal_norm", "ICO_HLS_MODE": "cosim",
                    "ICO_HLS_TOP_OVERRIDE": "ifan_r1_temporal_norm_top",
                    "ICO_HLS_TEST_DATA": str(FIXTURE)})
    elif args.experiment.startswith("conv_"):
        flags = [f for f in R1_FLAGS if not f.startswith(("-DIFAN_OC_PAR_FACTOR=",
                                                        "-DIFAN_R1_OC_PAR_FACTOR=",
                                                        "-DIFAN_TEMPORAL_"))]
        parallelism = 2 if args.experiment == "conv_cached_p2" else 1
        flags += ["-DIFAN_OC_PAR_FACTOR=%d" % parallelism,
                  "-DIFAN_R1_OC_PAR_FACTOR=%d" % parallelism]
        if args.experiment.startswith("conv_cached_"):
            flags.append("-DIFAN_R1_CACHE_CONV_WEIGHT=1")
        indexed = args.experiment in ("conv_indexed", "conv_indexed_cached")
        if indexed:
            flags.append("-DIFAN_R1_GENERIC_INDEX=1")
        if args.experiment == "conv_indexed_cached":
            flags.append("-DIFAN_R1_CACHE_KERNEL_INDEX=1")
        (output / "outputs").mkdir()
        env.update({"ICO_HLS_MODULE": "r1_convico_indexed" if indexed else "r1_convico",
                    "ICO_HLS_MODE": "csim_synth",
                    "ICO_HLS_TOP_OVERRIDE": "ifan_r1_convico_indexed_top" if indexed else "ifan_r1_convico_top",
                    "ICO_HLS_TEST_DATA": str(FIXTURE) + " " + str(output / "outputs")})
    else:
        flags = list(MABA_FLAGS) + ["-DMABA_PS_PL=1",
                                   "-DMABA_FP32_RESIDENT=" + str(int(args.experiment == "maba_fp32"))]
        env.update(dict(flag[2:].split("=", 1) for flag in flags))
        (output / "outputs").mkdir()
        env.update({"MABA_PART": "xczu7ev-ffvc1156-2-e", "MABA_CLOCK_NS": "5.0", "MABA_T": "6",
                    "MABA_WIN_MODE": "synth", "MABA_WIN_CSIM_WINDOWS": "0",
                    "MABA_WIN_CSIM_SCENES": "4", "MABA_DATA": str(MABA_DATA),
                    "MABA_WIN_ROOT": str(output), "MABA_WIN_OUTPUT": str(output / "outputs")})
        script = sources / "feature_maba/accelerator/run_window.tcl"
    env["ICO_HLS_CPPFLAGS"] = " ".join(flags)
    manifest = {"experiment": args.experiment, "status": "running",
                "runner_pid": os.getpid(), "parallel_recordings": args.parallel_recordings,
                "started_unix": time.time(), "checkpoint_sha256": CHECKPOINT_SHA,
                "target_part": env["ICO_HLS_PART"], "target_clock_ns": 5,
                "scope": ("HLS CSim" if args.experiment == "cached_chain" else
                          "single-IP two-window RTL co-simulation" if args.experiment == "temporal_o2_rtl" else
                          "ConvIco five-block four-window CSim and single-IP HLS synthesis; index ablation" if args.experiment.startswith("conv_") else
                          "native HLS-type MABA storage/control equivalence" if args.experiment == "maba_controls" else
                          "MABA four-scene CSim and single-IP HLS synthesis; fixed arithmetic, residency ablation"),
                "compile_flags": flags, "source_sha256": source_hashes,
                "fixture_sha256": input_hashes,
                "environment": {k: v for k, v in env.items() if k.startswith(("ICO_HLS_", "MABA_"))}}
    write_json(output / "run_manifest.json", manifest)
    if args.experiment == "maba_controls":
        code = run_residency_controls(args.settings, sources, output)
        manifest["native_exit_code"] = code
    else:
        code = run_tool(args.settings, script, env, output, args.experiment)
        manifest["hls_exit_code"] = code
    if code == 0 and args.parallel_recordings:
        binary = output / "cached_chain/sol1/csim/build/csim.exe"
        workers = []
        for recording in (1, 2):
            log = (output / ("recording_%d.csim.log" % recording)).open("w")
            command = [str(binary), str(FIXTURE), str(MABA_DATA), str(output / "outputs"), str(recording)]
            workers.append((recording, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log))
        for recording, process, log in workers:
            result = process.wait()
            log.close()
            manifest["recording_%d_exit_code" % recording] = result
            if result:
                code = code or result
    if code == 0 and args.experiment == "cached_chain":
        command = [str(args.python), str(ACCELERATOR / "evaluate_shared_r1_maba_doa.py"),
                   "--fixtures", str(FIXTURE), "--outputs", str(output / "outputs"),
                   "--report", str(output / "doa_report.json")]
        with (output / "readout_check.log").open("w") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)
        manifest["readout_exit_code"] = code
        previous = ACCELERATOR / "artifacts/shared_split_csim_227_o1_afterfix_20261120/outputs"
        comparisons = []
        for path in sorted((output / "outputs").glob("*.bin")):
            old = previous / path.name
            comparisons.append({"file": path.name, "sha256": sha256(path),
                                "identical_to_uncached": old.is_file() and sha256(path) == sha256(old)})
        write_json(output / "cache_comparison.json", comparisons)
        if len(comparisons) != 39 or not all(x["identical_to_uncached"] for x in comparisons):
            code = code or 1
    manifest.update({"status": "passed" if code == 0 else "failed",
                     "finished_unix": time.time(), "exit_code": code})
    manifest["elapsed_seconds"] = manifest["finished_unix"] - manifest["started_unix"]
    write_json(output / "run_manifest.json", manifest)
    print(json.dumps({"output": str(output), "status": manifest["status"],
                      "elapsed_seconds": manifest["elapsed_seconds"]}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
