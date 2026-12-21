#!/usr/bin/env python3
"""Drive the archived P2/O1/MABA4 hierarchy with AXI fixtures and score its outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = Path("/mnt/disk2/cmm/IFAN_Edge_outputs")
ACCELERATOR = HERE.parent / "feature_maba/accelerator"
SETTINGS = ARCHIVE / "amd_install/vitis/2024.2/settings64.sh"
CONV = ARCHIVE / "pl_accel_tG5DnS/packages_p2/conv"
TEMP = ARCHIVE / "ifan_shared_temporal_afterfix_20261120/packages/temporal_o1"
MABA = ARCHIVE / "pl_accel_tG5DnS/packages_p2/maba"
PACKAGES = (CONV, TEMP, MABA)
WORDS = 11520
PING = 0x40000000
PONG = 0x40010000
CONVOLVED = 0x40020000
SMOKE = "task1_recording1_benchmark2_smoke"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registers(package):
    header, = package.glob("drivers/*/src/*_hw.h")
    offsets = re.findall(r"#define \w+_CONTROL_ADDR_(\w+)\s+(0x[\da-fA-F]+)", header.read_text())
    return {field: int(offset, 16) for field, offset in offsets}, header


def data_words(path, shape=None):
    words = np.fromfile(path, dtype="<u4")
    return words.reshape(shape) if shape else words


class DDRImage:
    def __init__(self):
        self.address = 0x10000
        self.arrays = []

    def place(self, words):
        address = self.address
        self.arrays.append((address, words.flatten()))
        self.address += (words.size * 4 + 255) & ~255
        if self.address >= 0x100000:
            raise ValueError("Weights overlap output storage")
        return address

    def export(self, path):
        with path.open("w") as file:
            for address, words in self.arrays:
                file.write(f"@{address // 4:x}\n")
                np.savetxt(file, words, fmt="%08x")


def load_layout(image, root, maba_bin):
    blocks = []
    for name in ("fusion0", "fusion1", "fusion2", "fusion3", "final"):
        directory = root / "r1_blocks_task1" / name
        conv = data_words(directory / "conv_weight.bin", (8, 8, 6, 7))
        bias = data_words(directory / "conv_bias.bin", (8,))
        conv_ports = {f"CONV_WEIGHT_{bank}_{tap}_DATA": image.place(conv[bank::2, :, :, tap])
                      for bank in range(2) for tap in range(7)}
        conv_ports.update({f"CONV_BIAS_{bank}_DATA": image.place(bias[bank::2]) for bank in range(2)})
        temporal_ports = {f"{field.upper()}_DATA": image.place(data_words(directory / f"{field}.bin"))
                          for field in ("temporal_weight", "temporal_bias", "norm_gamma", "norm_beta")}
        blocks.append((conv_ports, temporal_ports))
    geometry = image.place(data_words(root / "r1_blocks_task1/fusion0/reorder_r1.bin", (720,)))
    return blocks, geometry, image.place(data_words(maba_bin, (864,)))


def descriptors(regs, layout, valid, reset, output_address):
    conv_registers, temporal_registers, maba_registers = regs
    blocks, geometry, maba = layout
    words = []

    def core(base, mapping, pointers, scalars, final=False):
        for field, address in pointers.items():
            offset = base + mapping[field]
            words.append((address << 32) | offset)
            words.append(offset + 4)
        for field, value in scalars.items():
            words.append((value << 32) | (base + mapping[field]))
        control = base + mapping["AP_CTRL"]
        words.append((1 << 32) | control)
        words.append((int(final) << 97) | (1 << 96) | (2 << 64) | (2 << 32) | control)

    for index, (conv_ports, temporal_ports) in enumerate(blocks):
        source, target = (PING, PONG) if index % 2 == 0 else (PONG, PING)
        core(0x10000, conv_registers, dict(conv_ports, INPUT_R_DATA=source, REORDER_R1_DATA=geometry,
                                          OUTPUT_R_DATA=CONVOLVED), {})
        core(0x20000, temporal_registers, dict(temporal_ports, CONV_OUTPUT_DATA=CONVOLVED, OUTPUT_R_DATA=target),
             dict(BLOCK_INDEX_DATA=index, VALID_FRAMES_DATA=valid, RESET_DATA=reset, APPLY_RELU_DATA=int(index < 4)))
    core(0x30000, maba_registers, dict(INPUT_R_DATA=PONG, WEIGHTS_DATA=maba, OUTPUT_R_DATA=output_address),
         dict(VALID_FRAMES_DATA=valid, RESET_DATA=reset), final=True)
    return words


def window(path, index):
    return data_words(path).reshape(-1, WORDS)[index]


def prepare(directory, paired):
    fixtures = directory / "fixtures"
    fixtures.mkdir()
    regs_and_headers = [registers(package) for package in PACKAGES]
    regs = [item[0] for item in regs_and_headers]
    image = DDRImage()
    b0_root = ACCELERATOR / "artifacts/data_b0_full_chain/locata_task135_recording1_227"
    b0 = load_layout(image, b0_root, ACCELERATOR / "artifacts/data_b0_window/weights.bin")
    dual = load_layout(image, paired / "fixtures", paired / "fixtures/weights.bin")
    image.export(fixtures / "ddr.mem")
    b0_reference = ARCHIVE / "thesis_supplement_20261128/cached_chain_o1_parallel/outputs/task1_recording1_window0.bin"
    scenarios = [
        ("b0_first", b0, window(b0_root / "task1_recording1_input.bin", 0),
         data_words(b0_reference, (WORDS,)), 6, 1, 0)]
    inputs = paired / "fixtures" / f"{SMOKE}_input.bin"
    valid = np.fromfile(paired / "fixtures" / f"{SMOKE}_valid_frames.bin", dtype="<i4")
    if valid.tolist() != [6, 6, 1]:
        raise ValueError("Unexpected dual-feature short CSim fixture")
    for stall, order in ((0, (0, 1, 2, 0)), (1, (0, -1, 1, 2, 0))):
        for occurrence, index in enumerate(order):
            reset = int(index == 0)
            name = f"dual_stall{stall}_{occurrence}"
            if index < 0:
                feature = np.full(WORDS, 17.0, dtype="<f4").view("<u4")
                reference = np.zeros(WORDS, dtype="<u4")
                scenarios.append((name + "_empty", dual, feature, reference, 0, 0, stall))
            else:
                reference = data_words(paired / "outputs" / f"{SMOKE}_window{index}.bin", (WORDS,))
                scenarios.append((name, dual, window(inputs, index), reference, int(valid[index]), reset, stall))
    with (fixtures / "cases.txt").open("w") as case_file, (fixtures / "descriptors.mem").open("w") as command_file:
        case_file.write(f"{len(scenarios)}\n")
        offset = 0
        for index, (label, layout, _, _, valid_frames, reset, stall) in enumerate(scenarios):
            output_addr = 0x100000 + index * 0x10000
            commands = descriptors(regs, layout, valid_frames, reset, output_addr)
            case_file.write(f"{label} {offset} {len(commands)} {output_addr:08x} {valid_frames} {reset} {stall}\n")
            command_file.writelines(f"{word:032x}\n" for word in commands)
            offset += len(commands)
    np.savetxt(fixtures / "features.mem", np.concatenate([row[2] for row in scenarios]), fmt="%08x")
    np.savetxt(fixtures / "reference.mem", np.concatenate([row[3] for row in scenarios]), fmt="%08x")
    return fixtures, scenarios, {str(header): digest(header) for _, header in regs_and_headers}


def score(log, fixtures, scenarios):
    if "V19_INTEGRATED_COMPLETE" not in log:
        raise RuntimeError("Vivado XSim did not reach transaction completion")
    measurements = {}
    for line in log.splitlines():
        if line.startswith("V19_WINDOW "):
            _, label, *values = line.split()
            measurements[label] = {key: int(value) for key, value in (item.split("=") for item in values)}
    results = []
    for label, _, _, reference, valid, _, _ in scenarios:
        dump = fixtures / f"rtl_{label}.mem"
        actual = np.array([int(line, 16) for line in dump.read_text().splitlines()], dtype="<u4")
        if actual.shape != (WORDS,) or not np.isfinite(actual.view("<f4")).all():
            raise RuntimeError(f"Missing or nonfinite RTL output: {label}")
        error = np.abs(actual.view("<f4").astype(np.float64) - reference.view("<f4"))
        rtl = measurements[label]
        if rtl["mismatches"] != int(np.count_nonzero(actual != reference)):
            raise RuntimeError(f"RTL/C comparison count differs: {label}")
        results.append(dict(case=label, **rtl, bit_exact=bool(np.array_equal(actual, reference)),
                            max_abs=float(error.max()), invalid_tail_zero=bool(
                                np.all(actual[valid * (WORDS // 6):].view("<f4") == 0)),
                            rtl_sha256=digest(dump)))
    return results


def write_status(path, status):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True)
    status_path = directory / "status.json"
    status = dict(stage="prepare", started_unix=time.time())
    write_status(status_path, status)
    try:
        fixtures, scenarios, header_hashes = prepare(directory, args.paired.resolve())
        files = ("build_integrated.tcl", "ifan_axi_sequencer.v", "tb_v19_integrated.sv")
        for name in files:
            shutil.copy2(HERE / name, directory)
        testbench = directory / files[-1]
        testbench.write_text(f'`define V19_FIXTURE_PATH "{fixtures}"\n' + testbench.read_text())
        command = ["bash", "-c", 'source "$1" && shift && exec "$@"', "bash", str(SETTINGS),
                   "vivado", "-mode", "batch", "-source", str(directory / files[0]), "-tclargs",
                   "xczu7ev-ffvc1156-2-e", str(directory / "project"),
                   *map(str, PACKAGES), "bram", str(testbench)]
        manifest = dict(command=command, driver_hashes=header_hashes,
                        ip_hashes={str(path): digest(path) for package in PACKAGES
                                   for path in sorted(package.rglob("*"))
                                   if path.is_file() and path.suffix in (".v", ".xci", ".xml")},
                        fixture_hashes={path.name: digest(path) for path in fixtures.iterdir()},
                        testbench_hashes={name: digest(directory / name) for name in files},
                        scope="Vivado behavioral XSim of archived P2 ConvIco + corrected O1 + MABA4 IP",
                        simulated_clock_ns=5, ddr="32-bit AXI bounded-memory model with deterministic stall option")
        write_status(directory / "manifest.json", manifest)
        log_path = directory / "vivado.console.log"
        status["stage"] = "vivado_xsim"
        write_status(status_path, status)
        with log_path.open("w") as log:
            code = subprocess.call(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT)
        if code:
            raise RuntimeError(f"Vivado returned {code}: {log_path}")
        results = score(log_path.read_text(), fixtures, scenarios)
        passed = all(row["bit_exact"] and row["invalid_tail_zero"] for row in results)
        write_status(directory / "results.json", dict(acceptance_pass=passed, windows=results))
        status.update(stage="complete", acceptance_pass=passed)
    except Exception as error:
        status.update(stage="failed", error=str(error))
        raise
    finally:
        status["updated_unix"] = time.time()
        write_status(status_path, status)


if __name__ == "__main__":
    main()
