"""NVML board telemetry and repeated-workload energy, with no extra packages.

Power readings are sensor observations, not per-kernel attribution. Keep the
raw trace and measure a long steady workload; query cadence is not sensor rate.
"""
from __future__ import annotations

import ctypes as ct
import math
import os
import statistics
import threading
import time


class TelemetryError(RuntimeError):
    pass


class ProcessInfo(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("memory", ct.c_ulonglong),
                ("gpu_instance", ct.c_uint), ("compute_instance", ct.c_uint)]


class NvmlMeter:
    def __init__(self, cuda_ordinal: int):
        # Driver ordinals follow CUDA_VISIBLE_DEVICES; NVML ordinals do not.
        # Resolve the CUDA device to its PCI bus ID rather than assume GPU 0.
        driver = ct.CDLL("libcuda.so.1")
        cuda_device = ct.c_int()
        pci = ct.create_string_buffer(32)
        for function, arguments in ((driver.cuInit, (0,)),
                                    (driver.cuDeviceGet, (ct.byref(cuda_device), cuda_ordinal)),
                                    (driver.cuDeviceGetPCIBusId, (pci, len(pci), cuda_device))):
            code = function(*arguments)
            if code != 0:
                raise TelemetryError(f"CUDA device identity lookup failed: {code}")
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.check(self.lib.nvmlInit_v2())
        self.handle = ct.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByPciBusId_v2(pci, ct.byref(self.handle)))
        self.identity = {"pci_bus_id": pci.value.decode(), "boundary": "NVML GPU board including memory; excludes host"}
        for key, function in (("name", "nvmlDeviceGetName"), ("uuid", "nvmlDeviceGetUUID")):
            value = ct.create_string_buffer(96)
            self.check(getattr(self.lib, function)(self.handle, value, len(value)))
            self.identity[key] = value.value.decode()

    def check(self, code):
        if code:
            self.lib.nvmlErrorString.restype = ct.c_char_p
            raise TelemetryError(self.lib.nvmlErrorString(code).decode())

    def close(self):
        self.check(self.lib.nvmlShutdown())

    def power_w(self):
        value = ct.c_uint()
        self.check(self.lib.nvmlDeviceGetPowerUsage(self.handle, ct.byref(value)))
        return value.value / 1000.0

    def energy_j(self):
        value = ct.c_ulonglong()
        function = getattr(self.lib, "nvmlDeviceGetTotalEnergyConsumption", None)
        if function is None or function(self.handle, ct.byref(value)) != 0:
            return None
        return value.value / 1000.0

    def foreign_compute_pids(self):
        capacity = ct.c_uint(1024)
        processes = (ProcessInfo * capacity.value)()
        self.check(self.lib.nvmlDeviceGetComputeRunningProcesses_v2(
            self.handle, ct.byref(capacity), processes))
        return sorted({int(p.pid) for p in processes[:capacity.value] if p.pid != os.getpid()})


def integrate_power(samples, start_s, end_s):
    """Trapezoidal J, clipped to a bracketed monotonic-time interval."""
    if not all(math.isfinite(v) for v in (start_s, end_s)) or end_s <= start_s or len(samples) < 2:
        raise ValueError("Need a positive interval and at least two power samples")
    if samples[0][0] > start_s or samples[-1][0] < end_s:
        raise ValueError("Power trace does not bracket measurement interval")
    energy = 0.0
    for (t0, p0), (t1, p1) in zip(samples, samples[1:]):
        if not all(math.isfinite(v) for v in (t0, p0, t1, p1)) or t1 <= t0 or min(p0, p1) < 0:
            raise ValueError("Invalid power or non-increasing timestamps")
        lo, hi = max(start_s, t0), min(end_s, t1)
        if hi <= lo:
            continue
        pl = p0 + (p1 - p0) * (lo - t0) / (t1 - t0)
        ph = p0 + (p1 - p0) * (hi - t0) / (t1 - t0)
        energy += (pl + ph) * 0.5 * (hi - lo)
    return energy


class PowerTrace:
    def __init__(self, meter, interval_s):
        self.meter, self.interval = meter, interval_s
        self.samples, self.errors, self.foreign_pids = [], [], set()
        self.stop = threading.Event()

    def sample(self):
        power = self.meter.power_w()
        self.samples.append((time.perf_counter(), power))

    def poll(self):
        while not self.stop.wait(self.interval):
            try:
                self.sample()
                self.foreign_pids.update(self.meter.foreign_compute_pids())
            except (TelemetryError, OSError) as exc:
                self.errors.append(str(exc))
                return

    def __enter__(self):
        self.sample()
        self.foreign_pids.update(self.meter.foreign_compute_pids())
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()
        self.foreign_pids.update(self.meter.foreign_compute_pids())


def measure_energy(operation, synchronize, meter, duration_s=10.0, idle_s=2.0, interval_s=0.05,
                   frames_per_workload=227, active_stabilize_s=3.0):
    if duration_s < 5 or not 0.01 <= interval_s <= 1 or not 1 <= idle_s <= 30:
        raise ValueError("Require duration >= 5 s, idle 1..30 s, interval 0.01..1 s")
    if meter.foreign_compute_pids():
        raise TelemetryError("Other compute processes are using this GPU")
    synchronize()
    time.sleep(idle_s)  # Allow the post-warmup sensor/power state to settle.
    with PowerTrace(meter, interval_s) as idle:
        idle_start = time.perf_counter()
        time.sleep(idle_s)
        idle_end = time.perf_counter()
    idle_power = integrate_power(idle.samples, idle_start, idle_end) / (idle_end - idle_start)
    # NVML power and cumulative energy sensors may update with a delay. Begin
    # the active measurement after sustaining this same workload for a while.
    stabilize_start = time.perf_counter()
    while time.perf_counter() - stabilize_start < active_stabilize_s:
        operation()
    synchronize()
    with PowerTrace(meter, interval_s) as active:
        e0 = meter.energy_j()
        start = time.perf_counter()
        count = 0
        while time.perf_counter() - start < duration_s:
            operation()
            count += 1
        synchronize()
        end = time.perf_counter()
        e1 = meter.energy_j()
    duration = end - start
    sampled_j = integrate_power(active.samples, start, end)
    counter_j = None if e0 is None or e1 is None or e1 <= e0 else e1 - e0
    total_j = sampled_j if counter_j is None else counter_j
    errors = idle.errors + active.errors
    foreign = sorted(idle.foreign_pids | active.foreign_pids)
    agreement = None if counter_j is None else abs(counter_j - sampled_j) / max(counter_j, sampled_j)
    quality_issues = []
    if agreement is not None and agreement > 0.10:
        quality_issues.append("Energy counter and sampled-power integral differ by more than 10%; sensor settling or timing requires review")
    if total_j / duration <= idle_power:
        quality_issues.append("Active average power is not above the idle baseline; idle subtraction is unreliable")
    valid = not errors and not foreign and not quality_issues
    trace_origin = idle.samples[0][0]
    return {
        "status": "measured_no_compute_contention_detected" if valid else "invalid_telemetry_contention_or_sensor_quality",
        "device": meter.identity,
        "valid_for_energy_analysis": valid,
        "foreign_compute_pids": foreign, "telemetry_errors": errors,
        "sensor_quality_issues": quality_issues,
        "counter_vs_power_integral_relative_difference": agreement,
        "active_stabilization_s": active_stabilize_s,
        "measurement": "steady repeated workload, including idle board power and loop overhead",
        "energy_method": "NVML total-energy counter delta" if counter_j is not None else "trapezoidal NVML power trace",
        "workload_repetitions": count, "frames_per_workload": frames_per_workload,
        "active_duration_s": duration, "idle_board_power_w": idle_power,
        "active_average_board_power_w": total_j / duration,
        "sampled_peak_power_w": max(p for _, p in active.samples),
        "sampled_power_integral_j": sampled_j, "energy_counter_delta_j": counter_j,
        "energy_j_per_workload": total_j / count if valid else None,
        "energy_j_per_frame": total_j / (count * frames_per_workload) if valid else None,
        "idle_subtracted_energy_j_per_workload": (total_j - idle_power * duration) / count if valid else None,
        "mean_repeated_workload_ms": duration * 1000 / count,
        "edp_j_s_per_workload": (total_j / count) * (duration / count) if valid else None,
        "requested_query_interval_s": interval_s,
        "observed_median_query_gap_s": statistics.median(b[0] - a[0] for a, b in zip(active.samples, active.samples[1:])),
        "note": "Query cadence is not sensor refresh rate. Short-kernel power is not individually resolved. Idle-subtracted energy is secondary and can be negative with sensor noise. Graphics/background activity may remain undetected.",
        "intervals_s": {"idle": [idle_start - trace_origin, idle_end - trace_origin],
                        "active": [start - trace_origin, end - trace_origin]},
        "raw_trace": {"columns": ["relative_monotonic_s", "board_power_w"],
                      "idle": [[t - trace_origin, p] for t, p in idle.samples],
                      "active": [[t - trace_origin, p] for t, p in active.samples]},
    }
