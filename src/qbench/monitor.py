"""GPU resource instrumentation based on NVML.

A background thread samples device memory usage so that the *peak* VRAM can be
measured uniformly for every backend (PyTorch/bitsandbytes and llama.cpp alike).
Per-process accounting is not available under Windows WDDM, therefore the device-wide
value is used and a baseline taken right before model loading is subtracted.
Energy is read from the hardware energy counter (Volta+) when available, otherwise
integrated from power samples.
"""

from __future__ import annotations

import threading
import time


class GpuMonitor:
    def __init__(self, gpu_index: int = 0, interval_ms: int = 20):
        self.interval = interval_ms / 1000.0
        self.available = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak = 0
        self._energy_integrated_j = 0.0
        self._has_counter = False
        self._counter_start_mj = 0
        self.info: dict = {}
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            name = pynvml.nvmlDeviceGetName(self._h)
            self.info = {
                "gpu_name": name.decode() if isinstance(name, bytes) else name,
                "gpu_total_mb": pynvml.nvmlDeviceGetMemoryInfo(self._h).total / 2**20,
            }
            try:
                self._counter_start_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._h)
                self._has_counter = True
            except pynvml.NVMLError:
                self._has_counter = False
            self.available = True
        except Exception as exc:  # no NVIDIA GPU / no pynvml -> run without instrumentation
            self.info = {"nvml_error": repr(exc)}

    # -- raw reads ---------------------------------------------------------------
    def used_bytes(self) -> int | None:
        if not self.available:
            return None
        return int(self._nvml.nvmlDeviceGetMemoryInfo(self._h).used)

    def _power_w(self) -> float:
        try:
            return self._nvml.nvmlDeviceGetPowerUsage(self._h) / 1000.0
        except self._nvml.NVMLError:
            return 0.0

    # -- sampling thread -----------------------------------------------------------
    def _loop(self) -> None:
        last_t, last_p = time.perf_counter(), self._power_w()
        while not self._stop.is_set():
            used = self.used_bytes()
            now, p = time.perf_counter(), self._power_w()
            with self._lock:
                if used is not None and used > self._peak:
                    self._peak = used
                self._energy_integrated_j += (p + last_p) / 2 * (now - last_t)
            last_t, last_p = now, p
            self._stop.wait(self.interval)

    def start(self) -> "GpuMonitor":
        if self.available:
            self._peak = self.used_bytes() or 0
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread:
            self._stop.set()
            self._thread.join(timeout=2)
            self._thread = None

    # -- readings ----------------------------------------------------------------
    def peak_bytes(self) -> int | None:
        if not self.available:
            return None
        cur = self.used_bytes() or 0
        with self._lock:
            self._peak = max(self._peak, cur)
            return self._peak

    def reset_peak(self) -> None:
        if self.available:
            with self._lock:
                self._peak = self.used_bytes() or 0

    def energy_j(self) -> float | None:
        """Monotonic energy reading in joules (difference two readings for a phase)."""
        if not self.available:
            return None
        if self._has_counter:
            try:
                return (self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._h) - self._counter_start_mj) / 1000.0
            except self._nvml.NVMLError:
                self._has_counter = False
        with self._lock:
            return self._energy_integrated_j

    @property
    def energy_source(self) -> str:
        return "nvml_energy_counter" if self._has_counter else "integrated_power_samples"
