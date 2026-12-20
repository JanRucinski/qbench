"""Snapshot of the software/hardware environment, stored with every experiment."""

from __future__ import annotations

import datetime as dt
import platform
import subprocess
import sys
from importlib import metadata

PACKAGES = ("qbench", "torch", "transformers", "accelerate", "bitsandbytes", "llama_cpp_python",
            "datasets", "huggingface_hub", "numpy", "pandas", "nvidia-ml-py")


def _pkg_versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def _gpu() -> dict:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        dec = lambda x: x.decode() if isinstance(x, bytes) else x  # noqa: E731
        cuda = pynvml.nvmlSystemGetCudaDriverVersion()
        return {
            "name": dec(pynvml.nvmlDeviceGetName(h)),
            "memory_total_mb": pynvml.nvmlDeviceGetMemoryInfo(h).total / 2**20,
            "driver": dec(pynvml.nvmlSystemGetDriverVersion()),
            "cuda_driver": f"{cuda // 1000}.{(cuda % 1000) // 10}",
            "power_limit_w": pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
        }
    except Exception as exc:
        return {"error": repr(exc)}


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=5, check=True).stdout.strip()
    except Exception:
        return None


def _ram_gb() -> float | None:
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMSTAT()
            st.dwLength = ctypes.sizeof(MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullTotalPhys / 2**30
        import os
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except Exception:
        return None


def snapshot() -> dict:
    return {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "ram_gb": _ram_gb(),
        "gpu": _gpu(),
        "packages": _pkg_versions(),
        "git_commit": _git_commit(),
    }
