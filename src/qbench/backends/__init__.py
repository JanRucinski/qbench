"""Backend registry. Backends are imported lazily so that e.g. the GGUF path does not
require torch and the dummy backend requires nothing at all."""

from __future__ import annotations

import importlib

from qbench.backends.base import Backend, Generation, OutOfMemory

_REGISTRY = {
    "hf": "qbench.backends.hf:HFBackend",
    "gguf": "qbench.backends.gguf_server:LlamaServerBackend",       # official llama.cpp binary
    "gguf-python": "qbench.backends.gguf:GGUFPythonBackend",        # llama-cpp-python in-process
    "dummy": "qbench.backends.dummy:DummyBackend",
}


def register(name: str, target: str) -> None:
    """Register an additional backend, e.g. register('exl2', 'mypkg.exl2:Exl2Backend')."""
    _REGISTRY[name] = target


def get_backend(name: str) -> type[Backend]:
    try:
        mod, cls = _REGISTRY[name].split(":")
    except KeyError:
        raise ValueError(f"unknown backend '{name}', available: {sorted(_REGISTRY)}") from None
    return getattr(importlib.import_module(mod), cls)


__all__ = ["Backend", "Generation", "OutOfMemory", "get_backend", "register"]
