from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class OutOfMemory(RuntimeError):
    """The configuration does not fit into GPU memory. Recorded as a result, not a bug."""


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int


class Backend(ABC):
    """Common interface of all inference engines.

    ``variant`` is the resolved variant dict from the config (backend, quant, model ids,
    backend-specific options); ``settings`` are the experiment-wide settings.
    """

    def __init__(self, variant: dict, settings: dict):
        self.variant = variant
        self.settings = settings

    def prepare(self) -> None:
        """Download / convert model artifacts before measurements start (not timed, and
        GPU work done here, e.g. computing an imatrix, does not enter the VRAM peak)."""

    @abstractmethod
    def load(self) -> dict:
        """Load model + tokenizer onto the GPU; return descriptive info (sizes, versions)."""

    @abstractmethod
    def generate(self, messages: list[dict], max_new_tokens: int) -> Generation:
        """Greedy (deterministic) generation for one chat conversation."""

    def framework_memory(self) -> dict:
        """Framework-reported memory statistics (e.g. torch allocator peaks), if any."""
        return {}

    def close(self) -> None:
        pass


def looks_like_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(s in msg for s in ("out of memory", "cuda error: out of memory", "failed to allocate",
                                  "cudamalloc", "not enough memory", "outofmemory"))
