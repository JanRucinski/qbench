"""Dependency-free fake backend used by tests and smoke runs of the pipeline."""

from __future__ import annotations

import hashlib
import re
import time

from qbench.backends.base import Backend, Generation, OutOfMemory

_LABELS = re.compile(r"Dozwolone etykiety: (.*)\.")


class DummyBackend(Backend):
    def load(self) -> dict:
        if self.variant.get("simulate_oom"):
            raise OutOfMemory("simulated OOM")
        self.delay = float(self.variant.get("latency_ms", 1)) / 1000.0
        return {"engine": "dummy"}

    def generate(self, messages: list[dict], max_new_tokens: int) -> Generation:
        last = messages[-1]["content"]
        labels = _LABELS.search(last).group(1).split(", ")
        h = int(hashlib.md5((last + str(self.variant.get("quant"))).encode()).hexdigest(), 16)
        answer = labels[h % len(labels)] if h % 17 else "nie wiem"
        time.sleep(self.delay)
        return Generation(answer.capitalize() + ".", prompt_tokens=len(last) // 4, completion_tokens=2)
