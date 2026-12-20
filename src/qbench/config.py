"""Experiment configuration: YAML file -> fully resolved list of jobs.

A *job* is one (model variant x dataset x prompt mode) combination. Every job is a
plain JSON-serialisable dict, so it can be handed to an isolated worker process and
stored next to its results. The job fingerprint is a hash of everything that can
influence the result; changing any parameter produces a new fingerprint, which makes
resuming safe.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

PROMPT_MODES = ("zero_shot", "few_shot")

DEFAULT_SETTINGS: dict[str, Any] = {
    "seed": 42,
    "warmup": 3,                # un-measured generations before timing starts
    "max_new_tokens": 10,       # labels are 1-3 tokens; small budget keeps timing comparable
    "n_shots": 4,
    "shot_max_chars": 600,      # truncation of few-shot demonstrations
    "n_ctx": 4096,              # llama.cpp context size
    "n_gpu_layers": -1,         # llama.cpp: -1 = offload all layers to GPU
    "allow_cpu_offload": False, # HF: forbid silent CPU offload -> OOM is reported as a result
    "prefix_cache": False,      # llama.cpp: disable KV prefix reuse for fair timing vs HF
    "gpu_index": 0,
    "vram_poll_ms": 20,
    "timeout_s": 3 * 3600,
    "bootstrap": 1000,
    "models_dir": "models",     # locally quantized GGUF files land here
    "hf_hub_cache": None,       # model download cache (HF_HUB_CACHE); env var takes precedence
    "llama_quantize_bin": None, # path to llama-quantize(.exe); env LLAMA_QUANTIZE also works
}

# Keys of a model entry that are inherited by every variant.
_MODEL_KEYS_INHERITED = ("hf_id", "revision", "family", "params_b", "chat_template_kwargs")


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-").lower()


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_path"] = str(path.resolve())
    _validate(cfg)
    return cfg


def _validate(cfg: dict) -> None:
    for key in ("experiment", "datasets", "models"):
        if key not in cfg:
            raise ValueError(f"config is missing top-level section '{key}'")
    names = [d["name"] for d in cfg["datasets"]]
    if len(names) != len(set(names)):
        raise ValueError("dataset names must be unique")
    for ds in cfg["datasets"]:
        if not ds.get("labels"):
            raise ValueError(f"dataset '{ds['name']}' has no 'labels' mapping")
    for mode in cfg["experiment"].get("prompt_modes", ["zero_shot"]):
        if mode not in PROMPT_MODES:
            raise ValueError(f"unknown prompt mode '{mode}', expected one of {PROMPT_MODES}")
    seen = set()
    for model in cfg["models"]:
        if "name" not in model or "variants" not in model:
            raise ValueError(f"model entry needs 'name' and 'variants': {model}")
        for v in _expand_variants(model):
            key = (model["name"], v["label"])
            if key in seen:
                raise ValueError(f"duplicate variant {key}; set an explicit 'label'")
            seen.add(key)


def apply_environment(cfg: dict) -> None:
    """Export settings that must be visible before HF libraries are imported (also in workers)."""
    import os

    cache = settings_of(cfg).get("hf_hub_cache")
    if cache and "HF_HUB_CACHE" not in os.environ:
        os.environ["HF_HUB_CACHE"] = str(Path(cache).resolve())


def settings_of(cfg: dict) -> dict:
    s = copy.deepcopy(DEFAULT_SETTINGS)
    s.update(cfg.get("settings") or {})
    return s


def _variant_label(v: dict) -> str:
    if v.get("label"):
        return str(v["label"])
    label = f"{v['backend']}-{v.get('quant', 'default')}"
    return label + "-imx" if v.get("imatrix") else label


def _expand_variants(model: dict) -> list[dict]:
    """Resolve inheritance and the ``quants: [...]`` shorthand of a model entry."""
    out = []
    inherited = {k: model[k] for k in _MODEL_KEYS_INHERITED if k in model}
    for raw in model["variants"]:
        if raw.get("enabled", True) is False:
            continue
        quants = raw.get("quants")
        items = [{**raw, "quant": q} for q in quants] if quants else [raw]
        for item in items:
            v = {**inherited, **{k: val for k, val in item.items() if k != "quants"}}
            if "backend" not in v:
                raise ValueError(f"variant without 'backend' in model '{model['name']}'")
            # file pattern may contain {quant} placeholder
            if isinstance(v.get("file"), str):
                v["file"] = v["file"].replace("{quant}", str(v.get("quant", "")))
            v["label"] = _variant_label(v)
            out.append(v)
    return out


def fingerprint(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def expand_jobs(cfg: dict) -> list[dict]:
    exp = cfg["experiment"]
    settings = settings_of(cfg)
    modes = exp.get("prompt_modes", ["zero_shot"])
    jobs = []
    for model in cfg["models"]:
        if model.get("enabled", True) is False:
            continue
        for variant in _expand_variants(model):
            for ds in cfg["datasets"]:
                if ds.get("enabled", True) is False:
                    continue
                for mode in modes:
                    job = {
                        "experiment": exp["name"],
                        "model": model["name"],
                        "family": model.get("family"),
                        "params_b": model.get("params_b"),
                        "variant": variant,
                        "dataset": ds,
                        "prompt_mode": mode,
                        "settings": settings,
                    }
                    job["fingerprint"] = fingerprint(job)
                    job["job_id"] = "__".join(
                        slug(x) for x in (model["name"], variant["label"], ds["name"], mode)
                    )
                    jobs.append(job)
    return jobs


def output_root(cfg: dict, base_dir: str | Path | None = None) -> Path:
    """results/<experiment name>, relative to the config file's project root."""
    exp = cfg["experiment"]
    out = Path(exp.get("output_dir", "results"))
    if not out.is_absolute():
        out = Path(base_dir) / out if base_dir else Path.cwd() / out
    return out / slug(exp["name"])
