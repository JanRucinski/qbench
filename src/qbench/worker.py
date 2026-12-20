"""Execution of a single job. Normally run in a fresh process (``python -m qbench.worker
job.json``) so every configuration starts with an empty GPU and the VRAM peak is not
polluted by the previous model."""

from __future__ import annotations

import json
import random
import sys
import time
import traceback
from pathlib import Path

from qbench.backends import OutOfMemory, get_backend
from qbench.data import label_names, load_split, sample_eval, select_shots, truncate
from qbench.metrics import compute_metrics, latency_stats
from qbench.monitor import GpuMonitor
from qbench.prompts import build_messages, parse_label

MB = 2**20


def _mb(x):
    return None if x is None else x / MB


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class Spilled(RuntimeError):
    """CUDA allocations exceeded VRAM and were moved to system RAM by the driver."""


def spill_reasons(monitor: GpuMonitor, backend, baseline_b, margin_mb: float) -> list[str]:
    """Windows drivers (>=536) may silently spill CUDA allocations into system RAM
    ("CUDA Sysmem Fallback Policy") instead of failing with OOM. Signals: device memory
    saturated, or the framework holds more memory than the GPU had free."""
    total = monitor.info.get("gpu_total_mb")
    if not monitor.available or not total:
        return []
    reasons = []
    peak_mb = (monitor.peak_bytes() or 0) / MB
    if peak_mb >= total - margin_mb:
        reasons.append(f"device memory saturated ({peak_mb:.0f}/{total:.0f} MB)")
    reserved = backend.framework_memory().get("torch_max_reserved_mb") if backend else None
    if reserved and reserved + (baseline_b or 0) / MB > total:
        reasons.append(f"torch reserved {reserved:.0f} MB > free VRAM")
    return reasons


def prepare_inputs(job: dict):
    ds, s = job["dataset"], job["settings"]
    seed = int(s["seed"])
    labels = label_names(ds)
    eval_set = sample_eval(load_split(ds, ds.get("split", "test")), ds.get("n_samples"), seed)
    shots = []
    if job["prompt_mode"] == "few_shot":
        shots_split = ds.get("shots_split", "train")
        pool = load_split(ds, shots_split)
        exclude = {e.uid for e in eval_set} if shots_split == ds.get("split", "test") else None
        shots = select_shots(pool, int(s["n_shots"]), len(labels), seed, exclude)
    instruction = ds.get("instruction", "Przypisz tekstowi jedną etykietę.")
    prompts = [build_messages(instruction, labels, truncate(e.text, ds.get("max_chars")), shots,
                              s.get("shot_max_chars")) for e in eval_set]
    return labels, eval_set, shots, prompts


def execute(job: dict, run_dir: Path) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    s, v, ds = job["settings"], job["variant"], job["dataset"]
    seed = int(s["seed"])
    random.seed(seed)
    summary: dict = {
        "job_id": job["job_id"], "fingerprint": job["fingerprint"], "experiment": job["experiment"],
        "model": job["model"], "family": job.get("family"), "params_b": job.get("params_b"),
        "variant": v["label"], "backend": v["backend"], "quant": v.get("quant"),
        "bits": v.get("bits"), "reference": bool(v.get("reference", False)),
        "dataset": ds["name"], "prompt_mode": job["prompt_mode"], "status": "running",
    }
    started = time.time()
    monitor = GpuMonitor(int(s.get("gpu_index", 0)), int(s.get("vram_poll_ms", 20))).start()
    summary["gpu"] = monitor.info
    backend = None
    try:
        labels, eval_set, shots, prompts = prepare_inputs(job)
        summary["shots"] = [e.uid for e in shots]
        s = {**s, "_run_dir": str(run_dir.resolve())}
        backend = get_backend(v["backend"])(v, s)
        backend.prepare()
        baseline = monitor.used_bytes()
        if baseline is not None:
            backend.settings["_free_vram_bytes"] = monitor.info["gpu_total_mb"] * MB - baseline
        monitor.reset_peak()
        t0, e0 = time.perf_counter(), monitor.energy_j()
        summary["model_info"] = backend.load()
        load_s = time.perf_counter() - t0
        after_load = monitor.used_bytes()
        load_peak = monitor.peak_bytes()

        max_new = int(s["max_new_tokens"])
        margin = float(s.get("saturation_margin_mb", 160))
        abort_on_spill = bool(s.get("abort_on_spill", True))
        for msgs in prompts[: int(s.get("warmup", 0))]:
            backend.generate(msgs, max_new)
        if abort_on_spill and (r := spill_reasons(monitor, backend, baseline, margin)):
            raise Spilled("; ".join(r))

        monitor.reset_peak()
        e_inf0 = monitor.energy_j()
        golds, preds, lat, ptoks, ctoks = [], [], [], [], []
        t_inf = time.perf_counter()
        with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
            for i, (ex, msgs) in enumerate(zip(eval_set, prompts), 1):
                t = time.perf_counter()
                g = backend.generate(msgs, max_new)
                dt = time.perf_counter() - t
                pred = parse_label(g.text, labels)
                golds.append(ex.label)
                preds.append(pred)
                lat.append(dt)
                ptoks.append(g.prompt_tokens)
                ctoks.append(g.completion_tokens)
                fh.write(json.dumps({
                    "uid": ex.uid, "gold": ex.label, "pred": pred, "correct": pred == ex.label,
                    "latency_s": round(dt, 5), "prompt_tokens": g.prompt_tokens,
                    "completion_tokens": g.completion_tokens, "output": g.text[:200],
                }, ensure_ascii=False) + "\n")
                if abort_on_spill and i % 10 == 0 and (r := spill_reasons(monitor, backend, baseline, margin)):
                    raise Spilled(f"after {i} examples: " + "; ".join(r))
                if i % 50 == 0 or i == len(eval_set):
                    acc = sum(p == g_ for p, g_ in zip(preds, golds)) / len(golds)
                    print(f"  [{job['job_id']}] {i}/{len(eval_set)} acc={acc:.3f} "
                          f"lat={sum(lat) / len(lat):.3f}s", flush=True)
        inf_s = time.perf_counter() - t_inf
        e_inf = None if e_inf0 is None else monitor.energy_j() - e_inf0
        inf_peak = monitor.peak_bytes()

        summary["metrics"] = compute_metrics(golds, preds, labels, ds.get("primary_metric", "macro_f1"),
                                             int(s.get("bootstrap", 1000)), seed)
        n, sum_lat = len(eval_set), sum(lat)
        summary["performance"] = {
            **latency_stats(lat),
            "load_time_s": load_s,
            "inference_time_s": inf_s,
            "examples_per_s": n / inf_s,
            "prompt_tokens_mean": sum(ptoks) / n,
            "completion_tokens_mean": sum(ctoks) / n,
            "total_tokens_per_s": (sum(ptoks) + sum(ctoks)) / sum_lat,
            "output_tokens_per_s": sum(ctoks) / sum_lat,
            "energy_inference_j": e_inf,
            "energy_per_example_j": None if e_inf is None else e_inf / n,
            "mean_power_w": None if e_inf is None else e_inf / inf_s,
            "energy_load_and_warmup_j": None if e0 is None else e_inf0 - e0,
            "energy_source": monitor.energy_source if monitor.available else None,
        }
        summary["memory"] = {
            "baseline_used_mb": _mb(baseline),
            "after_load_delta_mb": _mb(None if after_load is None else after_load - baseline),
            "load_peak_delta_mb": _mb(None if load_peak is None else load_peak - baseline),
            "inference_peak_delta_mb": _mb(None if inf_peak is None else inf_peak - baseline),
            "peak_vram_delta_mb": _mb(None if baseline is None else max(load_peak, inf_peak) - baseline),
            "peak_vram_abs_mb": _mb(None if inf_peak is None else max(load_peak, inf_peak)),
            **backend.framework_memory(),
        }
        summary["status"] = "ok"
        reasons = spill_reasons(monitor, backend, baseline, margin)
        summary["memory"]["sysmem_fallback_suspected"] = bool(reasons)
        if reasons:
            summary["status"] = "spilled"
            summary["error"] = "does not fit in VRAM; driver spilled to system RAM: " + "; ".join(reasons)
    except Spilled as exc:
        summary["status"] = "spilled"
        summary["error"] = f"does not fit in VRAM; driver spilled to system RAM ({exc})"
        summary["memory"] = {"peak_vram_abs_mb": _mb(monitor.peak_bytes()), "sysmem_fallback_suspected": True,
                             **(backend.framework_memory() if backend else {})}
        print(f"  [{job['job_id']}] SPILLED TO SYSTEM RAM, aborted: {exc}", flush=True)
    except OutOfMemory as exc:
        summary["status"] = "oom"
        summary["error"] = str(exc)[:1000]
        summary["memory"] = {"peak_vram_abs_mb": _mb(monitor.peak_bytes())}
        print(f"  [{job['job_id']}] OUT OF MEMORY: {str(exc)[:200]}", flush=True)
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        summary["traceback"] = traceback.format_exc()
        print(summary["traceback"], file=sys.stderr, flush=True)
    finally:
        if backend is not None:
            backend.close()
        monitor.stop()
        summary["wall_time_s"] = time.time() - started
        _write_json(run_dir / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    job_file = Path(argv[0])
    job = json.loads(job_file.read_text(encoding="utf-8"))
    summary = execute(job, job_file.parent)
    return 0 if summary["status"] in ("ok", "oom", "spilled") else 1


if __name__ == "__main__":
    raise SystemExit(main())
