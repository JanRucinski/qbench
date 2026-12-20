"""Orchestration of a full experiment: expand the grid, run every job in an isolated
process, resume from previous results, then aggregate."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from qbench.config import expand_jobs, output_root
from qbench.env import snapshot


def _read_summary(run_dir: Path) -> dict | None:
    p = run_dir / "summary.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _should_skip(prev: dict | None, job: dict, force: bool, retry_failed: bool) -> bool:
    if force or prev is None or prev.get("fingerprint") != job["fingerprint"]:
        return False
    if prev.get("status") == "ok":
        return True
    # oom is a valid result ("does not fit"); errors/crashes are kept for inspection.
    # Both are re-run only with --retry-failed.
    return not retry_failed


def _run_isolated(job: dict, run_dir: Path, timeout_s: float) -> None:
    job_file = run_dir / "job.json"
    job_file.write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")
    log = (run_dir / "worker.log").open("w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-u", "-m", "qbench.worker", str(job_file)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    deadline = time.time() + timeout_s
    tail: list[str] = []
    try:
        for line in proc.stdout:
            log.write(line)
            tail = (tail + [line])[-40:]
            if line.startswith("  [") or "OUT OF MEMORY" in line or "SPILLED" in line or "[gguf]" in line or "[data]" in line:
                print(line, end="", flush=True)
            if time.time() > deadline:
                proc.kill()
                break
        rc = proc.wait()
    finally:
        log.close()
    if _read_summary(run_dir) is None or _read_summary(run_dir).get("status") == "running":
        # the worker died without writing a result (native crash, timeout, killed by OS)
        status = "timeout" if time.time() > deadline else "crashed"
        crashed = {k: job[k] for k in ("job_id", "fingerprint", "experiment", "model", "prompt_mode")}
        crashed.update({"variant": job["variant"]["label"], "backend": job["variant"]["backend"],
                        "quant": job["variant"].get("quant"), "dataset": job["dataset"]["name"],
                        "status": status, "returncode": rc, "error": "".join(tail)[-2000:]})
        (run_dir / "summary.json").write_text(json.dumps(crashed, indent=2, ensure_ascii=False), encoding="utf-8")


def run_experiment(cfg: dict, only: str | None = None, force: bool = False, retry_failed: bool = False,
                   dry_run: bool = False, isolate: bool = True, analyze: bool = True) -> Path:
    jobs = expand_jobs(cfg)
    if only:
        rx = re.compile(only)
        jobs = [j for j in jobs if rx.search(j["job_id"])]
    root = output_root(cfg)
    print(f"Experiment '{cfg['experiment']['name']}': {len(jobs)} jobs -> {root}")
    if dry_run:
        for j in jobs:
            prev = _read_summary(root / "runs" / j["job_id"])
            state = "skip" if _should_skip(prev, j, force, retry_failed) else "run"
            print(f"  [{state}] {j['job_id']}")
        return root

    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    if cfg.get("_path"):
        shutil.copy(cfg["_path"], meta / "config.yaml")
    (meta / "env.json").write_text(json.dumps(snapshot(), indent=2), encoding="utf-8")
    (meta / "jobs.yaml").write_text(yaml.safe_dump([j["job_id"] for j in jobs]), encoding="utf-8")

    counts: dict[str, int] = {}
    t_start = time.time()
    for i, job in enumerate(jobs, 1):
        run_dir = root / "runs" / job["job_id"]
        prev = _read_summary(run_dir)
        if _should_skip(prev, job, force, retry_failed):
            counts["skipped"] = counts.get("skipped", 0) + 1
            continue
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        print(f"[{i}/{len(jobs)}] {job['job_id']}", flush=True)
        if isolate:
            _run_isolated(job, run_dir, float(job["settings"].get("timeout_s", 10800)))
        else:
            from qbench.worker import execute

            execute(job, run_dir)
        status = (_read_summary(run_dir) or {}).get("status", "crashed")
        counts[status] = counts.get(status, 0) + 1
        print(f"    -> {status}", flush=True)
    print(f"Done in {(time.time() - t_start) / 60:.1f} min: {counts}")

    if analyze:
        from qbench.analysis import analyze as run_analysis

        run_analysis(root)
    return root
