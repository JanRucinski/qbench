"""Command-line interface.

  qbench run CONFIG [--only REGEX] [--dry-run] [--force] [--retry-failed] [--no-isolate] [--no-analyze]
  qbench analyze RESULTS_DIR
  qbench inspect CONFIG [--dataset NAME]      dataset statistics + an example prompt
  qbench env                                  environment snapshot
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="qbench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run all (or selected) jobs of an experiment, then analyze")
    r.add_argument("config")
    r.add_argument("--only", help="regex on job_id, e.g. 'bielik-4.5b.*polemo'")
    r.add_argument("--dry-run", action="store_true", help="list jobs and whether they would run")
    r.add_argument("--force", action="store_true", help="re-run jobs even if results exist")
    r.add_argument("--retry-failed", action="store_true", help="re-run jobs that ended in oom/error/crash")
    r.add_argument("--no-isolate", action="store_true", help="run jobs in this process (debugging)")
    r.add_argument("--no-analyze", action="store_true")

    a = sub.add_parser("analyze", help="aggregate results directory into tables, plots and report")
    a.add_argument("results_dir")

    i = sub.add_parser("inspect", help="show dataset statistics and an example prompt")
    i.add_argument("config")
    i.add_argument("--dataset")

    sub.add_parser("env", help="print environment snapshot")

    args = ap.parse_args(argv)
    if getattr(args, "config", None):
        from qbench.config import apply_environment, load_config as _load

        apply_environment(_load(args.config))

    if args.cmd == "run":
        from qbench.config import load_config
        from qbench.runner import run_experiment

        run_experiment(load_config(args.config), only=args.only, force=args.force,
                       retry_failed=args.retry_failed, dry_run=args.dry_run,
                       isolate=not args.no_isolate, analyze=not args.no_analyze)
    elif args.cmd == "analyze":
        from qbench.analysis import analyze

        analyze(args.results_dir)
    elif args.cmd == "inspect":
        from qbench.config import load_config, settings_of
        from qbench.data import describe, label_names, load_split, select_shots
        from qbench.prompts import build_messages

        cfg = load_config(args.config)
        s = settings_of(cfg)
        for ds in cfg["datasets"]:
            if args.dataset and ds["name"] != args.dataset:
                continue
            print(f"=== {ds['name']}  labels: {label_names(ds)}")
            for split in dict.fromkeys([ds.get("split", "test"), ds.get("shots_split", "train")]):
                print(json.dumps(describe(ds, split), ensure_ascii=False, indent=2))
            labels = label_names(ds)
            pool = load_split(ds, ds.get("shots_split", "train"))
            shots = select_shots(pool, int(s["n_shots"]), len(labels), int(s["seed"]))
            ex = load_split(ds, ds.get("split", "test"))[0]
            print("--- example few-shot prompt ---")
            for m in build_messages(ds.get("instruction", ""), labels, ex.text, shots, s["shot_max_chars"]):
                print(f"<{m['role']}>\n{m['content']}\n")
    elif args.cmd == "env":
        from qbench.env import snapshot

        print(json.dumps(snapshot(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
