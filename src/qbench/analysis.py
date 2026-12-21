"""Aggregation and analysis of an experiment directory.

Produces in ``<results>/<experiment>/analysis``:
  results.csv          one row per job (all statuses), flat metrics
  significance.csv     paired McNemar test of every variant vs its model's reference
  pareto_*.csv         Pareto-optimal configurations (quality vs cost)
  fig_*.png / .pdf     trade-off plots
  report.md            human-readable summary
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from qbench.metrics import mcnemar_exact

MB = 2**20
COSTS = {
    "peak_vram_mb": "Szczytowe użycie VRAM [MB]",
    "latency_mean_s": "Średni czas odpowiedzi [s]",
    "energy_per_example_j": "Energia na przykład [J]",
}


# --- collection -----------------------------------------------------------------

# Exact parameter counts (safetensors metadata of the original checkpoints on Hugging Face).
# ``params_b`` in the configuration is a rounded label; effective bits per weight use these
# counts when available, so that a format never appears to use fewer bits than it stores.
PARAMS_EXACT = {
    "bielik-1.5b-v3": 1_596_507_648, "bielik-4.5b-v3": 4_757_260_288, "bielik-11b-v2.3": 11_168_796_672,
    "pllum-8b": 8_030_277_632, "qwen2.5-7b": 7_615_616_512,
    "qwen2.5-1.5b": 1_543_714_304, "qwen2.5-3b": 3_085_938_688,
}


def _flatten(s: dict) -> dict:
    m, p, mem, info = s.get("metrics", {}), s.get("performance", {}), s.get("memory", {}), s.get("model_info", {})
    size_mb = info.get("file_size_mb") or info.get("footprint_mb")
    params_b = s.get("params_b")
    n_params = PARAMS_EXACT.get(s["model"]) or (params_b * 1e9 if params_b else None)
    row = {
        "job_id": s["job_id"], "model": s["model"], "family": s.get("family"), "params_b": params_b,
        "variant": s["variant"], "backend": s["backend"], "quant": s.get("quant"),
        "dataset": s["dataset"], "prompt_mode": s["prompt_mode"], "status": s["status"],
        "reference": s.get("reference", False),
        "n": m.get("n"), "primary_metric": m.get("primary_metric"), "primary": m.get("primary"),
        "primary_ci_low": (m.get("ci95") or {}).get("primary", [None, None])[0],
        "primary_ci_high": (m.get("ci95") or {}).get("primary", [None, None])[1],
        "accuracy": m.get("accuracy"), "macro_f1": m.get("macro_f1"), "weighted_f1": m.get("weighted_f1"),
        "invalid_rate": m.get("invalid_rate"),
        "model_size_mb": size_mb,
        "bits_effective": s.get("bits") or (size_mb * MB * 8 / n_params if size_mb and n_params else None),
        "baseline_vram_mb": mem.get("baseline_used_mb"),
        "peak_vram_mb": mem.get("peak_vram_delta_mb"),
        "peak_vram_abs_mb": mem.get("peak_vram_abs_mb"),
        "after_load_vram_mb": mem.get("after_load_delta_mb"),
        "torch_max_allocated_mb": mem.get("torch_max_allocated_mb"),
        "sysmem_fallback_suspected": mem.get("sysmem_fallback_suspected"),
        "offloaded_to_cpu": info.get("offloaded_to_cpu"),
        "load_time_s": p.get("load_time_s"),
        "latency_mean_s": p.get("latency_mean_s"), "latency_median_s": p.get("latency_median_s"),
        "latency_p95_s": p.get("latency_p95_s"), "examples_per_s": p.get("examples_per_s"),
        "total_tokens_per_s": p.get("total_tokens_per_s"), "output_tokens_per_s": p.get("output_tokens_per_s"),
        "prompt_tokens_mean": p.get("prompt_tokens_mean"), "completion_tokens_mean": p.get("completion_tokens_mean"),
        "energy_per_example_j": p.get("energy_per_example_j"), "mean_power_w": p.get("mean_power_w"),
        "error": (s.get("error") or "")[:200],
    }
    return row


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((root / "runs").glob("*/summary.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        if "variant" in s and "dataset" in s:
            rows.append(_flatten(s))
    return pd.DataFrame(rows)


# --- Pareto front ---------------------------------------------------------------

def pareto_front(df: pd.DataFrame, quality: str, cost: str, eps: float = 0.0) -> pd.DataFrame:
    """Configurations not dominated by any other (higher-or-equal quality at lower-or-equal cost).

    With ``eps`` > 0, costs that differ by less than this relative tolerance count as equal
    (epsilon-dominance): a configuration is then dominated by another one of higher quality whose
    cost is at most (1 + eps) times its own, so that measurement noise in the cost (e.g. identical
    file sizes, latency steps of a millisecond) does not put near-duplicates on the front."""
    d = df.dropna(subset=[quality, cost])
    if eps <= 0:
        d = d.sort_values([cost, quality], ascending=[True, False])
        keep, best = [], -np.inf
        for idx, row in d.iterrows():
            if row[quality] > best:
                keep.append(idx)
                best = row[quality]
        return d.loc[keep]
    q, c = d[quality].to_numpy(), d[cost].to_numpy()
    keep = [i for i in range(len(d))
            if not any(j != i and q[j] >= q[i] and c[j] <= c[i] * (1 + eps) and (q[j] > q[i] or c[j] < c[i])
                       for j in range(len(d)))]
    return d.iloc[keep].sort_values(cost)


# --- trivial baseline ----------------------------------------------------------------

def trivial_baseline(root: Path, job_id: str) -> tuple[float, str] | None:
    """Best score of a constant classifier (always the same label) under the primary metric,
    computed on the same evaluation sample. A configuration that does not beat it has not
    learned the task (e.g. collapsed quantization, or a model that always answers "tak");
    such configurations are excluded from Pareto fronts."""
    from qbench.data import label_names
    from qbench.metrics import compute_metrics

    run = root / "runs" / job_id
    try:
        job = json.loads((run / "job.json").read_text(encoding="utf-8"))
        golds = [json.loads(line)["gold"] for line in (run / "predictions.jsonl").open(encoding="utf-8")]
    except (OSError, ValueError):
        return None
    ds = job["dataset"]
    labels = label_names(ds)
    primary = ds.get("primary_metric", "macro_f1")
    best = max((compute_metrics(golds, [k] * len(golds), labels, primary, n_boot=0)["primary"], labels[k])
               for k in range(len(labels)))
    return best


# --- significance vs reference ------------------------------------------------------

def _correct_vector(root: Path, job_id: str) -> dict[str, bool]:
    out = {}
    with (root / "runs" / job_id / "predictions.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[r["uid"]] = bool(r["correct"])
    return out


def _gold_pred(root: Path, job_id: str) -> dict[str, tuple[int, int | None]]:
    out = {}
    with (root / "runs" / job_id / "predictions.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[r["uid"]] = (r["gold"], r["pred"])
    return out


def _f1_class(gold: np.ndarray, pred: np.ndarray, c: int) -> np.ndarray:
    """F1 of class ``c`` along the last axis (invalid predictions are encoded as -1)."""
    tp = ((pred == c) & (gold == c)).sum(-1)
    fp = ((pred == c) & (gold != c)).sum(-1)
    fn = ((pred != c) & (gold == c)).sum(-1)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def paired_bootstrap_f1(gold, pred_a, pred_b, c: int, n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired bootstrap of the difference F1_a - F1_b of class ``c``: the same resampled
    examples are scored for both variants. Two-sided p-value from the bootstrap distribution
    of the difference (percentile method)."""
    gold, a, b = (np.asarray(x) for x in (gold, pred_a, pred_b))
    idx = np.random.default_rng(seed).integers(0, len(gold), size=(n_boot, len(gold)))
    diff = _f1_class(gold[idx], a[idx], c) - _f1_class(gold[idx], b[idx], c)
    p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    return {"delta": float(_f1_class(gold, a, c) - _f1_class(gold, b, c)), "p_value": float(max(p, 1 / n_boot)),
            "ci_low": float(np.percentile(diff, 2.5)), "ci_high": float(np.percentile(diff, 97.5))}


def _holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m, adj, running = len(pvals), [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def significance(root: Path, ok: pd.DataFrame) -> pd.DataFrame:
    """Each variant vs the model's reference: the variant flagged ``reference: true`` if it
    ran successfully, otherwise the successful variant with the most effective bits."""
    rows = []
    for (model, ds, mode), g in ok.groupby(["model", "dataset", "prompt_mode"]):
        refs = g[g["reference"]]
        ref = refs.iloc[0] if len(refs) else g.sort_values("bits_effective", ascending=False, na_position="last").iloc[0]
        ref_vec = _correct_vector(root, ref["job_id"])
        for _, row in g.iterrows():
            if row["job_id"] == ref["job_id"]:
                continue
            vec = _correct_vector(root, row["job_id"])
            uids = sorted(set(vec) & set(ref_vec))
            t = mcnemar_exact([vec[u] for u in uids], [ref_vec[u] for u in uids])
            # the primary metric decides significance: McNemar for accuracy, a paired
            # bootstrap of the difference for the F1 of one class (McNemar tests accuracy only)
            metric = str(row.get("primary_metric") or "")
            boot = {}
            if metric.startswith("f1:"):
                job = json.loads((root / "runs" / row["job_id"] / "job.json").read_text(encoding="utf-8"))
                c = list(job["dataset"]["labels"].values()).index(metric[3:])
                gp, gr = _gold_pred(root, row["job_id"]), _gold_pred(root, ref["job_id"])
                enc = lambda x: -1 if x is None else x
                boot = paired_bootstrap_f1([gp[u][0] for u in uids], [enc(gp[u][1]) for u in uids],
                                           [enc(gr[u][1]) for u in uids], c)
            rows.append({
                "model": model, "dataset": ds, "prompt_mode": mode, "variant": row["variant"],
                "reference": ref["variant"], "primary": row["primary"], "primary_ref": ref["primary"],
                "delta_primary": row["primary"] - ref["primary"],
                "delta_accuracy": row["accuracy"] - ref["accuracy"],
                "only_variant_correct": t["only_a"], "only_ref_correct": t["only_b"],
                "p_mcnemar": t["p_value"], "p_bootstrap_f1": boot.get("p_value"),
                "delta_f1_ci_low": boot.get("ci_low"), "delta_f1_ci_high": boot.get("ci_high"),
                "test": "paired bootstrap (F1)" if boot else "McNemar (accuracy)",
                "p_value": boot["p_value"] if boot else t["p_value"],
            })
    sig = pd.DataFrame(rows)
    if len(sig):
        sig["p_holm"] = np.nan
        for _, idx in sig.groupby(["dataset", "prompt_mode"]).groups.items():
            sig.loc[idx, "p_holm"] = _holm(sig.loc[idx, "p_value"].tolist())
        sig["significant_0.05"] = sig["p_holm"] < 0.05
    return sig


# --- plots ----------------------------------------------------------------------

def _plot_tradeoff(df: pd.DataFrame, cost: str, quality_label: str, title: str, out: Path,
                   vram_limit_mb: float | None = None, floor: float | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df.dropna(subset=["primary", cost])
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5.5))
    models = sorted(d["model"].unique())
    cmap = plt.get_cmap("tab10")
    markers = {"hf": "s", "gguf": "o", "dummy": "^"}
    for i, model in enumerate(models):
        for backend, g in d[d["model"] == model].groupby("backend"):
            ax.scatter(g[cost], g["primary"], color=cmap(i % 10), marker=markers.get(backend, "D"),
                       s=55, edgecolor="black", linewidth=0.5, label=f"{model} ({backend})", zorder=3)
            for _, r in g.iterrows():
                ax.annotate(str(r["quant"]), (r[cost], r["primary"]), fontsize=7,
                            xytext=(4, 3), textcoords="offset points")
    front = pareto_front(d[d["above_trivial"]] if "above_trivial" in d else d, "primary", cost)
    if floor is not None:
        ax.axhline(floor, color="gray", linestyle=":", linewidth=1, label="klasyfikator trywialny")
    ax.step(front[cost], front["primary"], where="post", color="gray", linestyle="--", linewidth=1,
            label="front Pareto", zorder=2)
    if vram_limit_mb and cost == "peak_vram_mb":
        ax.axvline(vram_limit_mb, color="red", linestyle=":", linewidth=1, label="pojemność GPU")
    ax.set_xlabel(COSTS[cost])
    ax.set_ylabel(quality_label)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def _plot_bits(df: pd.DataFrame, quality_label: str, title: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df.dropna(subset=["primary", "bits_effective"])
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for (model, backend), g in d.groupby(["model", "backend"]):
        g = g.sort_values("bits_effective")
        ax.errorbar(g["bits_effective"], g["primary"],
                    yerr=[g["primary"] - g["primary_ci_low"], g["primary_ci_high"] - g["primary"]],
                    marker="o" if backend == "gguf" else "s", capsize=3, label=f"{model} ({backend})")
    ax.set_xlabel("Efektywna liczba bitów na parametr")
    ax.set_ylabel(quality_label)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


# --- report ---------------------------------------------------------------------

def _md_table(df: pd.DataFrame, cols: list[str], floatfmt: str = "{:.3f}") -> str:
    cols = [c for c in cols if c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def analyze(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df = collect(root)
    if df.empty:
        print("No results to analyze.")
        return df
    df.to_csv(out / "results.csv", index=False)
    ok = df[df["status"] == "ok"].copy()

    vram_limit = None
    env_file = root / "meta" / "env.json"
    if env_file.exists():
        vram_limit = json.loads(env_file.read_text()).get("gpu", {}).get("memory_total_mb")

    sig = significance(root, ok) if len(ok) else pd.DataFrame()
    if len(sig):
        sig.to_csv(out / "significance.csv", index=False)

    report = [f"# Raport: {root.name}", "",
              f"Zadania: {len(df)} (ok: {len(ok)}, oom: {int((df['status'] == 'oom').sum())}, "
              f"spilled (przelanie do RAM): {int((df['status'] == 'spilled').sum())}, "
              f"inne: {int((~df['status'].isin(['ok', 'oom', 'spilled'])).sum())})", ""]
    floors = {}
    for (ds, mode), g in ok.groupby(["dataset", "prompt_mode"]):
        floors[(ds, mode)] = trivial_baseline(root, g["job_id"].iloc[0])
    if len(ok):
        ok["trivial_baseline"] = [(floors.get((r.dataset, r.prompt_mode)) or (np.nan,))[0] for r in ok.itertuples()]
        # significantly better than the constant predictor: the bootstrap 95% CI lies above it
        ok["above_trivial"] = ok["primary_ci_low"] > ok["trivial_baseline"]
        df = df.merge(ok[["job_id", "trivial_baseline", "above_trivial"]], on="job_id", how="left")
        df.to_csv(out / "results.csv", index=False)

    for (ds, mode), g in ok.groupby(["dataset", "prompt_mode"]):
        metric = g["primary_metric"].iloc[0]
        tag = f"{ds}_{mode}"
        qlabel = f"Jakość ({metric})"
        floor = floors.get((ds, mode))
        useful = g[g["above_trivial"]]
        for cost in COSTS:
            front = pareto_front(useful, "primary", cost)
            front.to_csv(out / f"pareto_{tag}_{cost}.csv", index=False)
            _plot_tradeoff(g, cost, qlabel, f"{ds} / {mode}", out / f"fig_{tag}_{cost}", vram_limit,
                           floor[0] if floor else None)
        _plot_bits(g, qlabel, f"{ds} / {mode}: jakość a precyzja wag", out / f"fig_{tag}_bits")
        report += [f"## {ds} — {mode} (metryka główna: {metric})", "",
                   _md_table(g.sort_values("primary", ascending=False),
                             ["model", "variant", "primary", "primary_ci_low", "primary_ci_high", "accuracy",
                              "macro_f1", "invalid_rate", "peak_vram_mb", "latency_mean_s",
                              "examples_per_s", "energy_per_example_j", "bits_effective"]), "",
                   (f"Klasyfikator trywialny (zawsze „{floor[1]}”): {metric} = {floor[0]:.3f}. "
                    f"Nie przewyższa go istotnie (dolna granica 95% CI ≤ trywialny): {', '.join(f'{r.model}/{r.variant}' for r in g[~g['above_trivial']].itertuples()) or 'brak'}."
                    if floor else ""), "",
                   "**Front Pareto (jakość vs VRAM, tylko konfiguracje powyżej klasyfikatora trywialnego):** " +
                   ", ".join(f"{r.model}/{r.variant}" for r in pareto_front(useful, "primary", "peak_vram_mb").itertuples()),
                   ""]
    failed = df[df["status"] != "ok"]
    if len(failed):
        report += ["## Konfiguracje nieudane (np. brak pamięci)", "",
                   _md_table(failed, ["model", "variant", "dataset", "prompt_mode", "status", "error"]), ""]
    if len(sig):
        report += ["## Istotność różnic względem wariantu referencyjnego (McNemar, korekta Holma)", "",
                   "Test McNemara porównuje poprawność pojedynczych odpowiedzi, czyli dotyczy **accuracy**, "
                   "nie metryki głównej. Przy niezbalansowanym zbiorze (CBD) wariant, który zawsze odpowiada "
                   "klasą większościową, może mieć duży spadek F1 i nieistotny wynik testu. Dlatego tabela "
                   "pokazuje obie różnice, a o F1 rozstrzygają przedziały bootstrap.", "",
                   _md_table(sig, ["model", "dataset", "prompt_mode", "variant", "reference", "delta_primary",
                                   "delta_accuracy", "p_value", "p_holm", "significant_0.05"], "{:.4f}"), ""]
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Analysis written to {out}")
    return df
