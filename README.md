# qbench

**Accuracy–cost trade-offs of quantized open-weight LLMs for Polish text classification on consumer hardware.**

qbench is the experimental environment of the master's thesis *Accuracy–Cost Trade-off Analysis of
Quantized Open Weight Large Language Models for Polish-Language Text Classification on Consumer Hardware*
(Wrocław University of Science and Technology, 2026). It measures how the quantization of a language
model affects the quality of Polish text classification, and what that quality costs in GPU memory,
latency and energy on a single consumer GPU.

The whole study is reproduced with one command:

```powershell
qbench run configs/experiment.yaml
```

The command expands a grid of configurations (model × quantization variant × dataset × prompting mode),
runs every job in its own process, measures quality and resource usage, and finally produces tables,
Pareto fronts, significance tests and a report.

## What is measured

| | |
|---|---|
| **Models** | Bielik 1.5B, 4.5B (v3.0) and 11B (v2.3), PLLuM 8B, Qwen2.5 7B (all instruction-tuned) |
| **Formats** | GGUF k-quants and i-quants in llama.cpp (Q8_0 … IQ2_M, optionally with an importance matrix); bitsandbytes in transformers (fp16, int8, NF4, FP4) |
| **Tasks** | two tasks of the KLEJ benchmark: PolEmo2.0-IN (sentiment, 4 classes, accuracy) and CBD (cyberbullying, yes/no, F1 of the harmful class) |
| **Prompting** | zero-shot and few-shot (4 class-balanced demonstrations), greedy decoding |
| **Costs** | peak VRAM, mean / median / p95 latency, throughput, GPU energy per example |
| **Hardware** | NVIDIA RTX 3070 Ti (8 GB), Windows 11 |

## Experiments in this repository

| Configuration | Results | Jobs | Purpose |
|---|---|---|---|
| [configs/experiment.yaml](configs/experiment.yaml) | `results/main/` | 188 | main study: 5 models × GGUF and bitsandbytes variants × 2 datasets × 2 prompting modes |
| [configs/prompt_sensitivity.yaml](configs/prompt_sensitivity.yaml) | `results/prompt_sens/` | 32 | sensitivity to the wording of the instruction (two rewordings) |
| [configs/control_qwen.yaml](configs/control_qwen.yaml) | `results/control_qwen/` | 32 | control experiment: the Qwen2.5 1.5B and 3B base checkpoints from which the small Bielik models were derived |
| [configs/ctx2048_bielik11b.yaml](configs/ctx2048_bielik11b.yaml) | `results/ctx2048/` | 8 | Bielik 11B with a 2,048-token context instead of 4,096 |
| [configs/smoke.yaml](configs/smoke.yaml) | `results/smoke/` | a few | pipeline test without a GPU or network access (`dummy` backend) |

Every job ends with one of these statuses:

- `ok`: the job completed and all metrics are valid;
- `spilled`: the model did not fit into VRAM and the driver started to move memory into system RAM, so the job was stopped;
- `oom`: the engine reported that it ran out of memory;
- `error`: any other failure, e.g. a prompt longer than the context.

`spilled` and `oom` are results, not failures: they mean "does not fit on this GPU".

## Requirements

- Windows 10/11 with an NVIDIA GPU (Volta or newer for the energy counter) and a current driver;
- Python 3.12;
- about 200 GB of free disk space for the full study (downloaded and locally quantized models; configurable via `models_dir` and `hf_hub_cache`);
- a Hugging Face account that has accepted the terms of the gated models (the full-precision Bielik repositories and PLLuM).

The CUDA Toolkit is **not** needed: PyTorch and the llama.cpp release each bring their own CUDA runtime
(12.8 and 12.4), and any current driver supports both.

## Installation

The quickest way is [scripts/reproduce.ps1](scripts/reproduce.ps1), which installs everything,
downloads llama.cpp and runs the main experiment. To install manually:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate

# Core package and analysis (no GPU needed)
pip install -e ".[dev]"

# transformers + bitsandbytes engine: install the CUDA build of PyTorch first
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[hf]"

# GGUF engine and quantization tools: llama.cpp release b13171 (Windows, CUDA 12.4),
# unpacked into tools\llama.cpp (llama-server.exe, llama-quantize.exe, llama-imatrix.exe).
# reproduce.ps1 downloads it automatically.

# Gated models: accept the terms on the model pages, then log in
hf auth login
```

The `[hf]` extra installs transformers, accelerate and bitsandbytes. The optional `[gguf]` extra
installs llama-cpp-python for an in-process GGUF backend; the experiments use `llama-server` instead.

## Usage

```powershell
qbench run configs/smoke.yaml                            # pipeline test, a few seconds, no GPU
qbench inspect configs/experiment.yaml                   # dataset statistics and a prompt preview
qbench run configs/experiment.yaml --dry-run             # list of jobs to run or skip
qbench run configs/experiment.yaml                       # full experiment followed by the analysis
qbench run configs/experiment.yaml --only "bielik-4.5b.*cbd"   # a subset selected by a regex
qbench run configs/experiment.yaml --retry-failed        # rerun every job that did not end with status ok
qbench run configs/experiment.yaml --only=-imx --force   # remeasure selected jobs
qbench analyze results/main                              # analysis only
```

An interrupted experiment is resumed with the same command. Each job has a fingerprint (a hash of every
setting that can influence its result); jobs whose fingerprint has not changed are skipped, and changing
a parameter invalidates only the jobs it affects.

**Close the browser and other GPU applications before measuring.** VRAM is measured for the whole device,
and background applications reduce the memory available to the model.

## Architecture

```
configs/*.yaml ──► config.py    expand the grid into jobs, each with a fingerprint
                       │
                  runner.py     skip jobs that already have a result (resumption);
                       │        run every other job in a separate process (VRAM isolation)
                       ▼
                  worker.py     data → prompts → prepare and load model → warm-up → measured inference
            ┌──────────┼──────────────┬────────────────────┐
        data.py    prompts.py     backends/*           monitor.py
        KLEJ,      chat messages, hf (bitsandbytes),   NVML: VRAM sampling,
        sampling   answer parser  gguf_server (llama-server), energy counter
                                  dummy (tests)
                       ▼
        results/<experiment>/runs/<job>/summary.json + predictions.jsonl
                       ▼
                  analysis.py   results.csv, significance tests, Pareto fronts, figures, report.md
```

| Module | Responsibility |
|---|---|
| [config.py](src/qbench/config.py) | YAML → jobs; `quants: [...]` shorthand, inheritance of model fields, job fingerprints |
| [data.py](src/qbench/data.py) | loading from Hugging Face / JSONL / CSV, label mapping, deterministic sampling, class-balanced few-shot demonstrations, KLEJ detokenization |
| [prompts.py](src/qbench/prompts.py) | chat messages (one prompt for every engine), robust answer parser |
| [backends/hf.py](src/qbench/backends/hf.py) | transformers + bitsandbytes: `fp16`, `bf16`, `int8`, `nf4`, `fp4` |
| [backends/gguf.py](src/qbench/backends/gguf.py) | GGUF files: download from the Hub, split files, **local quantization** with `llama-quantize`, importance matrices with `llama-imatrix` |
| [backends/gguf_server.py](src/qbench/backends/gguf_server.py) | default GGUF engine: a `llama-server` process from the official llama.cpp release |
| [monitor.py](src/qbench/monitor.py) | VRAM sampling in a separate thread (NVML), GPU energy counter |
| [metrics.py](src/qbench/metrics.py) | accuracy, macro F1, per-class F1, confusion matrix, invalid-answer rate, bootstrap intervals, McNemar test |
| [analysis.py](src/qbench/analysis.py) | aggregation, constant-classifier baseline, significance against the reference variant, Pareto fronts, figures, report |
| [env.py](src/qbench/env.py) | environment snapshot: package versions, GPU, driver, CUDA, git commit |

### Design decisions

- **One process per job.** Every job starts in a fresh process, so the VRAM measurement contains nothing
  left over from the previous model, and a native crash of an engine does not stop the experiment.
- **llama-server instead of Python bindings.** The GGUF engine is the official llama.cpp server binary,
  driven over its local HTTP API. Prebuilt binaries avoid compiling llama.cpp on Windows, and the same
  release provides the quantization tools.
- **One prompt for both engines.** The prompt is built as chat messages, and each engine applies the
  model's own chat template, so differences between formats are not caused by different prompts.
- **Out of memory is a result.** On Windows the NVIDIA driver does not fail when VRAM runs out but
  silently moves memory into system RAM, which slows inference down by an order of magnitude. The worker
  detects this from the device-wide VRAM peak (both engines) and from the PyTorch allocator (transformers),
  stops the job and records it as `spilled`, instead of reporting a misleading latency.
- **Configuration only.** New models, datasets, quantization levels and follow-up experiments need only
  a YAML file; the four experiments above differ only in their configuration.

## Measurement methodology

- **Decoding**: greedy (temperature 0), at most 10 new tokens. The answer is mapped to a label by a parser
  that tolerates case, diacritics, punctuation and `<think>` blocks; an answer that cannot be mapped counts
  as an error and is reported separately (`invalid_rate`).
- **Batch size 1**, i.e. an interactive scenario on a personal computer, after `warmup` unmeasured requests.
  The KV prefix cache of llama.cpp is disabled (`prefix_cache: false`) for a fair comparison with transformers.
- **VRAM**: Windows (WDDM) does not report memory per process, so NVML samples the usage of the whole
  device every 20 ms. The usage before the model is loaded (the baseline) is subtracted, and the higher
  of the loading peak and the inference peak is reported (`peak_vram_mb`). For transformers the
  PyTorch allocator peaks are recorded as well.
- **Time**: latency of every request (mean, median, p95), throughput (examples/s, tokens/s), load time.
- **Energy**: the hardware energy counter of the GPU (NVML), per example. CPU energy is not measured.
- **Preparation is not measured**: downloading, quantization and importance matrices are done in
  `Backend.prepare()` before the baseline is taken.
- **Effective bits per weight**: model size in bytes × 8 / exact number of parameters. This puts GGUF
  and bitsandbytes formats on one axis.
- **Statistics**: 95% bootstrap confidence intervals. Each variant is compared with the reference variant
  of the same model: the exact McNemar test for accuracy (PolEmo2.0-IN) and a paired bootstrap of the F1
  difference (10,000 resamples) for the F1 of the harmful class (CBD). The Holm correction covers all
  models within one (dataset, prompting mode) pair.
- **Constant-classifier baseline**: for each (dataset, mode) pair the best score of a constant answer is
  computed. Only configurations whose lower 95% bound exceeds it (`above_trivial` in `results.csv`) are
  eligible for the Pareto fronts.
- **Pareto fronts** can be computed with a relative cost tolerance (`pareto_front(..., eps=0.03)`), so that
  configurations whose costs differ only by measurement noise are not both kept on a front.

## Extending

**A new quantization level**: add it to the `quants` list of a variant, e.g. `IQ3_M` or `Q4_0`. For a
variant with `quantize_from`, qbench creates the file locally with `llama-quantize`; for a variant that
downloads ready files (`repo` + `file: "*-{quant}.gguf"`), the level must exist in that repository.

**Importance-matrix quantization**: add an `imatrix` key to a variant with `quantize_from`. The matrix is
computed once with `llama-imatrix` and cached in `models_dir`; the variant label gets the suffix `-imx`.
Very low-bit i-quants (IQ1, IQ2) practically require it.

```yaml
      - backend: gguf
        quants: [Q4_K_M, Q3_K_M, Q2_K, IQ2_M]
        quantize_from: {repo: speakleash/Bielik-4.5B-v3.0-Instruct-GGUF, file: "*fp16.gguf"}
        imatrix:
          calibration: data/calibration_pl_wiki.txt   # created by scripts/make_calibration.py
          model: {repo: speakleash/Bielik-4.5B-v3.0-Instruct-GGUF, file: "*Q8_0.gguf"}  # must fit into VRAM
          chunks: 200
          ctx: 512
```

Instead of `calibration`, a ready matrix can be given (`imatrix: {path: ...}` or `{repo, file}`).

**A new model**:

```yaml
  - name: gemma-3-4b
    params_b: 4.3
    hf_id: google/gemma-3-4b-it
    variants:
      - {backend: hf, quants: [fp16, nf4]}
      - {backend: gguf, repo: bartowski/google_gemma-3-4b-it-GGUF, file: "*-{quant}.gguf", quants: [Q8_0, Q4_K_M]}
```

For exact effective bits, add the parameter count of the new model to `PARAMS_EXACT` in
[analysis.py](src/qbench/analysis.py); otherwise the rounded `params_b` is used.

**A new dataset**: add an entry to `datasets` with `path`, `text_field`, `label_field`, a `labels` map and an
`instruction`. Local files are supported with `source: jsonl|csv` and `{split}` in the path.

**A new inference engine**: add a class derived from `Backend` (`load`, `generate`) and register it in
[backends/\_\_init\_\_.py](src/qbench/backends/__init__.py).

## Results layout

```
results/<experiment>/
  meta/config.yaml, env.json, jobs.yaml      resolved configuration, environment, job list
  runs/<job_id>/
    job.json                                 the job definition
    summary.json                             status, metrics, costs, model information
    predictions.jsonl                        one line per example: answer, label, correctness, latency, tokens
    worker.log
  analysis/
    results.csv                              one row per job
    significance.csv                         comparisons with the reference variants
    pareto_*.csv, fig_*.png|pdf, report.md
```

## Author

Jan Ruciński, master's thesis at the Faculty of Information and Communication Technology,
Wrocław University of Science and Technology, 2026. The models and datasets are subject to their own
licenses and terms of use on Hugging Face.
