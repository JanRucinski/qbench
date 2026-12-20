"""llama.cpp backends for GGUF models: model file resolution + in-process engine.

The default ``gguf`` backend is the llama-server engine (gguf_server.py); this module
also provides ``gguf-python`` (llama-cpp-python, in-process).

A variant locates its GGUF file in one of three ways:

* ``path``: a local .gguf file;
* ``repo`` + ``file``: download from the Hugging Face Hub (``file`` may be a glob such
  as ``"*Q4_K_M.gguf"``; split files ``-00001-of-0000N`` are downloaded together);
* ``quantize_from`` (``{repo, file}`` or ``{path}``) + ``quant``: download a high-precision
  GGUF (f16/bf16) and quantize it locally with ``llama-quantize`` to the requested type.
  Results are cached in ``settings.models_dir``. Optional ``imatrix`` enables
  importance-matrix quantization: a precomputed file, or ``{calibration: text file}`` to
  compute it with ``llama-imatrix`` (see :func:`build_imatrix`).
"""

from __future__ import annotations

import fnmatch
import hashlib
import gc
import os
import re
import shutil
import subprocess
from pathlib import Path

from qbench.backends.base import Backend, Generation, OutOfMemory, looks_like_oom
from qbench.prompts import merge_system

_METADATA_KEYS = ("general.name", "general.architecture", "general.file_type",
                  "general.size_label", "tokenizer.chat_template")


def _ensure_cuda_dlls() -> None:
    """Windows: prebuilt CUDA wheels of llama-cpp-python need cudart/cublas DLLs, which are
    absent without the CUDA Toolkit. Reuse the copies shipped with torch or nvidia-* pip
    packages. llama_cpp loads its DLLs through PATH, so os.add_dll_directory is not enough."""
    if os.name != "nt":
        return
    import importlib.util
    import site

    dirs = []
    spec = importlib.util.find_spec("torch")
    if spec and spec.origin:
        dirs.append(Path(spec.origin).parent / "lib")
    for sp in site.getsitepackages():
        dirs += sorted(Path(sp).glob("nvidia/*/bin"))
    if os.environ.get("CUDA_PATH"):
        dirs.append(Path(os.environ["CUDA_PATH"]) / "bin")
    found = [str(d) for d in dirs if d.is_dir() and any(d.glob("cudart64_*.dll"))
             or d.is_dir() and any(d.glob("cublas64_*.dll"))]
    if found:
        os.environ["PATH"] = os.pathsep.join(found + [os.environ.get("PATH", "")])


def _download(repo: str, pattern: str, revision: str | None) -> Path:
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(repo, revision=revision)
    matches = sorted(fnmatch.filter(files, pattern))
    if not matches:
        raise FileNotFoundError(f"no file matching '{pattern}' in {repo}. GGUF files: "
                                f"{[f for f in files if f.endswith('.gguf')]}")
    shards = [m for m in matches if "-of-" in m]
    if len(matches) > 1 and len(shards) != len(matches):
        raise ValueError(f"pattern '{pattern}' is ambiguous in {repo}: {matches}")
    paths = [Path(hf_hub_download(repo, f, revision=revision)) for f in matches]
    return paths[0]  # llama.cpp picks up the remaining shards from the same directory


def _tool_bin(tool: str, settings: dict, variant: dict) -> str:
    """Locate a llama.cpp tool (``llama-quantize``, ``llama-imatrix``): explicit setting
    ``<tool>_bin`` (variant or settings), env ``LLAMA_<TOOL>``, ``llama_cpp_dir``, PATH."""
    key = tool.replace("-", "_") + "_bin"
    env = tool.upper().replace("-", "_")
    in_dir = None
    if settings.get("llama_cpp_dir"):
        exe = Path(settings["llama_cpp_dir"]) / (f"{tool}.exe" if os.name == "nt" else tool)
        in_dir = str(exe.resolve()) if exe.exists() else None
    cand = variant.get(key) or settings.get(key) or os.environ.get(env) or in_dir or shutil.which(tool)
    if not cand or not Path(cand).exists() and not shutil.which(cand):
        raise FileNotFoundError(
            f"{tool} not found. Download a llama.cpp release and set settings.llama_cpp_dir, "
            f"settings.{key} or the {env} environment variable.")
    return cand


def _quantize_bin(settings: dict, variant: dict) -> str:
    return _tool_bin("llama-quantize", settings, variant)


def _model_ref(spec, what: str) -> Path:
    if isinstance(spec, dict) and spec.get("path"):
        return Path(spec["path"])
    if isinstance(spec, dict) and spec.get("repo"):
        return _download(spec["repo"], spec["file"], spec.get("revision"))
    if isinstance(spec, str):
        return Path(spec)
    raise ValueError(f"{what}: expected a path or {{repo, file}} / {{path}}")


def build_imatrix(spec: dict, src: Path, settings: dict, variant: dict) -> Path:
    """Compute (once, cached in models_dir) an importance matrix with ``llama-imatrix``.

    ``spec``: ``calibration`` (text file, required), ``model`` (GGUF used for the forward
    passes; default = the quantization source, a Q8_0 is enough and fits VRAM where fp16
    does not), ``chunks`` (default 200), ``ctx`` (default 512), ``n_gpu_layers`` (default 999).
    """
    calib = Path(spec["calibration"])
    if not calib.exists():
        raise FileNotFoundError(f"imatrix calibration file not found: {calib} "
                                "(generate it with scripts/make_calibration.py)")
    model = _model_ref(spec["model"], "imatrix.model") if spec.get("model") else src
    out_dir = Path(settings.get("models_dir", "models"))
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks, ctx = int(spec.get("chunks", 200)), int(spec.get("ctx", 512))
    out = out_dir / f"{model.stem}.{calib.stem}.c{chunks}x{ctx}.imatrix.gguf"
    if not out.exists():
        tmp = out.with_name(out.name + ".tmp.gguf")
        cmd = [_tool_bin("llama-imatrix", settings, variant), "-m", str(model), "-f", str(calib),
               "-o", str(tmp), "--chunks", str(chunks), "-c", str(ctx),
               "-ngl", str(spec.get("n_gpu_layers", 999)), "-fa", "off", "--no-ppl"]
        print(f"[gguf] imatrix: {' '.join(cmd)}", flush=True)
        _ensure_cuda_dlls()
        subprocess.run(cmd, check=True)
        tmp.replace(out)
    return out


def file_size(path: Path) -> int:
    """Size of a GGUF model, summing all shards of a split model."""
    if "-00001-of-" in path.name:
        return sum(p.stat().st_size for p in path.parent.glob(path.name.split("-00001-of-")[0] + "*"))
    return path.stat().st_size


class GGUFBase(Backend):
    """Locating / downloading / quantizing the GGUF file; shared by both llama.cpp engines."""

    def prepare(self) -> None:
        self._resolved = self.resolve_path()

    def resolve_path(self) -> Path:
        if getattr(self, "_resolved", None) is not None:
            return self._resolved
        v, s = self.variant, self.settings
        if v.get("path"):
            return Path(v["path"])
        if v.get("repo"):
            return _download(v["repo"], v["file"], v.get("revision"))
        src_spec = v.get("quantize_from")
        if not src_spec:
            raise ValueError("gguf variant needs 'path', 'repo'+'file' or 'quantize_from'")
        src = _model_ref(src_spec, "quantize_from")
        quant = v["quant"]
        imx = v.get("imatrix")
        imx_path = None
        if imx:
            # precomputed matrix ({path} / {repo, file} / str) or computed here from {calibration}
            imx_path = build_imatrix(imx, src, s, v) if isinstance(imx, dict) and imx.get("calibration") \
                else _model_ref(imx, "imatrix")
        # short tag of the matrix used, so different calibrations never share a cached file
        suffix = f".imx-{hashlib.sha1(imx_path.name.encode()).hexdigest()[:8]}" if imx_path else ""
        out_dir = Path(s.get("models_dir", "models"))
        out_dir.mkdir(parents=True, exist_ok=True)
        # a split source ("x-00001-of-00002") yields a single file: drop the shard suffix so the
        # output is not mistaken for a shard when its size is measured
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", src.stem)
        out = out_dir / f"{stem}.{quant}{suffix}.gguf"
        if not out.exists():
            cmd = [_quantize_bin(s, v)]
            if imx_path:
                cmd += ["--imatrix", str(imx_path)]
            tmp = out.with_suffix(".tmp")
            cmd += [str(src), str(tmp), quant]
            print(f"[gguf] quantizing: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)
            tmp.replace(out)
        return out


class GGUFPythonBackend(GGUFBase):
    """In-process llama.cpp via llama-cpp-python (backend name: gguf-python)."""

    def load(self) -> dict:
        _ensure_cuda_dlls()
        import llama_cpp
        from llama_cpp import Llama

        v, s = self.variant, self.settings
        path = self.resolve_path()
        self.path = path
        try:
            self.llm = Llama(
                model_path=str(path),
                n_gpu_layers=int(v.get("n_gpu_layers", s.get("n_gpu_layers", -1))),
                n_ctx=int(v.get("n_ctx", s.get("n_ctx", 4096))),
                n_batch=int(v.get("n_batch", 512)),
                flash_attn=bool(v.get("flash_attn", False)),
                seed=int(s.get("seed", 42)),
                verbose=bool(v.get("verbose", False)),
            )
        except Exception as exc:
            # llama.cpp reports allocation failures only as a generic load error;
            # classify as OOM when the error says so or the file clearly cannot fit.
            free = self.settings.get("_free_vram_bytes")
            too_big = free is not None and path.stat().st_size > free
            if looks_like_oom(exc) or too_big:
                raise OutOfMemory(f"{exc} (file {path.stat().st_size / 2**20:.0f} MB)") from exc
            raise
        self._system_ok = True
        size = sum(p.stat().st_size for p in path.parent.glob(path.name.split("-00001-of-")[0] + "*")) \
            if "-00001-of-" in path.name else path.stat().st_size
        meta = {k: self.llm.metadata.get(k) for k in _METADATA_KEYS if k != "tokenizer.chat_template"}
        meta["has_chat_template"] = "tokenizer.chat_template" in self.llm.metadata
        return {
            "engine": "llama.cpp",
            "llama_cpp_python": llama_cpp.__version__,
            "gguf_path": str(path),
            "file_size_mb": size / 2**20,
            "quant": v.get("quant"),
            "gguf_metadata": meta,
        }

    def generate(self, messages: list[dict], max_new_tokens: int) -> Generation:
        if not self.settings.get("prefix_cache", False):
            self.llm.reset()  # no KV prefix reuse -> every request pays full prompt processing
        msgs = messages if self._system_ok else merge_system(messages)
        kw = dict(max_tokens=max_new_tokens, temperature=0.0, top_k=1, top_p=1.0, min_p=0.0,
                  repeat_penalty=1.0, seed=int(self.settings.get("seed", 42)))
        try:
            r = self.llm.create_chat_completion(messages=msgs, **kw)
        except Exception as exc:
            if looks_like_oom(exc):
                raise OutOfMemory(str(exc)) from exc
            if not self._system_ok or "system" not in str(exc).lower():
                raise
            self._system_ok = False
            r = self.llm.create_chat_completion(messages=merge_system(messages), **kw)
        usage = r.get("usage") or {}
        return Generation(r["choices"][0]["message"]["content"] or "",
                          int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))

    def close(self) -> None:
        if hasattr(self, "llm"):
            try:
                self.llm.close()
            except Exception:
                pass
            del self.llm
        gc.collect()
