"""Default GGUF backend: official llama.cpp ``llama-server`` binary driven over HTTP.

Why a separate process instead of llama-cpp-python: official llama.cpp release builds
select CPU kernels at runtime (prebuilt Python wheels may require AVX-512 and crash on
consumer CPUs), they track upstream llama.cpp closely, and the same release ships
``llama-quantize`` used for local quantization.

Measurement-relevant server flags:
  --fit off            never silently move layers to CPU when VRAM is short -> real OOM
  -ngl 999             all layers on the GPU (overridable per variant: n_gpu_layers)
  -np 1                single slot = batch size 1 (interactive scenario)
  --no-cache-prompt    plus cache_prompt=false per request: no KV prefix reuse
  -cram 0              no host-RAM prompt cache
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from qbench.backends.base import Generation, OutOfMemory, looks_like_oom
from qbench.backends.gguf import GGUFBase, file_size
from qbench.prompts import merge_system

_EXE = "llama-server.exe" if os.name == "nt" else "llama-server"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_binary(settings: dict, variant: dict) -> Path:
    cand = variant.get("llama_server_bin") or settings.get("llama_server_bin") or os.environ.get("LLAMA_SERVER")
    if not cand and settings.get("llama_cpp_dir"):
        cand = Path(settings["llama_cpp_dir"]) / _EXE
    if not cand or not Path(cand).exists():
        raise FileNotFoundError(f"llama-server not found ({cand}); set settings.llama_cpp_dir "
                                "to an extracted llama.cpp release or LLAMA_SERVER")
    return Path(cand).resolve()


class LlamaServerBackend(GGUFBase):
    proc: subprocess.Popen | None = None

    def _post(self, path: str, body: dict, timeout: float = 600) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _log_tail(self, n: int = 4000) -> str:
        try:
            self._log.flush()
            return self.log_path.read_text(encoding="utf-8", errors="replace")[-n:]
        except OSError:
            return ""

    def load(self) -> dict:
        v, s = self.variant, self.settings
        path = self.resolve_path()
        exe = server_binary(s, v)
        port = _free_port()
        self.url = f"http://127.0.0.1:{port}"
        run_dir = Path(s.get("_run_dir") or ".")
        self.log_path = run_dir / "llama-server.log"
        cmd = [
            str(exe), "-m", str(path), "--host", "127.0.0.1", "--port", str(port),
            "-ngl", str(v.get("n_gpu_layers", 999 if int(s.get("n_gpu_layers", -1)) < 0 else s["n_gpu_layers"])),
            "-c", str(v.get("n_ctx", s.get("n_ctx", 4096))),
            "-b", str(v.get("n_batch", 2048)),
            "-fa", str(v.get("flash_attn", s.get("flash_attn", "off"))),
            "--fit", "off", "-np", "1", "-s", str(s.get("seed", 42)),
            "--no-webui", "--jinja",
        ]
        if not s.get("prefix_cache", False):
            cmd += ["--no-cache-prompt", "-cram", "0"]
        cmd += [str(x) for x in v.get("server_args", [])]
        self._log = self.log_path.open("w", encoding="utf-8")
        self._log.write(" ".join(cmd) + "\n\n")
        self._log.flush()
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, cwd=str(exe.parent),
                                     creationflags=flags)

        deadline = time.time() + float(v.get("load_timeout_s", 900))
        while True:
            if self.proc.poll() is not None:
                tail = self._log_tail()
                free = s.get("_free_vram_bytes")
                if looks_like_oom(Exception(tail)) or (free is not None and file_size(path) > free):
                    raise OutOfMemory(f"llama-server failed to load (file {file_size(path) / 2**20:.0f} MB): "
                                      + tail[-600:])
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}:\n{tail[-1500:]}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            if time.time() > deadline:
                raise TimeoutError("llama-server did not become ready")
            time.sleep(0.2)

        self._system_ok = True
        props = {}
        try:
            with urllib.request.urlopen(self.url + "/props", timeout=5) as r:
                props = json.loads(r.read().decode("utf-8"))
        except Exception:
            pass
        version = subprocess.run([str(exe), "--version"], capture_output=True, text=True,
                                 cwd=str(exe.parent), creationflags=flags)
        return {
            "engine": "llama.cpp/llama-server",
            "llama_cpp_build": " ".join((version.stdout + version.stderr).split())[:120],
            "gguf_path": str(path),
            "file_size_mb": file_size(path) / 2**20,
            "quant": v.get("quant"),
            "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"),
            "server_cmd": cmd,
        }

    def generate(self, messages: list[dict], max_new_tokens: int) -> Generation:
        s = self.settings
        body = {
            "messages": messages if self._system_ok else merge_system(messages),
            "max_tokens": max_new_tokens, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0,
            "repeat_penalty": 1.0, "seed": int(s.get("seed", 42)),
            "cache_prompt": bool(s.get("prefix_cache", False)),
        }
        if self.variant.get("chat_template_kwargs"):
            body["chat_template_kwargs"] = self.variant["chat_template_kwargs"]
        try:
            r = self._post("/v1/chat/completions", body)
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode("utf-8", errors="replace")
            if looks_like_oom(Exception(msg)):
                raise OutOfMemory(msg[:500]) from exc
            if self._system_ok and "system" in msg.lower():
                self._system_ok = False
                return self.generate(messages, max_new_tokens)
            raise RuntimeError(f"llama-server HTTP {exc.code}: {msg[:500]}") from exc
        except (urllib.error.URLError, ConnectionError) as exc:
            tail = self._log_tail()
            if looks_like_oom(Exception(tail)):
                raise OutOfMemory(tail[-500:]) from exc
            raise RuntimeError(f"llama-server connection failed: {exc}\n{tail[-1000:]}") from exc
        usage = r.get("usage") or {}
        msg = r["choices"][0]["message"]
        return Generation(msg.get("content") or "", int(usage.get("prompt_tokens", 0)),
                          int(usage.get("completion_tokens", 0)))

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if hasattr(self, "_log"):
            self._log.close()
