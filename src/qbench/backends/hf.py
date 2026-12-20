"""Hugging Face transformers backend with bitsandbytes quantization.

Supported ``quant`` values: fp16, bf16, fp32 (no quantization), int8 (LLM.int8()),
nf4 / fp4 (4-bit, optional double quantization).
"""

from __future__ import annotations

import copy
import gc

from qbench.backends.base import Backend, Generation, OutOfMemory, looks_like_oom
from qbench.prompts import merge_system


def _version_tuple(v: str) -> tuple[int, ...]:
    out = []
    for part in v.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits or 0))
    return tuple(out)


class HFBackend(Backend):
    def load(self) -> dict:
        import os

        # transformers>=5 downloads optimised "hub kernels" at load time by default. They need
        # Triton (unavailable on Windows) and make the computation path depend on remote code,
        # so they are disabled unless a variant explicitly sets hub_kernels: true.
        if not self.variant.get("hub_kernels", False):
            os.environ["USE_HUB_KERNELS"] = "NO"
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available - install a CUDA build of torch (see README)")
        v, s = self.variant, self.settings
        self.torch = torch
        quant = v.get("quant", "fp16")
        dtype_key = "dtype" if _version_tuple(transformers.__version__) >= (4, 56) else "torch_dtype"
        compute = getattr(torch, v.get("compute_dtype", "float16"))
        kwargs: dict = {}
        if quant in ("fp16", "bf16", "fp32"):
            kwargs[dtype_key] = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[quant]
        elif quant == "int8":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True, llm_int8_threshold=float(v.get("int8_threshold", 6.0)))
            kwargs[dtype_key] = compute
        elif quant in ("nf4", "fp4"):
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=quant,
                bnb_4bit_compute_dtype=compute,
                bnb_4bit_use_double_quant=bool(v.get("double_quant", True)),
            )
            kwargs[dtype_key] = compute
        else:
            raise ValueError(f"hf backend: unsupported quant '{quant}'")
        kwargs["device_map"] = "auto" if s.get("allow_cpu_offload") else {"": int(s.get("gpu_index", 0))}
        if v.get("attn_implementation"):
            kwargs["attn_implementation"] = v["attn_implementation"]

        model_id, rev = v["hf_id"], v.get("revision")
        torch.cuda.reset_peak_memory_stats()
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, **kwargs)
        except Exception as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError) or looks_like_oom(exc) \
                    or "dispatched on the cpu or the disk" in str(exc).lower():
                raise OutOfMemory(str(exc)[:500]) from exc
            raise
        self.model.eval()
        self.device = self.model.device

        gc_ = copy.deepcopy(self.model.generation_config)
        gc_.do_sample, gc_.temperature, gc_.top_p, gc_.top_k = False, None, None, None
        if gc_.pad_token_id is None:
            gc_.pad_token_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.gen_config = gc_
        self._system_ok = True

        device_map = getattr(self.model, "hf_device_map", None) or {}
        info = {
            "engine": "transformers",
            "hf_id": model_id,
            "revision": rev,
            "quant": quant,
            "footprint_mb": self.model.get_memory_footprint() / 2**20,
            "offloaded_to_cpu": any(str(d) in ("cpu", "disk") for d in device_map.values()),
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        try:
            import bitsandbytes
            info["bitsandbytes"] = bitsandbytes.__version__
        except ImportError:
            pass
        return info

    def _encode(self, messages: list[dict]):
        kw = dict(self.variant.get("chat_template_kwargs") or {})
        msgs = messages if self._system_ok else merge_system(messages)
        try:
            enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=True, **kw)
        except Exception:
            if not self._system_ok:
                raise
            self._system_ok = False  # template rejects the system role -> merge it into user turn
            enc = self.tok.apply_chat_template(merge_system(messages), add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True, **kw)
        return enc.to(self.device)

    def generate(self, messages: list[dict], max_new_tokens: int) -> Generation:
        torch = self.torch
        enc = self._encode(messages)
        n_in = enc["input_ids"].shape[1]
        try:
            with torch.inference_mode():
                out = self.model.generate(**enc, generation_config=self.gen_config, max_new_tokens=max_new_tokens)
        except torch.cuda.OutOfMemoryError as exc:
            raise OutOfMemory(str(exc)[:500]) from exc
        new = out[0, n_in:]
        torch.cuda.synchronize()
        return Generation(self.tok.decode(new, skip_special_tokens=True), int(n_in), int(new.numel()))

    def framework_memory(self) -> dict:
        t = self.torch
        return {
            "torch_max_allocated_mb": t.cuda.max_memory_allocated() / 2**20,
            "torch_max_reserved_mb": t.cuda.max_memory_reserved() / 2**20,
        }

    def close(self) -> None:
        for attr in ("model", "tok"):
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        if hasattr(self, "torch"):
            self.torch.cuda.empty_cache()
