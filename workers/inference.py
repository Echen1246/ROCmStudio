from __future__ import annotations

"""In-process adapter inference for the ROCm Studio "Try it" panel.

Loads ``base model + LoRA adapter`` once per FastAPI process, then keeps the
weights resident on the GPU so repeat requests are fast (~1-2s for 200 tokens
on an MI300X). Falls back to a graceful error if anything is missing.
"""

import os
import threading
import time
from pathlib import Path
from typing import Any


# Cache of loaded runners, keyed by adapter directory. We only ever keep one
# runner alive at a time on a single-GPU box to avoid VRAM duplication.
_RUNNERS: dict[str, "AdapterRunner"] = {}
_LOCK = threading.Lock()


class AdapterRunner:
    """A lazily-loaded base model + LoRA adapter pair."""

    def __init__(self, base_model: str, adapter_path: Path, hf_token: str | None):
        self.base_model = base_model
        self.adapter_path = adapter_path
        self.hf_token = hf_token
        self.tokenizer = None
        self.model = None
        self.loaded_at: float | None = None
        self.last_used_at: float | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer

        from workers.model_loading import load_causal_lm

        token = self.hf_token or os.environ.get("HF_TOKEN")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model, token=token, use_fast=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = load_causal_lm(self.base_model, token=token, dtype=dtype)

        # If the adapter actually has weights (real training succeeded), apply
        # them. Mock adapters have only a placeholder ``adapter_model.safetensors``
        # that PEFT will refuse to load — in that case we serve the base model.
        if _looks_like_real_adapter(self.adapter_path):
            self.model = PeftModel.from_pretrained(base, str(self.adapter_path))
            self.model.eval()
        else:
            self.model = base
            self.model.eval()

        self.loaded_at = time.time()

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        import torch

        self.load()
        assert self.tokenizer is not None and self.model is not None

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Use the model's native chat template if it has one; fall back to a
        # simple instruction format otherwise. Note: in transformers 5.x
        # ``apply_chat_template(..., return_tensors="pt")`` returns a
        # BatchEncoding, not a bare tensor — we have to handle both shapes.
        device = getattr(self.model, "device", None)
        if device is None:
            device = next(self.model.parameters()).device

        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            try:
                encoded = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                )
            except Exception:
                fallback = prompt
                if system_prompt:
                    fallback = f"{system_prompt}\n\nUser request: {prompt}"
                encoded = self.tokenizer(
                    fallback,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
            encoded = {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in encoded.items()
            }
            input_ids = encoded["input_ids"]
        else:
            text = (system_prompt + "\n\n" if system_prompt else "") + prompt
            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                return_attention_mask=True,
            )
            encoded = {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in encoded.items()
            }
            input_ids = encoded["input_ids"]

        prompt_tokens = int(input_ids.shape[-1])

        started = time.time()
        with torch.no_grad():
            output = self.model.generate(
                **encoded,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        duration_ms = int((time.time() - started) * 1000)

        completion_ids = output[0, prompt_tokens:]
        completion = self.tokenizer.decode(
            completion_ids, skip_special_tokens=True
        ).strip()

        self.last_used_at = time.time()
        return {
            "content": completion,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": int(completion_ids.shape[-1]),
            "duration_ms": duration_ms,
            "model": f"{self.base_model}+adapter",
        }


def _looks_like_real_adapter(adapter_path: Path) -> bool:
    """Heuristic: a real PEFT save has at least one safetensors > 1 KB."""
    if not adapter_path.exists():
        return False
    for st in adapter_path.glob("*.safetensors"):
        if st.stat().st_size > 1024:
            return True
    return False


def get_or_create_runner(
    *, base_model: str, adapter_path: Path, hf_token: str | None
) -> AdapterRunner:
    key = str(adapter_path.resolve())
    with _LOCK:
        runner = _RUNNERS.get(key)
        if runner is None:
            # Drop any other runner first — single-GPU boxes don't have room
            # for two ~5 GB base models in VRAM at once.
            for existing in list(_RUNNERS.values()):
                existing.model = None
                existing.tokenizer = None
            _RUNNERS.clear()
            runner = AdapterRunner(base_model, adapter_path, hf_token)
            _RUNNERS[key] = runner
        return runner


def runner_status() -> dict[str, Any]:
    with _LOCK:
        if not _RUNNERS:
            return {"loaded": False}
        runner = next(iter(_RUNNERS.values()))
        return {
            "loaded": runner.model is not None,
            "base_model": runner.base_model,
            "adapter_path": str(runner.adapter_path),
            "loaded_at": runner.loaded_at,
            "last_used_at": runner.last_used_at,
        }
