from __future__ import annotations

"""Smart causal-LM loader that handles multimodal Gemma 3 / Gemma 4.

The newer Gemma checkpoints (e.g. ``google/gemma-4-E2B-it``) ship their
weights as ``Gemma4ForConditionalGeneration`` (vision + text). For text
fine-tuning and inference we want the language-decoder-only variant
(``Gemma4ForCausalLM``). ``AutoModelForCausalLM`` won't pick that up
automatically, so we route based on the config's ``model_type``.
"""

from typing import Any


_CAUSAL_LM_BY_MODEL_TYPE: dict[str, str] = {
    "gemma4": "Gemma4ForCausalLM",
    "gemma4_text": "Gemma4ForCausalLM",
    "gemma3": "Gemma3ForCausalLM",
    "gemma3_text": "Gemma3ForCausalLM",
    "gemma3n": "Gemma3nForCausalLM",
    "gemma3n_text": "Gemma3nForCausalLM",
}


def load_causal_lm(model_id: str, *, token: str | None, dtype, **extra) -> Any:
    """Load ``model_id`` as a causal language model.

    Tries the obvious ``AutoModelForCausalLM`` first; if the architecture is
    a multimodal variant we fall back to the explicit text-decoder class for
    that model family.
    """
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    common: dict[str, Any] = {
        "token": token,
        "torch_dtype": dtype,
        "device_map": "auto",
        **extra,
    }

    # 1. Most models: AutoModelForCausalLM works directly.
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, **common)
    except (ValueError, KeyError):
        pass

    # 2. Multimodal Gemma family: route by config.model_type.
    cfg = AutoConfig.from_pretrained(model_id, token=token)
    model_type = getattr(cfg, "model_type", "")
    cls_name = _CAUSAL_LM_BY_MODEL_TYPE.get(model_type)
    if cls_name and hasattr(transformers, cls_name):
        cls = getattr(transformers, cls_name)
        return cls.from_pretrained(model_id, **common)

    # 3. Last-ditch: load as image-text-to-text and unwrap the language model.
    try:
        from transformers import AutoModelForImageTextToText

        full = AutoModelForImageTextToText.from_pretrained(model_id, **common)
        return getattr(full, "language_model", full)
    except Exception as exc:  # noqa: BLE001 - any failure here we want to surface
        raise RuntimeError(
            f"Could not load {model_id} as a causal LM. The architecture "
            f"({getattr(cfg, 'architectures', None)}, model_type={model_type}) "
            f"is not in the known mapping. Original error: {exc}"
        ) from exc
