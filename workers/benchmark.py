from __future__ import annotations


def benchmark_summary(preset: str) -> dict[str, object]:
    presets = {
        "safe": {"latency_ms": 480, "tokens_per_second": 38, "stability": "high"},
        "balanced": {"latency_ms": 340, "tokens_per_second": 55, "stability": "medium-high"},
        "fast": {"latency_ms": 260, "tokens_per_second": 72, "stability": "demo-only"},
    }
    return presets.get(preset, presets["safe"])
