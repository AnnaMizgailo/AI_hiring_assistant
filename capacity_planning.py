from __future__ import annotations

import math
import re
from typing import Any, Dict, List


BITS_PER_PARAM = {
    "q2": 2.5,
    "q3": 3.5,
    "q4": 4.5,
    "q4_k_m": 4.5,
    "q5": 5.5,
    "q8": 8.5,
    "fp16": 16.0,
}

DEFAULT_MODEL_SCENARIOS = ["qwen3:1.7b", "qwen2.5:3b", "qwen2.5:7b"]


def _to_gib(bytes_value: float) -> float:
    return round(bytes_value / (1024 ** 3), 2)


def parse_model_params_b(model_name: str) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)\s*b", (model_name or "").lower())
    if match:
        return float(match.group(1))
    return 1.7


def estimate_inference_resources(
    *,
    model_name: str,
    quantization: str = "q4_k_m",
    concurrent_requests: int = 2,
    context_tokens: int = 4096,
) -> Dict[str, Any]:
    params_b = parse_model_params_b(model_name)
    bits = BITS_PER_PARAM.get(quantization, 4.5)

    model_weights_gib = _to_gib(params_b * 1_000_000_000 * bits / 8 * 1.08)
    kv_cache_gib = round(params_b * (context_tokens / 4096.0) * max(1, concurrent_requests) * 0.06, 2)
    runtime_overhead_gib = round(0.8 + (0.12 * max(1, concurrent_requests)), 2)
    total_vram_gib = round(model_weights_gib + kv_cache_gib + runtime_overhead_gib, 2)

    cpu_ram_gib = round(max(6.0, model_weights_gib * 1.7 + max(1, concurrent_requests) * 0.75 + 2.5), 2)
    cpu_cores = max(4, math.ceil(params_b * 2 + concurrent_requests))
    disk_gib = round(max(12.0, model_weights_gib * 3.5 + 6.0), 2)

    return {
        "model_name": model_name,
        "params_b": params_b,
        "quantization": quantization,
        "context_tokens": int(context_tokens),
        "concurrent_requests": int(concurrent_requests),
        "model_weights_gib": model_weights_gib,
        "kv_cache_gib": kv_cache_gib,
        "runtime_overhead_gib": runtime_overhead_gib,
        "recommended_vram_gib": total_vram_gib,
        "recommended_cpu_ram_gib": cpu_ram_gib,
        "recommended_cpu_cores": cpu_cores,
        "recommended_disk_gib": disk_gib,
    }


def estimate_qlora_training_resources(
    *,
    model_name: str,
    dataset_examples: int,
    avg_tokens_per_example: int = 1800,
    sequence_length: int = 4096,
    epochs: int = 3,
    quantization: str = "q4_k_m",
    micro_batch_size: int = 1,
    gradient_accumulation: int = 8,
) -> Dict[str, Any]:
    params_b = parse_model_params_b(model_name)
    bits = BITS_PER_PARAM.get(quantization, 4.5)

    base_weights_gib = _to_gib(params_b * 1_000_000_000 * bits / 8 * 1.08)
    activation_gib = round(max(0.8, params_b * (sequence_length / 2048.0) * micro_batch_size * 0.28), 2)
    adapter_gib = round(max(0.4, params_b * 0.08), 2)
    optimizer_gib = round(max(0.4, params_b * 0.12), 2)
    total_vram_gib = round(base_weights_gib + activation_gib + adapter_gib + optimizer_gib + 1.2, 2)

    dataset_tokens = max(1, int(dataset_examples)) * max(1, int(avg_tokens_per_example))
    cpu_ram_gib = round(max(16.0, total_vram_gib * 1.6 + dataset_tokens / 1_500_000), 2)
    disk_gib = round(max(20.0, base_weights_gib * 4.0 + dataset_examples * 0.01), 2)
    cpu_cores = max(8, math.ceil(params_b * 2.5))

    effective_batch = max(1, micro_batch_size * gradient_accumulation)
    tokens_per_second = max(60.0, 520.0 / max(params_b, 1.0))
    estimated_hours = round(dataset_tokens * max(1, epochs) / (tokens_per_second * 3600), 2)

    return {
        "model_name": model_name,
        "params_b": params_b,
        "quantization": quantization,
        "dataset_examples": int(dataset_examples),
        "avg_tokens_per_example": int(avg_tokens_per_example),
        "sequence_length": int(sequence_length),
        "epochs": int(epochs),
        "micro_batch_size": int(micro_batch_size),
        "gradient_accumulation": int(gradient_accumulation),
        "effective_batch_size": int(effective_batch),
        "base_weights_gib": base_weights_gib,
        "activation_gib": activation_gib,
        "adapter_gib": adapter_gib,
        "optimizer_gib": optimizer_gib,
        "recommended_vram_gib": total_vram_gib,
        "recommended_cpu_ram_gib": cpu_ram_gib,
        "recommended_cpu_cores": cpu_cores,
        "recommended_disk_gib": disk_gib,
        "estimated_training_hours": estimated_hours,
    }


def build_compute_analysis(
    *,
    current_model_name: str = "qwen3:1.7b",
    dataset_examples: int = 500,
    avg_tokens_per_example: int = 1800,
    concurrent_parsers: int = 2,
    context_tokens: int = 4096,
) -> Dict[str, Any]:
    current_inference = estimate_inference_resources(
        model_name=current_model_name,
        concurrent_requests=concurrent_parsers,
        context_tokens=context_tokens,
    )

    scenarios: List[Dict[str, Any]] = []
    for model_name in DEFAULT_MODEL_SCENARIOS:
        scenarios.append(
            {
                "model_name": model_name,
                "inference": estimate_inference_resources(
                    model_name=model_name,
                    concurrent_requests=concurrent_parsers,
                    context_tokens=context_tokens,
                ),
                "qlora_training": estimate_qlora_training_resources(
                    model_name=model_name,
                    dataset_examples=dataset_examples,
                    avg_tokens_per_example=avg_tokens_per_example,
                    sequence_length=context_tokens,
                ),
            }
        )

    recommendations = {
        "production_parser_strategy": (
            "Use the feedback loop immediately for online adaptation, "
            "and run scheduled QLoRA only after collecting at least 200-500 approved examples."
        ),
        "minimum_local_inference_tier": {
            "gpu_vram_gib": current_inference["recommended_vram_gib"],
            "cpu_ram_gib": current_inference["recommended_cpu_ram_gib"],
            "cpu_cores": current_inference["recommended_cpu_cores"],
        },
        "safe_training_window": "Run QLoRA as an offline batch job outside recruiter peak hours.",
    }

    return {
        "assumptions": {
            "quantization": "q4_k_m",
            "context_tokens": int(context_tokens),
            "concurrent_parsers": int(concurrent_parsers),
            "dataset_examples": int(dataset_examples),
            "avg_tokens_per_example": int(avg_tokens_per_example),
        },
        "current_model": current_inference,
        "scenarios": scenarios,
        "recommendations": recommendations,
    }
