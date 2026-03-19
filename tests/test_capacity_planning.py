from capacity_planning import (
    build_compute_analysis,
    estimate_inference_resources,
    estimate_qlora_training_resources,
    parse_model_params_b,
)


def test_parse_model_params_from_model_name():
    assert parse_model_params_b("qwen3:1.7b") == 1.7
    assert parse_model_params_b("llama-3.1-8B-instruct") == 8.0


def test_inference_estimate_contains_quantitative_budget():
    report = estimate_inference_resources(
        model_name="qwen3:1.7b",
        concurrent_requests=2,
        context_tokens=4096,
    )
    assert report["recommended_vram_gib"] >= 1.0
    assert report["recommended_cpu_ram_gib"] >= 6.0
    assert report["recommended_cpu_cores"] >= 4


def test_training_estimate_scales_with_model_size():
    small = estimate_qlora_training_resources(model_name="qwen3:1.7b", dataset_examples=500)
    large = estimate_qlora_training_resources(model_name="qwen2.5:7b", dataset_examples=500)
    assert large["recommended_vram_gib"] > small["recommended_vram_gib"]
    assert large["recommended_cpu_ram_gib"] > small["recommended_cpu_ram_gib"]


def test_compute_analysis_contains_current_and_scenarios():
    analysis = build_compute_analysis(
        current_model_name="qwen3:1.7b",
        dataset_examples=300,
        avg_tokens_per_example=1500,
        concurrent_parsers=2,
        context_tokens=4096,
    )
    assert analysis["current_model"]["model_name"] == "qwen3:1.7b"
    assert len(analysis["scenarios"]) == 3
    assert "production_parser_strategy" in analysis["recommendations"]
