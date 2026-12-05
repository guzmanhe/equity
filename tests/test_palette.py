"""The palette must match token-cost-equity's ``MODEL_COLOR_OVERRIDES`` (scripts/03_analysis/plot_ratio_flores200.py)."""
import pytest

from equitylib import palette as P

# copied from upstream at the pinned commit; tokenizer / model id -> colour
UPSTREAM = {
    "tiiuae/Falcon3-7B-Instruct": "#6302fd",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4": "#76B900",
    "CohereLabs/command-a-plus-05-2026-bf16": "#FF7759",
    "openai/gpt-oss-20b": "#10A37F",
    "gpt-5": "#10A37F",
    "zai-org/GLM-5.3": "#1a94ff",
    "Qwen/Qwen3.6-35B-A3B": "#FF6701",
    "moonshotai/Kimi-K3": "#0000ee",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": "#4D6BFE",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct": "#0082FB",
    "claude-fable-5": "#d97757",
    "google/gemma-4-E4B-it": "#0D652D",
    "gemini-3.8-flash": "#0D652D",
}
# labs upstream has no colour for are not tested against it (Falcon, NVIDIA, NLLB are not evaluated here)
NOT_IN_LIBRARY = {"tiiuae/Falcon3-7B-Instruct", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"}


@pytest.mark.parametrize("model,color", [(m, c) for m, c in UPSTREAM.items() if m not in NOT_IN_LIBRARY])
def test_colour_matches_upstream(model, color):
    assert P.color_of(model).lower() == color.lower()


def test_every_evaluated_model_has_a_lab_colour():
    from equitylib.build import load_aliases
    for m in load_aliases().model:
        assert P.lab_of(m) in P.LAB_COLORS, m


def test_line_styles_distinguish_models_of_one_lab():
    st = P.line_styles(["google/gemini-4-argon", "anthropic/claude-fable-5.2", "google/gemini-4-carbon"])
    assert st["google/gemini-4-argon"] == "solid" and st["google/gemini-4-carbon"] != "solid"
    assert st["anthropic/claude-fable-5.2"] == "solid"


def test_lab_mapping_for_all_name_styles():
    assert P.lab_of("meta-models/Muse-Spark-Open-816B-A42B") == "meta"
    assert P.lab_of("muse-wonder-1.0") == "meta"
    assert P.lab_of("MiniMaxAI/MiniMax-M3.1-Flash") == "minimax"
    assert P.lab_of("grok-4.7") == "x-ai"
    assert P.lab_of("unknown/thing") == "other"
