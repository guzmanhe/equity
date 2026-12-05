"""Colours and line styles, matching the plots of clear-coalition-ai/token-cost-equity.

The brand colours below are the ones in ``MODEL_COLOR_OVERRIDES`` of that repository's
``scripts/03_analysis/plot_ratio_flores200.py`` (commit pinned in :mod:`equitylib.pins`), applied here per lab so that
every model of a lab shares the lab's colour, as upstream does for tokenizers that are shared. Two labs have no
colour upstream and were added here with their public brand colours: xAI (black) and MiniMax (``#F23F5D``).
Models of one lab are told apart by dash pattern (upstream's convention for models that share a colour) and by labels.
"""
from __future__ import annotations

import zlib

# colour per lab -------------------------------------------------------------------------------------------------
LAB_COLORS = {
    "anthropic": "#d97757",     # upstream: claude-fable-5
    "openai": "#10A37F",        # upstream: gpt-5, gpt-oss
    "google": "#0D652D",        # upstream: gemini, gemma
    "meta": "#0082FB",          # upstream: Llama (Muse models are Meta's)
    "qwen": "#FF6701",          # upstream: Qwen
    "moonshotai": "#0000ee",    # upstream: Kimi
    "deepseek": "#4D6BFE",      # upstream: DeepSeek
    "cohere": "#FF7759",        # upstream: Command A+
    "z-ai": "#1a94ff",          # upstream: GLM
    "x-ai": "#000000",          # added here (not in upstream)
    "minimax": "#F23F5D",       # added here (not in upstream)
}
LAB_NAMES = {"anthropic": "Anthropic", "openai": "OpenAI", "google": "Google", "meta": "Meta", "qwen": "Qwen",
             "moonshotai": "Moonshot AI", "deepseek": "DeepSeek", "cohere": "Cohere", "z-ai": "Z.ai", "x-ai": "xAI",
             "minimax": "MiniMax", "other": "Other"}
# upstream tab20 fallback for any lab not listed (stable per lab name)
_TAB20 = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a", "#d62728", "#ff9896", "#9467bd", "#c5b0d5",
          "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d", "#17becf", "#9edae5"]

# how a model id or a bare name / Hugging Face org maps to a lab ----------------------------------------------------
_ORG = {"anthropic": "anthropic", "openai": "openai", "google": "google", "meta": "meta", "meta-models": "meta",
        "meta-llama": "meta", "facebook": "meta", "qwen": "qwen", "moonshotai": "moonshotai", "deepseek": "deepseek",
        "deepseek-ai": "deepseek", "cohere": "cohere", "coherelabs": "cohere", "z-ai": "z-ai", "zai-org": "z-ai",
        "x-ai": "x-ai", "xai": "x-ai", "minimax": "minimax", "minimaxai": "minimax"}
_PREFIX = {"claude": "anthropic", "gemini": "google", "gemma": "google", "gpt": "openai", "muse": "meta", "llama": "meta",
           "qwen": "qwen", "kimi": "moonshotai", "deepseek": "deepseek", "command": "cohere", "glm": "z-ai", "grok": "x-ai",
           "minimax": "minimax"}


def lab_of(model: str) -> str:
    """Lab key of a model id (``lab/name``), a Hugging Face id (``org/name``) or a bare name (``gemini-4-argon``)."""
    if "/" in model:
        org = model.split("/")[0].lower()
        if org in _ORG:
            return _ORG[org]
        model = model.split("/")[-1]
    return _PREFIX.get(model.split("-")[0].lower(), "other")


def color_of(model: str) -> str:
    lab = lab_of(model)
    if lab in LAB_COLORS:
        return LAB_COLORS[lab]
    return _TAB20[zlib.crc32(model.encode()) % len(_TAB20)]


# line styles: upstream's patterns, handed out in order to the models of one lab ------------------------------------
LINE_STYLES = ["solid", (0, (5, 2)), (0, (1, 2)), "dashdot", (0, (3, 2)), (0, (3, 1, 1, 1))]


def line_styles(models) -> dict:
    """Model -> line style: the first model of a lab is solid, later ones take upstream's dash patterns in turn."""
    seen, out = {}, {}
    for m in models:
        lab = lab_of(m)
        i = seen.get(lab, 0)
        out[m] = LINE_STYLES[i % len(LINE_STYLES)]
        seen[lab] = i + 1
    return out


# neutral text, grid and band colours used by upstream's figures ---------------------------------------------------
INK = "#333333"
MUTE = "#666666"
TEXT = "#555555"
GRID_Y, GRID_X = "#dedede", "#ececec"
AXIS = "#c2c2c2"
# the two script-annotation colours of upstream's token-count figure, used for the into/out-of-English pair
BLUE, BROWN = "#2436D9", "#9A6400"

# Joshi resource classes (0 = least resourced ... 5 = most): an ordered, colour-blind-safe ramp (viridis, dark = least
# resourced); unknown class in grey. Upstream colours categories, not ordered classes, so this is not from upstream.
JOSHI_COLORS = {0: "#440154", 1: "#3b528b", 2: "#21918c", 3: "#5ec962", 4: "#b5de2b", 5: "#f1e51d"}
JOSHI_UNKNOWN = "#999999"
