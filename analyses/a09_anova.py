"""How much of the variation in quality is due to the language and how much to the model: two-way ANOVA (language x
model, one value per cell, additive model) on the FLORES-200 table, with checks that the split is robust.

Main specification: pass@1, English to X, all fully scored models, the 202 evaluated languages. Checks: pass@1 on the
arcsine-square-root scale (variance-stabilising for proportions), without the weakest model (command-a-plus, an outlier
on every measure), without the languages whose scripts put chrF++, and so the pass threshold, on a lower scale (Chinese,
Cantonese, Japanese, Korean), X to English (leaving out the models that reproduce the English references), and chrF++.

For each specification: the share of the total sum of squares due to language, model and residual (eta squared), the
less biased omega squared, F tests of both main effects, a 95% bootstrap interval over languages (languages resampled
with replacement, models kept), and Tukey's one-degree-of-freedom test for a multiplicative language x model component
in the residual."""
from pathlib import Path

import numpy as np
import pandas as pd

from equitylib import compute as C
from analyses import _common as K

CJK = ("zho_Hans", "zho_Hant", "yue_Hant", "jpn_Jpan", "kor_Hang")
OUTLIER = "cohere/command-a-plus"
N_BOOT = 2000
SEED = 20261205


def _bootstrap(wide: pd.DataFrame, n: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = wide.to_numpy(float)
    out = np.empty((n, 2))
    for i in range(n):
        s = x[rng.integers(0, len(x), len(x))]
        g = s.mean()
        ss_t = ((s - g) ** 2).sum()
        out[i] = (s.shape[1] * ((s.mean(axis=1) - g) ** 2).sum() / ss_t, s.shape[0] * ((s.mean(axis=0) - g) ** 2).sum() / ss_t)
    lo, hi = np.percentile(out, [2.5, 97.5], axis=0)
    return pd.DataFrame({"lo": lo, "hi": hi}, index=["language", "model"])


def _row(name: str, wide: pd.DataFrame) -> dict:
    t = C.two_way_anova(wide)
    ci = _bootstrap(wide)
    tk = C.tukey_nonadditivity(wide)
    r = {"specification": name, "n_languages": wide.shape[0], "n_models": wide.shape[1]}
    for src in ("language", "model"):
        r.update({f"eta_sq_{src}": t.loc[src, "eta_sq"], f"eta_sq_{src}_lo": ci.loc[src, "lo"], f"eta_sq_{src}_hi": ci.loc[src, "hi"],
                  f"omega_sq_{src}": t.loc[src, "omega_sq"], f"F_{src}": t.loc[src, "F"], f"df_{src}": int(t.loc[src, "df"]), f"p_{src}": t.loc[src, "p"]})
    r.update({"eta_sq_residual": t.loc["residual", "eta_sq"], "df_residual": int(t.loc["residual", "df"]),
              "language_to_model_ss_ratio": t.loc["language", "ss"] / t.loc["model", "ss"],
              "tukey_F": tk["F"], "tukey_p": tk["p"], "tukey_share_of_residual": tk["share_of_residual"]})
    return r


def specifications(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    fl = K.flagged(df, "x-en")
    chrf = K.flores(df, "chrfpp", "en-x")
    pas = K.flores(df, K.PASS_METRIC, "en-x")[chrf.columns]
    chrf_x = K.flores(df, "chrfpp", "x-en")
    chrf_x = chrf_x[[m for m in chrf_x.columns if m not in fl]]
    pas_x = K.flores(df, K.PASS_METRIC, "x-en")[chrf_x.columns]
    return {
        "pass@1, English to X (main)": pas,
        "pass@1 arcsine-sqrt, English to X": np.arcsin(np.sqrt(pas.clip(0, 1))),
        "pass@1, English to X, without command-a-plus": pas.drop(columns=[OUTLIER], errors="ignore"),
        "pass@1, English to X, without CJK": pas.drop(index=[l for l in CJK if l in pas.index]),
        "pass@1, X to English": pas_x,
        "pass@1, X to English, without command-a-plus": pas_x.drop(columns=[OUTLIER], errors="ignore"),
        "chrF++, English to X": chrf,
        "chrF++, X to English": chrf_x,
    }


def run(df: pd.DataFrame, out: Path) -> dict:
    specs = specifications(df)
    for name, w in specs.items():
        if w.isna().any().any():
            raise ValueError(f"{name}: incomplete table")
    t = pd.DataFrame([_row(n, w) for n, w in specs.items()]).set_index("specification")
    K.save_table(t, out, "anova_variance")
    main = C.two_way_anova(specs["pass@1, English to X (main)"])
    main.index.name = "source"
    K.save_table(main, out, "anova_main")
    m = t.iloc[0]
    return {"language_share": round(float(m.eta_sq_language), 3), "model_share": round(float(m.eta_sq_model), 3),
            "tables": ["anova_variance", "anova_main"]}


if __name__ == "__main__":
    K.main(run)
