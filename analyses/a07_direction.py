"""Into vs out of English, per model: the same 202 languages scored in both directions (FLORES chrF++ and pass@1).

Models that reproduce the English references in X to English output (flagged with a dagger) are shown but left out
of the pooled curves. For the two models that changed provider between the runs, English to X is taken from the
re-route run (``en-x-reroute``), so both directions use the same provider."""
from pathlib import Path

import pandas as pd

from equitylib import compute as C
from equitylib import io, plots as P
from analyses import _common as K


def _enx_like_for_like(df: pd.DataFrame, enx: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rr = io.wide(df, "flores", "chrfpp", "en-x-reroute").reindex(enx.index)
    used = [m for m in rr.columns if m in enx.columns and rr[m].notna().all()]
    out = enx.copy()
    for m in used:
        out[m] = rr[m]
    return out, used


def run(df: pd.DataFrame, out: Path) -> dict:
    info = io.languages(df)
    fl = K.flagged(df, "x-en")
    xen = K.flores(df, "chrfpp", "x-en")
    enx, rerouted = _enx_like_for_like(df, K.flores(df, "chrfpp", "en-x").reindex(xen.index))
    models = [m for m in xen.columns if m in enx.columns]
    xen, enx = xen[models], enx[models]

    t = pd.DataFrame({"chrfpp_en_x": enx.mean(), "chrfpp_x_en": xen.mean()})
    t["gap_into_minus_out"] = t.chrfpp_x_en - t.chrfpp_en_x
    t["share_langs_better_into"] = (xen > enx).mean()
    t["rank_en_x"] = t.chrfpp_en_x.rank(ascending=False).astype(int)
    t["rank_x_en"] = t.chrfpp_x_en.rank(ascending=False).astype(int)
    p_enx = K.flores(df, "pass_rate_50", "en-x")[models]
    p_xen = K.flores(df, "pass_rate_50", "x-en")[models]
    t["one_minus_auc2_en_x"], t["one_minus_auc2_x_en"] = C.gap_auc(p_enx), C.gap_auc(p_xen)
    t["avg_pass_en_x_pct"], t["avg_pass_x_en_pct"] = p_enx.mean() * 100, p_xen.mean() * 100
    t["reproduces_references"] = t.index.isin(fl)
    t["en_x_from_reroute"] = t.index.isin(rerouted)
    t = t.sort_values("gap_into_minus_out", ascending=False)
    t.index.name = "model"
    K.save_table(t, out, "direction_by_model")

    figs = []

    def dumbbell(col_out, col_in, order_by, xlabel, title, name):
        order = t.sort_values(order_by).index
        fig, ax = P.new_axes((9.5, 7.0))
        for i, m in enumerate(order):
            c = P.color_of(m)
            ax.plot([t.loc[m, col_out], t.loc[m, col_in]], [i, i], color=c, lw=2.2, alpha=0.8)
            ax.scatter(t.loc[m, col_out], i, s=60, facecolor="white", edgecolor=c, linewidth=2, zorder=3)
            ax.scatter(t.loc[m, col_in], i, s=60, color=c, zorder=3)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([P.short(m, fl) for m in order])
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        if fl:
            P.dagger_note(fig)
        return P.save(fig, K.fig_path(out, name)).name

    # 1. mean chrF++ out of and into English (higher is better)
    figs.append(dumbbell("chrfpp_en_x", "chrfpp_x_en", "chrfpp_x_en",
                         "Mean chrF++ over the 202 languages (hollow = English to X, filled = X to English)",
                         "Into vs out of English, by model", "direction_by_model"))
    # 2. equity in the two directions (1-AUC2; lower is more even)
    figs.append(dumbbell("one_minus_auc2_en_x", "one_minus_auc2_x_en", "one_minus_auc2_x_en",
                         "1-AUC2 over the 202 languages (hollow = English to X, filled = X to English; lower = more even)",
                         "Equity in the two directions, by model", "direction_equity"))

    # 3. pooled cumulative curves over the models that do not reproduce the references
    keep = [m for m in models if m not in fl]
    order_l = C.language_order(xen.index, info).lang.tolist()
    cum = pd.DataFrame({"Into English (X to en)": xen[keep].mean(axis=1), "Out of English (en to X)": enx[keep].mean(axis=1)})
    cum = C.cumulative_mean(cum, order_l)
    K.save_table(cum.assign(language_added=order_l), out, "direction_cumulative_pooled")
    fig, ax = P.new_axes((10.5, 6.0))
    for col, c in zip(cum.columns, (P.BLUE, P.BROWN)):
        ax.plot(cum.index, cum[col], color=c, lw=2.4)
        ax.annotate(f"{col} {cum[col].iloc[-1]:.1f}", (cum.index.max(), cum[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=P.INK, annotation_clip=False)
    ax.set_xlabel("Number of languages in the set (most resourced first)")
    ax.set_ylabel("Mean chrF++ over the first N languages")
    ax.set_xlim(1, len(order_l))
    ax.set_title("Mean chrF++ as languages are added: into vs out of English")
    fig.text(0.01, -0.02, f"Pooled over the {len(keep)} models that do not reproduce the English references; one curve per direction.",
             fontsize=8.5, color=P.MUTE)
    figs.append(P.save(fig, K.fig_path(out, "direction_cumulative_pooled")).name)

    # 4. gap by Joshi class (pooled over the same models)
    gap_lang = (xen[keep].mean(axis=1) - enx[keep].mean(axis=1)).rename("gap")
    by_class = gap_lang.to_frame().join(info.joshi_class).groupby("joshi_class").gap.agg(["median", "mean", "count"])
    K.save_table(by_class, out, "direction_gap_by_joshi")

    # consistency check against the pooled numbers published with the report (sotm-2026-12), when they cover the same models
    s = pd.DataFrame({"x_en": io.wide(df, "sotm_pooled", "x_en", columns="model").iloc[:, 0],
                      "en_x": io.wide(df, "sotm_pooled", "en_x", columns="model").iloc[:, 0]}).reindex(xen.index)
    ours = pd.DataFrame({"x_en": xen[keep].mean(axis=1), "en_x": enx[keep].mean(axis=1)})
    return {"figures": figs, "models": len(models), "flagged": sorted(fl), "rerouted_en_x": rerouted,
            "pooled_final_x_en": round(cum.iloc[-1, 0], 1), "pooled_final_en_x": round(cum.iloc[-1, 1], 1),
            "max_abs_diff_vs_sotm_pooled": {c: round(float((ours[c] - s[c]).abs().max()), 2) for c in ours}}


if __name__ == "__main__":
    K.main(run)
