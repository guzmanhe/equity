"""Into vs out of English, per model: the same 202 languages scored in both directions (FLORES chrF++ and pass@1).

Models that reproduce the English references in X to English output (flagged with a dagger) are shown but left out
of the pooled curves. For the two models that changed provider between the runs, English to X is taken from the
re-route run (``en-x-reroute``), so both directions use the same provider."""
from pathlib import Path

import pandas as pd

import matplotlib.pyplot as plt

from equitylib import compute as C
from equitylib import clear_style as cs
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
    p_enx = K.flores(df, K.PASS_METRIC, "en-x")[models]
    p_xen = K.flores(df, K.PASS_METRIC, "x-en")[models]
    t["pass_rate_gap_en_x"], t["pass_rate_gap_x_en"] = C.mean_gap(p_enx, anchor=K.ANCHOR), C.mean_gap(p_xen, anchor=K.ANCHOR)
    t["avg_pass_en_x_pct"], t["avg_pass_x_en_pct"] = p_enx.mean() * 100, p_xen.mean() * 100
    t["reproduces_references"] = t.index.isin(fl)
    t["en_x_from_reroute"] = t.index.isin(rerouted)
    t = t.sort_values("gap_into_minus_out", ascending=False)
    t.index.name = "model"
    K.save_table(t, out, "direction_by_model")

    figs = []

    def dumbbell(col_out, col_in, order_by, xlabel, headline, subtitle, name):
        order = list(t.sort_values(order_by).index)
        fig, ax = P.new_axes((cs.DOUBLE, 4.4))
        for i, m in enumerate(order):
            c = P.color_of(m)
            spot = P.is_spot(m)
            ax.plot([t.loc[m, col_out], t.loc[m, col_in]], [i, i], color=c, lw=1.4 if spot else 0.8, zorder=2)
            ax.scatter(t.loc[m, col_out], i, s=22 if spot else 16, marker=P.DIR_MARKERS["en-x"], color=c, lw=0, zorder=3)
            if m in fl:
                ax.scatter(t.loc[m, col_in], i, s=34, marker=P.DIR_MARKERS["x-en"], facecolor="white", edgecolor=c if spot else P.INK2, hatch="//////", lw=0.9, zorder=4)
            else:
                ax.scatter(t.loc[m, col_in], i, s=22 if spot else 16, marker=P.DIR_MARKERS["x-en"], color=c, lw=0, zorder=3)
            diff = t.loc[m, col_in] - t.loc[m, col_out]
            ax.text(1.005, i, f"{diff:+.2f}" if abs(t.loc[m, col_in]) < 5 else f"{diff:+.1f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=5.8, color=P.INK2)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([P.short(m, fl) for m in order])
        for lab, m in zip(ax.get_yticklabels(), order):
            if P.is_spot(m):
                lab.set_color(P.color_of(m)); lab.set_fontweight("semibold")
        ax.tick_params(axis="y", length=0)
        ax.text(1.005, len(order) - 0.4, "into minus out", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=5.8, color=P.MUTED)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        ax.margins(y=0.03)
        P.key_legend(ax, [plt.Line2D([], [], marker=P.DIR_MARKERS[d], ls="", color=P.INK2, ms=4.5, label=P.DIR_NAMES[d]) for d in ("en-x", "x-en")]
                     + [plt.Line2D([], [], marker="o", ls="", color=P.CONTEXT, ms=4.5, label="other models")]
                     + ([plt.Line2D([], [], marker="^", ls="", markerfacecolor="white", markeredgecolor=P.INK2, ms=5, label="reproduces the English reference (hatched)")] if fl else []),
                     y=-0.16)
        data = t[[col_out, col_in]].rename_axis("model").reset_index()
        return P.finish(fig, K.fig_path(out, name), headline, subtitle, data).name

    n_better = int((t.gap_into_minus_out > 0).sum())
    # 1. mean chrF++ out of and into English (higher is better)
    figs.append(dumbbell("chrfpp_en_x", "chrfpp_x_en", "chrfpp_x_en", "mean chrF++ over 202 languages",
                         f"{n_better} of {len(t)} models translate better into English than out of it; the difference ranges from {t.gap_into_minus_out.min():+.1f} to {t.gap_into_minus_out.max():+.1f} chrF++ points",
                         "Mean chrF++ over the same 202 languages, English to X (circle) and X to English (triangle), FLORES-200"
                         + ("; hatched triangles reproduce the English reference (recall, not translation)" if fl else ""), "direction_by_model"))
    # 2. equity in the two directions (pass-rate gap; lower is more even)
    kk = t[~t.index.isin(fl)]
    figs.append(dumbbell("pass_rate_gap_en_x", "pass_rate_gap_x_en", "pass_rate_gap_x_en",
                         "pass-rate gap over 202 languages (lower = more even)",
                         f"Into English the pass-rate gap is smaller for {int((kk.pass_rate_gap_x_en < kk.pass_rate_gap_en_x).sum())} of {len(kk)} models that do not reproduce the references",
                         f"Pass-rate gap (pass = sentence chrF++ > {K.PASS_THRESHOLD}), English to X (circle) and X to English (triangle), FLORES-200", "direction_equity"))

    # 3. pooled cumulative curves over the models that do not reproduce the references
    keep = [m for m in models if m not in fl]
    order_l = C.language_order(xen.index, info).lang.tolist()
    cum = pd.DataFrame({"Into English (X to English)": xen[keep].mean(axis=1), "Out of English (English to X)": enx[keep].mean(axis=1)})
    cum = C.cumulative_mean(cum, order_l)
    K.save_table(cum.assign(language_added=order_l), out, "direction_cumulative_pooled")
    fig, ax = P.new_axes((cs.SINGLE * 1.6, 3.0))
    for col, c, d_ in zip(cum.columns, (cs.CATEGORICAL[0], cs.CATEGORICAL[1]), ("x-en", "en-x")):
        ax.plot(cum.index, cum[col], color=c, lw=1.6, marker=P.DIR_MARKERS[d_], markevery=(10 if d_ == "en-x" else 0, 20), markersize=3.5, markerfacecolor=c)
    for (col, c), y in zip(zip(cum.columns, (cs.CATEGORICAL[0], cs.CATEGORICAL[1])), cs.spread([cum[x].iloc[-1] for x in cum.columns], gap=1.6)):
        ax.text(cum.index.max() + 3, y, f"{col.split(' (')[0]} {cum[col].iloc[-1]:.1f}", va="center", fontsize=6.0, color=c, clip_on=False)
    ax.set_xlabel("languages added (most resourced first)")
    ax.set_ylabel("mean chrF++ over the first N languages")
    ax.set_xlim(1, len(order_l))
    ax.grid(axis="x", visible=False)
    ax.axvspan(1, 10, color=cs.ROWSHADE, zorder=0, lw=0)
    ax.text(11, ax.get_ylim()[0], "fewer than 10 languages: noisy", fontsize=5.6, color=P.MUTED, va="bottom", ha="left")
    figs.append(P.finish(fig, K.fig_path(out, "direction_cumulative_pooled"),
                         f"Across all {len(order_l)} languages the pooled model averages {cum.iloc[-1, 0]:.1f} chrF++ into English and {cum.iloc[-1, 1]:.1f} out of English",
                         f"Mean chrF++ over the first N languages, ranked by resource level, pooled over {len(keep)} models that do not reproduce the English references",
                         cum.rename_axis("N").reset_index()).name)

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
