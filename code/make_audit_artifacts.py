"""Prepare the revised manuscript's vector figures and numeric TeX tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {
    "Median": "Training median",
    "Ridge": "Ridge",
    "RandomForest": "Random forest",
    "ExtraTrees": "Extra Trees",
    "ContextExtraTrees": "Context Extra Trees",
    "PersonalizedExtraTrees": "Personalized Extra Trees",
    "HistoryExtraTrees": "History Extra Trees",
    "EdgeMLP": "EdgeMLP",
    "CountSAGE": "CountSAGE",
    "EnergySAGE": "EnergySAGE",
    "ShuffledEnergySAGE": "ShuffledEnergySAGE",
    "ShuffledCountSAGE": "ShuffledCountSAGE",
    "PersonalizedHistoryExtraTrees": "Personalized Extra Trees + history",
}
STYLES = [
    ("#101010", "o", "-"),
    ("#25354a", "s", "--"),
    ("#414141", "^", "-."),
    ("#101010", "D", ":"),
]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "font.size": 8.4, "legend.fontsize": 7.7, "axes.labelsize": 8.6,
    "axes.linewidth": 0.65, "xtick.major.width": 0.65, "ytick.major.width": 0.65,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.0, "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def write_figure(fig: plt.Figure, output: Path) -> None:
    fig.savefig(output, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def series(ax: plt.Axes, x, y, style, label, sd=None) -> None:
    color, marker, linestyle = style
    ax.errorbar(
        x, y, yerr=sd, color=color, marker=marker, linestyle=linestyle,
        markersize=4.0, markerfacecolor="white", markeredgewidth=0.8,
        elinewidth=0.65, capsize=2.0, label=label,
    )


def tidy(ax: plt.Axes, y_label: str) -> None:
    ax.set_ylabel(y_label)
    ax.yaxis.grid(True, color="0.88", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=3)


def letter(ax: plt.Axes, label: str) -> None:
    ax.text(-0.10, 1.04, label, transform=ax.transAxes, ha="left", va="bottom")


def baseline_plot(workplace: pd.DataFrame, acn: pd.DataFrame, directory: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.21))
    cases = ["random_session", "chronological", "unseen_user", "unseen_station"]
    cases_short = ["Random", "Future", "Held-out\nuser", "Held-out\nstation"]
    for ax, table, label in zip(axes, [workplace, acn], ["(a)", "(b)"]):
        available = [case for case in cases if case in set(table["protocol"])]
        text = [cases_short[cases.index(case)] for case in available]
        for index, model in enumerate(["Median", "Ridge", "RandomForest", "ExtraTrees"]):
            part = table.loc[table["model"].eq(model)].set_index("protocol").loc[available]
            location = np.arange(len(available)) + (index - 1.5) * 0.14
            color, marker, _ = STYLES[index]
            series(
                ax, location, part["rmse_kwh_mean"], (color, marker, "none"),
                NAMES[model], part["rmse_kwh_std"],
            )
        ax.set_xticks(np.arange(len(available)), text)
        ax.set_xlim(-0.43, len(available) - 0.57)
        tidy(ax, "RMSE (kWh)")
        letter(ax, label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.02), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.085, bottom=0.20, right=0.99, top=0.81, wspace=0.38)
    write_figure(fig, directory / "fig2_protocols.pdf")


def rolling_plot(rolling: pd.DataFrame, directory: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.21))
    models = ["PersonalizedExtraTrees", "CountSAGE", "EnergySAGE", "ContextExtraTrees"]
    for ax, label, metric, unit in zip(
        axes, ["(a)", "(b)"], ["rmse_kwh_mean", "q95_underforecast_kwh_mean"],
        ["RMSE (kWh)", "95th percentile (kWh)"],
    ):
        for model, style in zip(models, STYLES):
            rows = rolling.loc[rolling["model"].eq(model)].sort_values("fold")
            series(ax, rows["fold"], rows[metric], style, NAMES[model])
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("Future block")
        ax.set_xlim(0.82, 6.18)
        tidy(ax, unit)
        letter(ax, label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.02), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.085, bottom=0.20, right=0.99, top=0.81, wspace=0.39)
    write_figure(fig, directory / "fig5_rolling.pdf")


def calibration_plot(workplace: pd.DataFrame, acn: pd.DataFrame, directory: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.44, 2.52))
    ax.plot([46, 100], [46, 100], color="0.47", linestyle=":", linewidth=0.85, zorder=1)
    cases = [
        (workplace, "chronological", "Workplace, future"),
        (acn, "chronological", "ACN, future"),
        (workplace, "unseen_user", "Workplace, held-out user"),
        (acn, "unseen_station", "ACN, held-out station"),
    ]
    for (table, protocol, label), style in zip(cases, STYLES):
        rows = table.loc[table["protocol"].eq(protocol)].sort_values("nominal_coverage")
        series(ax, 100 * rows["nominal_coverage"], 100 * rows["empirical_coverage"], style, label)
    ax.set_xlabel("Nominal coverage (%)")
    ax.set_xlim(46, 99)
    ax.set_ylim(46, 101)
    ax.set_xticks([50, 65, 80, 95])
    ax.set_yticks([50, 65, 80, 95])
    tidy(ax, "Empirical coverage (%)")
    ax.legend(loc="lower right", frameon=False)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.20, top=0.97)
    write_figure(fig, directory / "fig6_calibration.pdf")


def cell_row(*entries) -> str:
    return " & ".join(map(str, entries)) + r" \\"


def section_value(table: pd.DataFrame, **selection) -> pd.Series:
    for column, value in selection.items():
        table = table.loc[table[column].eq(value)]
    if len(table) != 1:
        raise ValueError(f"Expected one result for {selection}, got {len(table)}")
    return table.iloc[0]

FUTURE = "chronological"
PROTOCOLS = ["random_session", FUTURE, "unseen_user", "unseen_station"]
PROTOCOL_LABELS = ["Random", "Future", "Held-out\nuser", "Held-out\nstation"]
RELATIONSHIPS = {
    "seen_pair": "Seen pair",
    "new_pair_known_endpoints": "New pair\nBoth known",
    "new_user_known_station": "New user",
    "known_user_new_station": "New station",
    "both_new": "Both new",
}
TAILS = {
    "at_or_below_q50": r"$E\leq q_{50}$",
    "q50_to_q75": r"$q_{50}<E\leq q_{75}$",
    "q75_to_q90": r"$q_{75}<E\leq q_{90}$",
    "above_q90": r"$E>q_{90}$",
}
CONTRAST_LABELS = [
    "CountSAGE – EdgeMLP",
    "CountSAGE – Personalized ET",
    "EnergySAGE – CountSAGE",
    "EnergySAGE – ShuffledEnergySAGE",
    "CountSAGE – ShuffledCountSAGE",
    "CountSAGE – Personalized ET + history",
]


def decision_plot(workplace: pd.DataFrame, acn: pd.DataFrame, directory: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.85, 2.15))
    tiers = ["arrival_context", "arrival_personalized", "post_session_oracle"]
    for protocol, style, label in zip(PROTOCOLS[:3], STYLES, PROTOCOL_LABELS[:3]):
        rows = workplace.loc[
            workplace["model"].eq("ExtraTrees") & workplace["protocol"].eq(protocol)
        ].set_index("tier").loc[tiers]
        series(left, np.arange(3), rows["rmse_kwh_mean"], style, label.replace("\n", " "))
    left.set_xticks(np.arange(3), ["Arrival", "Arrival + ID", "Post-session"])
    left.set_xlim(-0.20, 2.23)
    left.set_xlabel("Workplace information at prediction")
    left.legend(loc="lower left", frameon=False, ncol=2, fontsize=7.1, columnspacing=1.0)
    chosen = acn.loc[
        acn["model"].eq("ExtraTrees") & acn["protocol"].eq(FUTURE)
    ].set_index("tier").loc[["arrival_on_five_min_subset", "early_5min"]]
    series(right, [0, 1], chosen["rmse_kwh_mean"], STYLES[0], None)
    for x, value in enumerate(chosen["rmse_kwh_mean"]):
        right.annotate(
            f"{value:.2f}", (x, value), xytext=(7, 5), textcoords="offset points", fontsize=7.2
        )
    right.set_xticks([0, 1], ["Arrival", "5-min update"])
    right.set_xlim(-0.25, 1.42)
    right.set_ylim(10.85, 12.90)
    right.set_xlabel("ACN information on matched future sessions")
    for axis, label in zip((left, right), ["(a)", "(b)"]):
        tidy(axis, "RMSE (kWh)")
        letter(axis, label)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.25, top=0.88, wspace=0.39)
    write_figure(figure, directory / "fig3_decision_time.pdf")


def graph_plot(graph: pd.DataFrame, effects: pd.DataFrame, directory: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.37), width_ratios=(1.02, 1.46))
    models = ["PersonalizedExtraTrees", "EdgeMLP", "CountSAGE", "EnergySAGE"]
    labels = ["Personalized ET", "EdgeMLP", "CountSAGE", "EnergySAGE"]
    for index, (model, style, label) in enumerate(zip(models, STYLES, labels)):
        rows = graph.loc[graph["model"].eq(model)].set_index("protocol").loc[PROTOCOLS]
        color, marker, _ = style
        series(left, np.arange(4) + (index - 1.5) * 0.14, rows["rmse_kwh_mean"],
               (color, marker, "none"), label, rows["rmse_kwh_std"])
    left.set_xticks(np.arange(4), ["Random", "Future", "New\nuser", "New\nstation"])
    left.set_xlim(-0.43, 3.43)
    tidy(left, "RMSE (kWh)")
    left.legend(loc="lower center", bbox_to_anchor=(0.53, 1.01), frameon=False, ncol=2)
    left.text(0.03, 0.95, "(a)", transform=left.transAxes, va="top")
    for index, row in enumerate(effects.itertuples()):
        right.errorbar(
            row.effect_kwh, index,
            xerr=[[row.effect_kwh - row.ci_low_kwh], [row.ci_high_kwh - row.effect_kwh]],
            color="0.15", fmt="o", markersize=4.2,
            markerfacecolor="0.15" if index < 4 else "white",
            markeredgewidth=0.8, linewidth=0.8, capsize=2.0,
        )
    right.axvline(0, color="0.42", linestyle=":", linewidth=0.9)
    right.set_yticks(np.arange(len(CONTRAST_LABELS)), CONTRAST_LABELS, fontsize=7.6)
    right.invert_yaxis()
    right.set_xlim(-0.24, 0.135)
    right.set_xlabel("Paired MAE difference (kWh)")
    right.tick_params(direction="out", length=3)
    right.tick_params(axis="y", length=0)
    right.xaxis.grid(True, color="0.90", linewidth=0.45)
    right.set_axisbelow(True)
    right.spines["left"].set_visible(False)
    right.text(-0.79, 1.06, "(b)", transform=right.transAxes, ha="left", va="bottom")
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.20, top=0.73, wspace=1.52)
    write_figure(figure, directory / "fig4_graph_audit.pdf")


def history_data(predictions: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    sessions = predictions.loc[predictions["protocol"].eq(FUTURE)].copy()
    sessions["stratum"] = pd.cut(
        sessions["prior_user_sessions"], [-1, 0, 4, 19, np.inf],
        labels=["0", "1–4", "5–19", "≥20"],
    )
    sessions["sqerr"] = (sessions["actual_kwh"] - sessions["predicted_kwh"]) ** 2
    by_seed = sessions.groupby(["model", "seed", "stratum"], observed=True)["sqerr"].mean().pow(0.5)
    average = by_seed.groupby(["model", "stratum"], observed=True).mean()
    counts = sessions.drop_duplicates("row_index").groupby("stratum", observed=True).size()
    return average, counts


def history_plot(
    history: pd.Series, counts: pd.Series, pairs: pd.DataFrame, directory: Path
) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.05, 2.22), width_ratios=(0.93, 1.28))
    for model, style, label in zip(
        ["PersonalizedExtraTrees", "CountSAGE", "EnergySAGE"],
        STYLES, ["Personalized ET", "CountSAGE", "EnergySAGE"],
    ):
        series(left, np.arange(len(counts)), history.loc[model].reindex(counts.index), style, label)
    left.set_xticks(np.arange(len(counts)), [f"{label}\n({n})" for label, n in counts.items()])
    left.set_xlabel("Prior sessions for user")
    for index, (model, style, label) in enumerate(zip(
        ["PersonalizedHistoryExtraTrees", "CountSAGE", "ShuffledCountSAGE"],
        STYLES, ["Personalized ET + history", "CountSAGE", "ShuffledCountSAGE"],
    )):
        rows = pairs.loc[pairs["model"].eq(model)].set_index("stratum").loc[list(RELATIONSHIPS)]
        color, marker, _ = style
        series(right, np.arange(len(rows)) + (index - 1) * 0.13, rows["rmse_kwh"],
               (color, marker, "none"), label)
    right.set_xticks(np.arange(len(rows)), [
        f"{label}\n({count})" for label, count in zip(RELATIONSHIPS.values(), rows["n_sessions"])
    ], fontsize=7.25)
    right.set_xlabel("Availability of prior user–station links")
    for axis, label, size in [(left, "(a)", len(counts)), (right, "(b)", len(rows))]:
        tidy(axis, "RMSE (kWh)")
        letter(axis, label)
        axis.set_xlim(-0.33, size - 0.67)
        axis.legend(loc="lower center", bbox_to_anchor=(0.54, 1.01),
                    frameon=False, ncol=2, fontsize=7.3, columnspacing=0.9)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.28, top=0.72, wspace=0.39)
    write_figure(figure, directory / "fig7_cold_relationship.pdf")


def strata_plot(target: pd.DataFrame, directory: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(6.85, 2.25))
    for axis, metric, y_label, label in zip(
        axes, ["rmse_kwh", "mean_bias_pred_minus_actual_kwh"],
        ["RMSE (kWh)", "Mean signed error (kWh)"], ["(a)", "(b)"],
    ):
        axis.axhline(0, lw=0.7, linestyle=":", color="0.4")
        for model, style in zip(["PersonalizedExtraTrees", "CountSAGE"], STYLES):
            rows = target.loc[target["model"].eq(model)].set_index("training_target_stratum").loc[list(TAILS)]
            series(axis, np.arange(len(rows)), rows[metric], style, NAMES[model])
        axis.set_xticks(np.arange(len(rows)), [
            f"{label}\n({n})" for label, n in zip(TAILS.values(), rows["n_unique_test_sessions"])
        ])
        axis.set_xlabel("Observed test energy relative to training quantiles")
        axis.set_xlim(-0.33, 3.33)
        tidy(axis, y_label)
        letter(axis, label)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    figure.subplots_adjust(left=0.085, bottom=0.27, right=0.99, top=0.79, wspace=0.40)
    write_figure(figure, directory / "fig8_target_strata.pdf")


def interval(low: float, high: float, digits: int = 3) -> str:
    return rf"$[{low:.{digits}f},\,{high:.{digits}f}]$"


def as_math(value: float) -> str:
    return "$" + f"{value:.3f}" + "$"


def generate_macros(runs: dict, destination: Path) -> None:
    macros = {}

    def metric(key, table, field, style=".3f", **keys):
        value = section_value(runs[table], **keys)[field]
        macros[key] = f"{value:{style}}"

    for key, table, model, protocol in [
        ("WnRandomET", "wbase", "ExtraTrees", "random_session"),
        ("WnChronET", "wbase", "ExtraTrees", FUTURE),
        ("WnUserET", "wbase", "ExtraTrees", "unseen_user"),
        ("AcnRidgeChron", "abase", "Ridge", FUTURE),
        ("GraphChron", "graph", "CountSAGE", FUTURE),
        ("PersonalChron", "graph", "PersonalizedExtraTrees", FUTURE),
    ]:
        metric(key, table, "rmse_kwh_mean", model=model, protocol=protocol)
    for key, table, tier, protocol in [
        ("WnPersonalRandom", "wtier", "arrival_personalized", "random_session"),
        ("WnOracleRandom", "wtier", "post_session_oracle", "random_session"),
        ("AcnChronET", "atier", "arrival_on_five_min_subset", FUTURE),
        ("AcnEarlyChron", "atier", "early_5min", FUTURE),
    ]:
        metric(key, table, "rmse_kwh_mean", model="ExtraTrees", tier=tier, protocol=protocol)
    metric("AcnLiveN", "atier", "n_test_mean", ",.0f", model="ExtraTrees",
           tier="early_5min", protocol=FUTURE)
    metric("AcnLiveTrainN", "atier", "n_train_mean", ",.0f", model="ExtraTrees",
           tier="early_5min", protocol=FUTURE)
    for prefix, table in [("Wn", "wbase"), ("Acn", "abase")]:
        for suffix, model in [("ET", "ExtraTrees"), ("Ridge", "Ridge")]:
            metric(prefix + "Daily" + suffix, table, "daily_budget_wape_pct_mean",
                   ".2f", model=model, protocol=FUTURE)

    coverage_rows = []
    for prefix, table, protocol, label in [
        ("Wn", "wcov", FUTURE, "Workplace, future"),
        ("Acn", "acov", FUTURE, "ACN, future"),
        ("WnGroup", "wcov", "unseen_user", "Workplace, held-out user"),
        ("AcnGroup", "acov", "unseen_station", "ACN, held-out station"),
    ]:
        row = section_value(runs[table], protocol=protocol, nominal_coverage=0.90)
        macros[prefix + "Coverage"] = f"{100 * row.empirical_coverage:.1f}"
        macros[prefix + "Width"] = f"{row.mean_width_kwh:.3f}"
        coverage_rows.append(cell_row(
            label, f"{row.n_calibration:,}", f"{row.n_test:,}",
            f"{100 * row.empirical_coverage:.1f}", f"{row.mean_width_kwh:.3f}",
            f"{row.calibration_quantile_kwh:.3f}",
        ))
    for prefix, table in [("Wn", "wintervals"), ("Acn", "aintervals")]:
        rows = runs[table].loc[runs[table]["protocol"].eq(FUTURE)]
        upper_exceedance = rows["actual_kwh"].gt(rows["upper_kwh"]).mean()
        macros[prefix + "UpperExceedance"] = f"{100 * upper_exceedance:.1f}"

    forecast_rows = []
    for label, table in [("Workplace, arrival", "wbase"), ("ACN, arrival", "abase")]:
        forecast_rows.append(r"\multicolumn{5}{@{}l}{\itshape " + label + r"}\\")
        for model in ["Median", "Ridge", "RandomForest", "ExtraTrees"]:
            row = section_value(runs[table], model=model, protocol=FUTURE)
            forecast_rows.append(cell_row(
                NAMES[model], f"{row.n_test_mean:,.0f}", f"{row.rmse_kwh_mean:.3f}",
                f"{row.mae_kwh_mean:.3f}", as_math(row.r2_mean),
            ))
    forecast_rows.append(r"\multicolumn{5}{@{}l}{\itshape ACN, matched Extra Trees}\\")
    for name, tier in [("Arrival", "arrival_on_five_min_subset"), ("Five-minute update", "early_5min")]:
        row = section_value(runs["atier"], model="ExtraTrees", tier=tier, protocol=FUTURE)
        forecast_rows.append(cell_row(
            name, f"{row.n_test_mean:,.0f}", f"{row.rmse_kwh_mean:.3f}",
            f"{row.mae_kwh_mean:.3f}", as_math(row.r2_mean),
        ))
    macros["ForecastRows"] = "\n".join(forecast_rows)
    rows = []
    fields = ["rmse_kwh", "mae_kwh", "r2", "q95_underforecast_kwh"]
    for model in [
        "ContextExtraTrees", "PersonalizedExtraTrees", "HistoryExtraTrees", "PersonalizedHistoryExtraTrees",
        "EdgeMLP", "CountSAGE", "EnergySAGE", "ShuffledEnergySAGE", "ShuffledCountSAGE",
    ]:
        if model in ("PersonalizedHistoryExtraTrees", "ShuffledCountSAGE"):
            row = runs["additional"].loc[runs["additional"]["model"].eq(model), fields].mean()
        else:
            summary = section_value(runs["graph"], model=model, protocol=FUTURE)
            row = {field: summary[field + "_mean"] for field in fields}
        name = NAMES[model].replace("Extra Trees", "ET")
        rows.append(cell_row(name, f"{row['rmse_kwh']:.3f}", f"{row['mae_kwh']:.3f}",
                             as_math(row["r2"]), f"{row['q95_underforecast_kwh']:.3f}"))
        if model == "PersonalizedHistoryExtraTrees":
            macros["StrongTreeRMSE"] = f"{row['rmse_kwh']:.3f}"
    macros["GraphRows"] = "\n".join(rows)

    def graph_value(model, protocol, field="rmse_kwh_mean"):
        return section_value(runs["graph"], model=model, protocol=protocol)[field]

    macros["RandomGnnGain"] = (
        f"{graph_value('EdgeMLP', 'random_session') - graph_value('CountSAGE', 'random_session'):.3f}"
    )
    macros["StationGraphGap"] = (
        f"{graph_value('CountSAGE', 'unseen_station') - graph_value('PersonalizedExtraTrees', 'unseen_station'):.3f}"
    )
    for key, model in [("CountUnder", "CountSAGE"), ("PersonalUnder", "PersonalizedExtraTrees")]:
        macros[key] = f"{graph_value(model, FUTURE, 'q95_underforecast_kwh_mean'):.3f}"

    labels_tex = [
        r"CountSAGE $-$ EdgeMLP", r"CountSAGE $-$ Personalized ET",
        r"EnergySAGE $-$ CountSAGE", r"EnergySAGE $-$ ShuffledEnergySAGE",
        r"CountSAGE $-$ ShuffledCountSAGE", r"CountSAGE $-$ Personalized ET + history",
    ]
    effect_rows = []
    sensitivity_rows = []
    for prefix, label, row in zip(
        ["Message", "Personal", "Weight", "Topology", "CountShuffle", "CountStrong"],
        labels_tex, runs["effects"].itertuples(),
    ):
        macros[prefix + "Effect"] = as_math(row.effect_kwh)
        macros[prefix + "CI"] = interval(row.ci_low_kwh, row.ci_high_kwh)
        macros[prefix + "Raw"] = f"{row.p_raw:.3f}"
        macros[prefix + "Holm"] = f"{row.p_holm:.3f}" if pd.notna(row.p_holm) else r"\textemdash"
        effect_rows.append(cell_row(
            label, macros[prefix + "Effect"], macros[prefix + "CI"],
            macros[prefix + "Raw"], macros[prefix + "Holm"],
        ))
        if pd.notna(row.p_holm):
            sensitivity_rows.append(cell_row(
                label, interval(row.boot_low_kwh, row.boot_high_kwh),
                interval(row.station_ci_low_kwh, row.station_ci_high_kwh),
                interval(row.leave_user_out_min_kwh, row.leave_user_out_max_kwh, digits=4),
            ))
    macros["ContrastRows"] = "\n".join(effect_rows)
    macros["SensitivityRows"] = "\n".join(sensitivity_rows)

    for index, key in enumerate(["Zero", "Small", "Middle", "Large"]):
        macros["History" + key] = str(runs["counts"].iloc[index])
        macros["EnergyHistory" + key] = f"{runs['history'].loc['EnergySAGE'].iloc[index]:.3f}"
    pairs = runs["pairs"]
    macros["FamiliarN"] = str(section_value(pairs, model="CountSAGE", stratum="seen_pair").n_sessions)
    macros["FamiliarPct"] = f"{100 * int(macros['FamiliarN']) / runs['counts'].sum():.2f}"
    for key, field, stratum, style in [
        ("NewPairN", "n_sessions", "new_pair_known_endpoints", "d"),
        ("NewPairUsers", "n_users", "new_pair_known_endpoints", "d"),
        ("NewUserKnownN", "n_sessions", "new_user_known_station", "d"),
        ("BothNewN", "n_sessions", "both_new", "d"),
    ]:
        metric(key, "pairs", field, style, model="CountSAGE", stratum=stratum)
    pair_names = ["CountSAGE", "ShuffledCountSAGE", "PersonalizedHistoryExtraTrees", "PersonalizedExtraTrees"]
    for key, model in zip(["PairCountRMSE", "PairShuffleRMSE", "PairTreeRMSE"], pair_names[:3]):
        metric(key, "pairs", "rmse_kwh", model=model, stratum="new_pair_known_endpoints")
    pair_rows = []
    for stratum, label in zip(RELATIONSHIPS, [
        "Previously seen pair", "New pair, both endpoints seen",
        "New user, station seen", "User seen, new station", "Both endpoints new",
    ]):
        part = pairs.loc[pairs["stratum"].eq(stratum)].set_index("model")
        pair_rows.append(cell_row(
            label, part.loc["CountSAGE", "n_sessions"], part.loc["CountSAGE", "n_users"],
            *(f"{part.loc[model, 'rmse_kwh']:.3f}" for model in pair_names),
        ))
    macros["PairRows"] = "\n".join(pair_rows)

    for label, stratum in [("Low", "at_or_below_q50"), ("High", "above_q90")]:
        row = section_value(runs["target"], model="CountSAGE", training_target_stratum=stratum)
        macros[label + "TailRMSE"] = f"{row.rmse_kwh:.3f}"
        macros[label + "TailBias"] = as_math(row.mean_bias_pred_minus_actual_kwh)

    for key, model in [
        ("Personal", "PersonalizedExtraTrees"), ("Count", "CountSAGE"),
        ("Energy", "EnergySAGE"), ("Context", "ContextExtraTrees"),
    ]:
        metric("Roll" + key, "overall", "rmse_kwh_mean", model=model)
        metric("Last" + key, "rolling", "rmse_kwh_mean", model=model, fold=6)
    last = section_value(runs["origins"], fold=6)
    macros["LastTrainMean"] = f"{last.train_mean_kwh:.3f}"
    macros["LastTestMean"] = f"{last.test_mean_kwh:.3f}"
    macros["OriginRows"] = "\n".join(cell_row(
        row.fold, f"{row.train_fraction:.0%}".replace("%", r"\%"), f"{row.n_train:,}",
        row.n_unfinished_excluded, row.n_test, row.test_start_timestamp,
        f"{row.test_unseen_pair_pct:.1f}",
    ) for row in runs["origins"].itertuples())
    noise = runs["noise"]
    noise_rows = []
    macros["NoiseN"] = str(int(noise.loc[noise["scenario"].eq("Distance masked"), "altered_sessions"].iloc[0]))
    for model, prefix in [("PersonalizedExtraTrees", "NoisePersonal"), ("CountSAGE", "NoiseCount")]:
        for index, scenario in enumerate(noise["scenario"].unique()):
            part = noise.loc[noise["model"].eq(model) & noise["scenario"].eq(scenario)]
            if scenario == "Distance masked":
                macros[prefix + "Masked"] = f"{part['rmse_kwh'].mean():.3f}"
            noise_rows.append(cell_row(
                NAMES[model] if index == 0 else "", scenario, int(part["altered_sessions"].iloc[0]),
                *(f"{part[field].mean():.3f}" for field in ("rmse_kwh", "mae_kwh", "q95_underforecast_kwh")),
            ))
    macros["NoiseRows"] = "\n".join(noise_rows)
    macros["CoverageRows"] = "\n".join(coverage_rows)

    cat_rows = []
    for protocol, split, prefix in [("random_session", "Random", "CatRandom"), (FUTURE, "Future", "CatFuture")]:
        for tier, description in [("arrival", "Arrival + identity"), ("retrospective", "+ final duration and end time")]:
            cat = runs["cat"].loc[runs["cat"]["protocol"].eq(protocol) & runs["cat"]["information"].eq(tier)]
            values = cat[["rmse_kwh", "mae_kwh", "r2"]].mean()
            macros[prefix + ("Arrival" if tier == "arrival" else "Oracle")] = f"{values.rmse_kwh:.3f}"
            spread = "$" + rf"{values.rmse_kwh:.3f} \pm {cat.rmse_kwh.std():.3f}" + "$"
            cat_rows.append(cell_row(
                split if tier == "arrival" else "", description,
                f"{cat.n_train.iloc[0]:,}", f"{cat.n_test.iloc[0]:,}", spread,
                f"{values.mae_kwh:.3f}", as_math(values.r2),
            ))
    macros["CatRows"] = "\n".join(cat_rows)
    destination.write_text(
        "% Generated from archived benchmark results.\n" + "\n".join(
            rf"\newcommand{{\{name}}}{{{value}}}" for name, value in macros.items()
        ) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures_compact"))
    parser.add_argument("--macros", type=Path, default=Path("audit_results.tex"))
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    manifest = {
        "wbase": "workplace/model_protocol_summary.csv", "abase": "acn_revision/model_protocol_summary.csv",
        "wtier": "workplace/decision_time_summary.csv", "atier": "acn_revision/decision_time_summary.csv",
        "wcov": "workplace/conformal_calibration.csv", "acov": "acn_revision/conformal_calibration.csv",
        "wintervals": "workplace/conformal_intervals_90.csv",
        "aintervals": "acn_revision/conformal_intervals_90.csv",
        "graph": "graph/graph_protocol_summary.csv", "predictions": "graph/graph_predictions.csv",
        "target": "graph/target_strata_summary.csv", "original_effects": "paired_graph.csv",
        "additional_effects": "controls/additional_graph_contrasts.csv",
        "additional": "controls/additional_model_results.csv", "pairs": "controls/relationship_controls.csv",
        "rolling": "rolling/rolling_origin_summary.csv", "overall": "rolling/rolling_origin_overall.csv",
        "origins": "rolling/rolling_origin_diagnostics.csv", "noise": "noise_audit.csv",
    }
    runs = {key: pd.read_csv(args.results / path) for key, path in manifest.items()}
    runs["effects"] = pd.concat([runs["original_effects"], runs["additional_effects"]], ignore_index=True)
    runs["history"], runs["counts"] = history_data(runs["predictions"])
    baseline_plot(runs["wbase"], runs["abase"], args.figures)
    decision_plot(runs["wtier"], runs["atier"], args.figures)
    graph_plot(runs["graph"], runs["effects"], args.figures)
    history_plot(runs["history"], runs["counts"], runs["pairs"], args.figures)
    rolling_plot(runs["rolling"], args.figures)
    calibration_plot(runs["wcov"], runs["acov"], args.figures)
    strata_plot(runs["target"], args.figures)
    if not args.figures_only:
        runs["cat"] = pd.read_csv(args.results / "conference_catboost.csv")
        generate_macros(runs, args.macros)


if __name__ == "__main__":
    main()
