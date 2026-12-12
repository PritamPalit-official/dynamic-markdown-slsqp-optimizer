"""Publication-grade visualization suite for Dynamic Markdown Optimization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from markdownkit.data_loader import COHORTS
from markdownkit.elasticity import ElasticityModel
from markdownkit.optimizer import MARKDOWN_RUNGS

plt.rcParams["text.parse_math"] = False
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9

COHORT_COLORS = {
    "Winter_Outerwear": "#1D4ED8",
    "Festive_Ethnic": "#7C3AED",
    "Athletic_Footwear": "#0D9488",
    "Fresh_Bakery_Dry": "#D97706",
}


def generate_all_charts(
    elasticity_model: ElasticityModel,
    sku_comp_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
    summary: Dict[str, Any],
    output_dir: str | Path = "images",
) -> List[Path]:
    """Render and save the 4 diagnostic and benchmark charts into ``output_dir``."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved: List[Path] = []
    saved.append(_plot_elasticity_decay_diagnostics(elasticity_model, out_path / "elasticity_decay_diagnostics.png"))
    saved.append(_plot_markdown_ladder_trajectories(weekly_df, sku_comp_df, out_path / "markdown_ladder_trajectories.png"))
    saved.append(_plot_policy_margin_sellthrough(summary, out_path / "policy_margin_sellthrough_benchmark.png"))
    saved.append(_plot_inventory_clearance_heatmap(weekly_df, out_path / "inventory_clearance_heatmap.png"))
    return saved


def _plot_elasticity_decay_diagnostics(
    model: ElasticityModel,
    filepath: Path,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    cohorts = list(COHORTS)
    y_pos = np.arange(len(cohorts))
    bp_vals = [model.cohort_params[c]["beta_price"] for c in cohorts]
    bp_err = [1.96 * model.cohort_params[c]["beta_price_se"] for c in cohorts]
    colors = [COHORT_COLORS[c] for c in cohorts]

    ax1.barh(y_pos, bp_vals, xerr=bp_err, height=0.52, color=colors, alpha=0.88, capsize=4, ecolor="#334155")
    ax1.axvline(-1.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Elasticity Threshold (-1.0)")
    ax1.axvline(model.pooled_beta_price, color="#0F172A", linestyle=":", linewidth=1.4, label=f"Pooled Beta_Price ({model.pooled_beta_price:.2f})")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([c.replace("_", " ") for c in cohorts], fontsize=10, fontweight="bold")
    ax1.set_ylim(len(cohorts) - 0.15, -0.75)
    ax1.set_xlim(min(bp_vals) - 0.55, -0.4)
    ax1.set_xlabel("Price Elasticity Coefficient (Beta_Price, 95% CI)", fontsize=10, fontweight="bold")
    ax1.set_title("Panel Log-Log Price Elasticity by Cohort", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for idx, val in enumerate(bp_vals):
        ax1.text(val + 0.05, idx, f"{val:.2f}", va="center", ha="left", color="#FFFFFF", fontsize=9.5, fontweight="bold")

    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="#F8FAFC")

    weeks = np.arange(1, 13, dtype=float)
    for c in cohorts:
        bw = model.cohort_params[c]["beta_week"]
        rel_demand = 100.0 * np.exp(bw * (weeks - 1.0))
        ax2.plot(
            weeks,
            rel_demand,
            marker="o",
            linewidth=2.3,
            markersize=5,
            color=COHORT_COLORS[c],
            label=f"{c.replace('_', ' ')} (Beta_Week={bw:.3f})",
        )

    ax2.axvspan(8.7, 12.3, color="#FEF2F2", alpha=0.75, label="Late-Season Clearance Window (Wk 9-12)")
    ax2.set_xticks(weeks)
    ax2.set_ylim(0, 108)
    ax2.set_xlabel("Selling Week (1 = Season Open, 12 = Terminal Shelf-Life)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Baseline Demand Index at Full Price (Week 1 = 100)", fontsize=10, fontweight="bold")
    ax2.set_title("Seasonal Demand Decay Toward Week 12 Terminal Cutoff", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="#FFFFFF")

    fig.suptitle(
        f"Time-Decaying Elasticity Panel Regression (N={model.n_obs:,} SKU-Weeks, Pooled R2={model.pooled_r2:.3f})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(filepath, dpi=180)
    plt.close(fig)
    return filepath


def _plot_markdown_ladder_trajectories(
    weekly_df: pd.DataFrame,
    sku_comp_df: pd.DataFrame,
    filepath: Path,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), dpi=180, sharex=True)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, cohort in zip(axes.flat, COHORTS):
        cdf = sku_comp_df[sku_comp_df["cohort"] == cohort].sort_values("margin_lift_usd", ascending=False)
        rep_sku = str(cdf.iloc[len(cdf) // 4]["sku_id"])
        wdf = weekly_df[weekly_df["sku_id"] == rep_sku].sort_values("week")
        p0 = float(cdf[cdf["sku_id"] == rep_sku]["P0"].iloc[0])
        i0 = float(cdf[cdf["sku_id"] == rep_sku]["I0"].iloc[0])

        weeks = wdf["week"].to_numpy()
        ax.plot(weeks, wdf["slsqp_cont_price"], linestyle="--", linewidth=1.8, color="#64748B", label="Continuous SLSQP")
        ax.step(weeks, wdf["slsqp_ladder_price"], where="mid", linewidth=2.5, marker="s", markersize=5, color=COHORT_COLORS[cohort], label="SLSQP 4-Rung Ladder (.99)")
        ax.step(weeks, wdf["wait_price"], where="mid", linewidth=2.0, linestyle=":", color="#DC2626", label="Wait-Until-Clearance (Wk 9)")

        ax_inv = ax.twinx()
        ax_inv.fill_between(weeks, 0, (wdf["slsqp_inv_remaining"] / i0) * 100.0, color=COHORT_COLORS[cohort], alpha=0.10)
        ax_inv.plot(weeks, (wdf["wait_inv_remaining"] / i0) * 100.0, color="#DC2626", alpha=0.38, linewidth=1.3, linestyle="-.")
        ax_inv.set_ylim(0, 108)
        ax_inv.set_ylabel("Remaining Inv (%)", fontsize=8.5, color="#475569")
        ax_inv.spines["top"].set_visible(False)

        ax.set_ylim(p0 * 0.42, p0 * 1.12)
        ax.set_xticks(weeks)
        ax.set_title(f"{cohort.replace('_', ' ')} | {rep_sku} (P0=${p0:.2f}, I0={int(i0)})", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_ylabel("Price ($)", fontsize=9.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        if cohort == COHORTS[0]:
            ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    axes[1, 0].set_xlabel("Selling Week (1-12)", fontsize=10, fontweight="bold")
    axes[1, 1].set_xlabel("Selling Week (1-12)", fontsize=10, fontweight="bold")

    fig.suptitle(
        "SLSQP Continuous vs 4-Rung Discretized Markdown (.99) & Inventory Burn-Down",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(filepath, dpi=180)
    plt.close(fig)
    return filepath


def _plot_policy_margin_sellthrough(
    summary: Dict[str, Any],
    filepath: Path,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    cohorts = list(COHORTS)
    x = np.arange(len(cohorts))
    width = 0.35

    cs = summary["cohort_summary"]
    slsqp_m = [cs[c]["slsqp_gross_margin_usd"] / 1000.0 for c in cohorts]
    wait_m = [cs[c]["wait_gross_margin_usd"] / 1000.0 for c in cohorts]
    lifts = [cs[c]["margin_lift_pct"] for c in cohorts]

    b1 = ax1.bar(x - width / 2, wait_m, width, label="Wait-Until-Clearance (Wk 9-12)", color="#94A3B8")
    b2 = ax1.bar(x + width / 2, slsqp_m, width, label="SLSQP Dynamic Markdown", color="#1D4ED8")

    max_m = max(max(slsqp_m), max(wait_m))
    ax1.set_ylim(0, max_m * 1.28)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c.replace("_", "\n") for c in cohorts], fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Total Gross Margin ($ Thousands)", fontsize=10, fontweight="bold")
    ax1.set_title("Gross Margin by Cohort: SLSQP vs Wait-Until-Clearance", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.6, frameon=True, facecolor="#F8FAFC")

    for rect, lift in zip(b2, lifts):
        h = rect.get_height()
        ax1.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + max_m * 0.02,
            f"${h:,.0f}k\n(+{lift:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1E3A8A",
        )
    for rect in b1:
        h = rect.get_height()
        ax1.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + max_m * 0.02,
            f"${h:,.0f}k",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#475569",
        )

    slsqp_st = [cs[c]["slsqp_sell_through_pct"] for c in cohorts]
    wait_st = [cs[c]["wait_sell_through_pct"] for c in cohorts]
    waste_red = [cs[c]["salvage_waste_reduction_pct"] for c in cohorts]

    s1 = ax2.bar(x - width / 2, wait_st, width, label="Wait-Until-Clearance Sell-Through %", color="#CBD5E1")
    s2 = ax2.bar(x + width / 2, slsqp_st, width, label="SLSQP Dynamic Sell-Through %", color="#0D9488")

    ax2.set_ylim(0, 128)
    ax2.set_xticks(x)
    ax2.set_xticklabels([c.replace("_", "\n") for c in cohorts], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Seasonal Inventory Sell-Through (%)", fontsize=10, fontweight="bold")
    ax2.set_title("Sell-Through % & Salvage Waste Reduction", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.2, frameon=True, facecolor="#F8FAFC")

    for rect, wr in zip(s2, waste_red):
        h = rect.get_height()
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + 1.8,
            f"{h:.1f}%\n(-{wr:.0f}% waste)",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#115E59",
        )
    for rect in s1:
        h = rect.get_height()
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + 1.8,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#475569",
        )

    fig.suptitle(
        f"Portfolio Benchmark ({summary['n_skus']} SKUs): +{summary['margin_lift_pct']:.1f}% Margin Lift "
        f"(+${summary['margin_lift_usd']:,.0f}) | {summary['slsqp_sell_through_pct']:.1f}% vs {summary['wait_sell_through_pct']:.1f}% Sell-Through",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(filepath, dpi=180)
    plt.close(fig)
    return filepath


def _plot_inventory_clearance_heatmap(
    weekly_df: pd.DataFrame,
    filepath: Path,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: % of SKUs in each markdown rung across Weeks 1..12
    rung_counts = (
        weekly_df.groupby(["week", "rung_index"])["sku_id"]
        .count()
        .unstack(fill_value=0)
    )
    for r in range(len(MARKDOWN_RUNGS)):
        if r not in rung_counts.columns:
            rung_counts[r] = 0
    rung_counts = rung_counts[[0, 1, 2, 3]]
    rung_pct = rung_counts.div(rung_counts.sum(axis=1), axis=0) * 100.0

    weeks = rung_pct.index.to_numpy()
    rung_colors = ["#1E40AF", "#0D9488", "#D97706", "#DC2626"]
    rung_labels = ["Full Price (0%)", "20% Off", "35% Off", "50% Off"]

    bottom = np.zeros(len(weeks))
    for r in range(4):
        vals = rung_pct[r].to_numpy()
        ax1.bar(weeks, vals, bottom=bottom, color=rung_colors[r], width=0.72, label=rung_labels[r], alpha=0.90)
        bottom += vals

    ax1.set_xticks(weeks)
    ax1.set_ylim(0, 118)
    ax1.set_xlabel("Selling Week (1-12)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Share of 500 SKUs (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Dynamic Markdown Ladder Adoption Across Season", fontsize=11, fontweight="bold", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=4, fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    # Right panel: Portfolio remaining inventory burn-down (%)
    inv_agg = (
        weekly_df.groupby("week")[["I0", "slsqp_inv_remaining", "wait_inv_remaining"]]
        .sum()
        .reset_index()
    )
    slsqp_rem_pct = (inv_agg["slsqp_inv_remaining"] / inv_agg["I0"]) * 100.0
    wait_rem_pct = (inv_agg["wait_inv_remaining"] / inv_agg["I0"]) * 100.0

    ax2.plot(inv_agg["week"], wait_rem_pct, marker="o", linewidth=2.3, color="#64748B", linestyle="--", label="Wait-Until-Clearance Remaining Inv %")
    ax2.plot(inv_agg["week"], slsqp_rem_pct, marker="s", linewidth=2.6, color="#0D9488", label="SLSQP Dynamic Markdown Remaining Inv %")
    ax2.fill_between(inv_agg["week"], slsqp_rem_pct, wait_rem_pct, color="#0D9488", alpha=0.14, label="Prevented Terminal Salvage Gap")

    w12_slsqp = float(slsqp_rem_pct.iloc[-1])
    w12_wait = float(wait_rem_pct.iloc[-1])
    ax2.annotate(
        f"Wk 12 Salvage: {w12_wait:.1f}%",
        xy=(12, w12_wait),
        xytext=(7.1, min(92.0, w12_wait + 28.0)),
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.2},
        fontsize=9.0,
        fontweight="bold",
        color="#475569",
    )
    ax2.annotate(
        f"Wk 12 Salvage: {w12_slsqp:.1f}%",
        xy=(12, w12_slsqp),
        xytext=(7.1, max(3.0, w12_slsqp + 7.5)),
        arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.2},
        fontsize=9.0,
        fontweight="bold",
        color="#0F766E",
    )

    ax2.set_xticks(inv_agg["week"])
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("Selling Week (1-12)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Unsold Portfolio Inventory (% of I0)", fontsize=10, fontweight="bold")
    ax2.set_title("Portfolio Inventory Depletion Curve (Weeks 1-12)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=8.6, frameon=True, facecolor="#FFFFFF")

    fig.suptitle(
        "Portfolio Ladder Scheduling & Terminal Salvage Waste Mitigation",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(filepath, dpi=180)
    plt.close(fig)
    return filepath
