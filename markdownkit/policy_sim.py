"""Policy simulation benchmarking SLSQP Dynamic Markdown vs Wait-Until-Clearance."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from markdownkit.elasticity import ElasticityModel
from markdownkit.optimizer import (
    SKUOptimizationResult,
    apply_psychological_ending,
    get_ladder_prices,
)


def _simulate_sku_policy(
    prices: np.ndarray,
    alpha: float,
    beta_price: float,
    beta_week: float,
    p0: float,
    unit_cost: float,
    salvage_value: float,
    i0: float,
) -> Dict[str, Any]:
    """Simulate weekly inventory depletion, revenue, salvage, and gross margin."""
    n_weeks = len(prices)
    weeks = np.arange(n_weeks, dtype=float)
    uncapped_q = np.exp(alpha + beta_week * weeks) * np.power(
        np.maximum(prices, 1e-4) / p0, beta_price
    )

    sold_per_week = np.zeros(n_weeks, dtype=float)
    inv_remaining = np.zeros(n_weeks, dtype=float)
    rem = float(i0)
    for t in range(n_weeks):
        sold_t = min(rem, float(uncapped_q[t]))
        sold_per_week[t] = sold_t
        rem = max(0.0, rem - sold_t)
        inv_remaining[t] = rem

    total_sold = float(np.sum(sold_per_week))
    terminal_salvage_units = max(0.0, float(i0) - total_sold)
    sales_revenue = float(np.sum(prices * sold_per_week))
    salvage_revenue = terminal_salvage_units * float(salvage_value)
    total_cost = float(i0) * float(unit_cost)
    gross_margin = sales_revenue + salvage_revenue - total_cost

    return {
        "sold_per_week": sold_per_week,
        "inv_remaining": inv_remaining,
        "total_sold": total_sold,
        "terminal_salvage_units": terminal_salvage_units,
        "sales_revenue": sales_revenue,
        "salvage_revenue": salvage_revenue,
        "total_cost": total_cost,
        "gross_margin": gross_margin,
        "sell_through_pct": (total_sold / float(i0)) * 100.0 if i0 > 0 else 0.0,
    }


def benchmark_policies(
    opt_results: List[SKUOptimizationResult],
    elasticity_model: ElasticityModel,
    clearance_start_week: int = 9,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Compare SLSQP Dynamic Markdown against Wait-Until-Clearance across all SKUs.

    Wait-Until-Clearance holds Full Price (``P0``) in Weeks 1..8 and drops to a
    flat ``50% Off`` clearance price in Weeks 9..12.
    """
    sku_comparison_rows = []
    weekly_trajectory_rows = []

    for opt in opt_results:
        c_params = elasticity_model.cohort_params[opt.cohort]
        alpha = elasticity_model.sku_alphas[opt.sku_id]
        bp = float(c_params["beta_price"])
        bw = float(c_params["beta_week"])
        n_weeks = len(opt.ladder_prices)

        p_floor = max(
            apply_psychological_ending(opt.p0 * 0.50, opt.p0, opt.salvage_value * 1.05),
            round(opt.salvage_value * 1.05, 2),
        )
        ladder_catalog = get_ladder_prices(opt.p0, p_floor)
        full_price = float(ladder_catalog[0])
        clearance_price = float(ladder_catalog[3])

        wait_prices = np.array(
            [
                full_price if (w + 1) < clearance_start_week else clearance_price
                for w in range(n_weeks)
            ],
            dtype=float,
        )

        sim_slsqp_ladder = _simulate_sku_policy(
            prices=opt.ladder_prices,
            alpha=alpha,
            beta_price=bp,
            beta_week=bw,
            p0=opt.p0,
            unit_cost=opt.unit_cost,
            salvage_value=opt.salvage_value,
            i0=opt.i0,
        )
        sim_slsqp_cont = _simulate_sku_policy(
            prices=opt.continuous_prices,
            alpha=alpha,
            beta_price=bp,
            beta_week=bw,
            p0=opt.p0,
            unit_cost=opt.unit_cost,
            salvage_value=opt.salvage_value,
            i0=opt.i0,
        )
        sim_wait = _simulate_sku_policy(
            prices=wait_prices,
            alpha=alpha,
            beta_price=bp,
            beta_week=bw,
            p0=opt.p0,
            unit_cost=opt.unit_cost,
            salvage_value=opt.salvage_value,
            i0=opt.i0,
        )

        sku_comparison_rows.append(
            {
                "sku_id": opt.sku_id,
                "cohort": opt.cohort,
                "I0": opt.i0,
                "P0": opt.p0,
                "unit_cost": opt.unit_cost,
                "salvage_value": opt.salvage_value,
                "slsqp_success": opt.slsqp_success,
                "slsqp_cont_margin": sim_slsqp_cont["gross_margin"],
                "slsqp_margin": sim_slsqp_ladder["gross_margin"],
                "wait_margin": sim_wait["gross_margin"],
                "margin_lift_usd": sim_slsqp_ladder["gross_margin"] - sim_wait["gross_margin"],
                "slsqp_revenue": sim_slsqp_ladder["sales_revenue"],
                "wait_revenue": sim_wait["sales_revenue"],
                "revenue_lift_usd": sim_slsqp_ladder["sales_revenue"] - sim_wait["sales_revenue"],
                "slsqp_sold": sim_slsqp_ladder["total_sold"],
                "wait_sold": sim_wait["total_sold"],
                "slsqp_salvage_units": sim_slsqp_ladder["terminal_salvage_units"],
                "wait_salvage_units": sim_wait["terminal_salvage_units"],
                "slsqp_sell_through_pct": sim_slsqp_ladder["sell_through_pct"],
                "wait_sell_through_pct": sim_wait["sell_through_pct"],
                "total_cost": sim_slsqp_ladder["total_cost"],
            }
        )

        for t in range(n_weeks):
            weekly_trajectory_rows.append(
                {
                    "sku_id": opt.sku_id,
                    "cohort": opt.cohort,
                    "week": t + 1,
                    "I0": opt.i0,
                    "slsqp_cont_price": float(opt.continuous_prices[t]),
                    "slsqp_ladder_price": float(opt.ladder_prices[t]),
                    "wait_price": float(wait_prices[t]),
                    "rung_index": int(opt.ladder_rungs[t]),
                    "slsqp_sold": float(sim_slsqp_ladder["sold_per_week"][t]),
                    "wait_sold": float(sim_wait["sold_per_week"][t]),
                    "slsqp_inv_remaining": float(sim_slsqp_ladder["inv_remaining"][t]),
                    "wait_inv_remaining": float(sim_wait["inv_remaining"][t]),
                }
            )

    sku_comp_df = pd.DataFrame(sku_comparison_rows)
    weekly_df = pd.DataFrame(weekly_trajectory_rows)

    tot_i0 = float(sku_comp_df["I0"].sum())
    tot_slsqp_margin = float(sku_comp_df["slsqp_margin"].sum())
    tot_slsqp_cont_margin = float(sku_comp_df["slsqp_cont_margin"].sum())
    tot_wait_margin = float(sku_comp_df["wait_margin"].sum())
    tot_slsqp_rev = float(sku_comp_df["slsqp_revenue"].sum())
    tot_wait_rev = float(sku_comp_df["wait_revenue"].sum())
    tot_slsqp_sold = float(sku_comp_df["slsqp_sold"].sum())
    tot_wait_sold = float(sku_comp_df["wait_sold"].sum())
    tot_slsqp_salvage = float(sku_comp_df["slsqp_salvage_units"].sum())
    tot_wait_salvage = float(sku_comp_df["wait_salvage_units"].sum())
    tot_cost = float(sku_comp_df["total_cost"].sum())

    margin_lift_usd = tot_slsqp_margin - tot_wait_margin
    margin_lift_pct = (margin_lift_usd / abs(tot_wait_margin)) * 100.0 if tot_wait_margin != 0 else 0.0
    rev_lift_usd = tot_slsqp_rev - tot_wait_rev
    rev_lift_pct = (rev_lift_usd / tot_wait_rev) * 100.0 if tot_wait_rev > 0 else 0.0
    slsqp_st_pct = (tot_slsqp_sold / tot_i0) * 100.0
    wait_st_pct = (tot_wait_sold / tot_i0) * 100.0
    salvage_reduction_units = tot_wait_salvage - tot_slsqp_salvage
    salvage_reduction_pct = (
        (salvage_reduction_units / tot_wait_salvage) * 100.0
        if tot_wait_salvage > 0
        else 0.0
    )

    cohort_summary: Dict[str, Dict[str, float]] = {}
    for cohort, cdf in sku_comp_df.groupby("cohort"):
        c_i0 = float(cdf["I0"].sum())
        c_slsqp_m = float(cdf["slsqp_margin"].sum())
        c_wait_m = float(cdf["wait_margin"].sum())
        c_slsqp_r = float(cdf["slsqp_revenue"].sum())
        c_wait_r = float(cdf["wait_revenue"].sum())
        c_slsqp_s = float(cdf["slsqp_sold"].sum())
        c_wait_s = float(cdf["wait_sold"].sum())
        c_slsqp_salv = float(cdf["slsqp_salvage_units"].sum())
        c_wait_salv = float(cdf["wait_salvage_units"].sum())
        cohort_summary[str(cohort)] = {
            "n_skus": int(len(cdf)),
            "total_i0": round(c_i0, 1),
            "slsqp_gross_margin_usd": round(c_slsqp_m, 2),
            "wait_gross_margin_usd": round(c_wait_m, 2),
            "margin_lift_usd": round(c_slsqp_m - c_wait_m, 2),
            "margin_lift_pct": round(((c_slsqp_m - c_wait_m) / abs(c_wait_m)) * 100.0, 2),
            "slsqp_revenue_usd": round(c_slsqp_r, 2),
            "wait_revenue_usd": round(c_wait_r, 2),
            "revenue_lift_pct": round(((c_slsqp_r - c_wait_r) / c_wait_r) * 100.0, 2),
            "slsqp_sell_through_pct": round((c_slsqp_s / c_i0) * 100.0, 2),
            "wait_sell_through_pct": round((c_wait_s / c_i0) * 100.0, 2),
            "slsqp_salvage_units": round(c_slsqp_salv, 1),
            "wait_salvage_units": round(c_wait_salv, 1),
            "salvage_waste_reduction_pct": round(
                ((c_wait_salv - c_slsqp_salv) / c_wait_salv) * 100.0, 2
            ),
        }

    summary = {
        "n_skus": int(len(sku_comp_df)),
        "total_i0_units": round(tot_i0, 1),
        "total_landed_cost_usd": round(tot_cost, 2),
        "slsqp_convergence_rate_pct": round(
            float(sku_comp_df["slsqp_success"].mean()) * 100.0, 2
        ),
        "slsqp_continuous_gross_margin_usd": round(tot_slsqp_cont_margin, 2),
        "slsqp_gross_margin_usd": round(tot_slsqp_margin, 2),
        "wait_gross_margin_usd": round(tot_wait_margin, 2),
        "margin_lift_usd": round(margin_lift_usd, 2),
        "margin_lift_pct": round(margin_lift_pct, 2),
        "slsqp_revenue_usd": round(tot_slsqp_rev, 2),
        "wait_revenue_usd": round(tot_wait_rev, 2),
        "revenue_lift_usd": round(rev_lift_usd, 2),
        "revenue_lift_pct": round(rev_lift_pct, 2),
        "slsqp_sell_through_pct": round(slsqp_st_pct, 2),
        "wait_sell_through_pct": round(wait_st_pct, 2),
        "sell_through_lift_pp": round(slsqp_st_pct - wait_st_pct, 2),
        "slsqp_salvage_units": round(tot_slsqp_salvage, 1),
        "wait_salvage_units": round(tot_wait_salvage, 1),
        "salvage_waste_reduction_units": round(salvage_reduction_units, 1),
        "salvage_waste_reduction_pct": round(salvage_reduction_pct, 2),
        "pct_skus_slsqp_beats_wait": round(
            float((sku_comp_df["margin_lift_usd"] > 0).mean()) * 100.0, 2
        ),
        "cohort_summary": cohort_summary,
    }

    return sku_comp_df, weekly_df, summary
