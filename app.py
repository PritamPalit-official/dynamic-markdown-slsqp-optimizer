"""Streamlit Prescriptive Markdown Simulator & Portfolio Analytics Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from markdownkit.data_loader import COHORT_SPECS, COHORTS, load_or_generate_panel
from markdownkit.elasticity import fit_panel_elasticity
from markdownkit.optimizer import MARKDOWN_RUNGS, optimize_sku_markdown
from markdownkit.policy_sim import _simulate_sku_policy

plt.rcParams["text.parse_math"] = False

st.set_page_config(
    page_title="Dynamic Markdown & Terminal-Inventory SLSQP Optimizer",
    page_icon="📉",
    layout="wide",
)


def _format_currency(usd_val: float, currency: str, fx_rate: float = 83.0) -> str:
    if currency == "INR (₹)":
        val = usd_val * fx_rate
        return f"₹{val:,.0f}"
    return f"${usd_val:,.2f}"


def _format_price_psych(usd_price: float, currency: str, fx_rate: float = 83.0) -> str:
    if currency == "INR (₹)":
        inr_raw = usd_price * fx_rate
        inr_99 = max(99, int(round(inr_raw / 100.0)) * 100 - 1)
        return f"₹{inr_99:,}"
    return f"${usd_price:,.2f}"


@st.cache_data(show_spinner=False)
def _load_snapshot_and_panel():
    snap_path = Path("assets/readout_snapshot.json")
    snapshot = json.loads(snap_path.read_text(encoding="utf-8")) if snap_path.exists() else None
    sku_df, panel_df, source = load_or_generate_panel()
    model = fit_panel_elasticity(panel_df)
    return snapshot, sku_df, panel_df, model, source


def main() -> None:
    st.title("Dynamic Markdown & Terminal-Inventory Price Optimization Engine")
    st.caption(
        "Time-Decaying Panel Elasticity (statsmodels) + Constrained Nonlinear SLSQP Optimization "
        "with 4-Rung Business Markdown Ladders & Psychological Price Endings"
    )

    snapshot, sku_df, panel_df, model, source = _load_snapshot_and_panel()

    with st.sidebar:
        st.header("Simulator Controls")
        currency = st.radio("Display Currency", ["USD ($)", "INR (₹)"], horizontal=True)
        fx_rate = 83.0
        selected_cohort = st.selectbox("Seasonal Cohort", list(COHORTS), index=0)

        spec = COHORT_SPECS[selected_cohort]
        c_est = model.cohort_params[selected_cohort]

        st.subheader("Custom SKU Parameters")
        p0_default = round((spec["p0_low"] + spec["p0_high"]) / 2.0) - 0.01
        p0 = st.slider("Full MSRP (P0, USD)", 19.99, 299.99, float(p0_default), step=1.0)
        cost_pct = st.slider("Unit Landed Cost (% of P0)", 25, 60, 40, step=1)
        unit_cost = round(p0 * (cost_pct / 100.0), 2)
        salvage_pct = st.slider("Week-12 Salvage Value (% of Cost)", 10, 40, 25, step=1)
        salvage_value = round(unit_cost * (salvage_pct / 100.0), 2)

        base_demand = st.slider("Week-1 Base Demand at P0 (units/wk)", 8.0, 80.0, 24.0, step=1.0)
        beta_price = st.slider(
            "Price Elasticity (Beta_Price)",
            -3.0,
            -1.05,
            float(round(c_est["beta_price"], 2)),
            step=0.05,
        )
        beta_week = st.slider(
            "Weekly Seasonal Decay (Beta_Week)",
            -0.25,
            -0.02,
            float(round(c_est["beta_week"], 3)),
            step=0.005,
        )

        weeks_arr = np.arange(12, dtype=float)
        full_price_cum = float(np.sum(base_demand * np.exp(beta_week * weeks_arr)))
        default_i0 = int(round(full_price_cum * 1.75))
        i0 = st.slider(
            "Initial On-Hand Inventory (I0 units)",
            max(40, int(full_price_cum * 0.8)),
            max(120, int(full_price_cum * 2.8)),
            default_i0,
            step=5,
        )
        clearance_wk = st.slider("Wait-Until-Clearance Trigger Week", 6, 11, 9, step=1)

    tab_sim, tab_port, tab_charts = st.tabs(
        ["Prescriptive SKU Simulator", "500-SKU Portfolio Benchmark", "Diagnostic Charts"]
    )

    with tab_sim:
        alpha = float(np.log(base_demand))
        opt = optimize_sku_markdown(
            sku_id="CUSTOM_SIM_SKU",
            cohort=selected_cohort,
            p0=p0,
            unit_cost=unit_cost,
            salvage_value=salvage_value,
            i0=float(i0),
            alpha=alpha,
            beta_price=beta_price,
            beta_week=beta_week,
            n_weeks=12,
        )

        wait_prices = np.array(
            [
                opt.ladder_prices[0] if (w + 1) < clearance_wk else round(max(salvage_value * 1.05, int(round(p0 * 0.50)) - 0.01), 2)
                for w in range(12)
            ],
            dtype=float,
        )
        sim_slsqp = _simulate_sku_policy(
            opt.ladder_prices, alpha, beta_price, beta_week, p0, unit_cost, salvage_value, float(i0)
        )
        sim_wait = _simulate_sku_policy(
            wait_prices, alpha, beta_price, beta_week, p0, unit_cost, salvage_value, float(i0)
        )

        m_lift = sim_slsqp["gross_margin"] - sim_wait["gross_margin"]
        m_lift_pct = (m_lift / abs(sim_wait["gross_margin"])) * 100.0 if sim_wait["gross_margin"] != 0 else 0.0
        st_lift = sim_slsqp["sell_through_pct"] - sim_wait["sell_through_pct"]
        waste_red = sim_wait["terminal_salvage_units"] - sim_slsqp["terminal_salvage_units"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "SLSQP Gross Margin",
            _format_currency(sim_slsqp["gross_margin"], currency, fx_rate),
            delta=f"{_format_currency(m_lift, currency, fx_rate)} ({m_lift_pct:+.1f}% vs Wait)",
        )
        k2.metric(
            "Sell-Through Rate",
            f"{sim_slsqp['sell_through_pct']:.1f}%",
            delta=f"{st_lift:+.1f} pp vs {sim_wait['sell_through_pct']:.1f}%",
        )
        k3.metric(
            "Terminal Salvage Units",
            f"{sim_slsqp['terminal_salvage_units']:.1f} units",
            delta=f"{-waste_red:+.1f} units vs Wait",
            delta_color="inverse",
        )
        k4.metric(
            "SLSQP Convergence",
            "Optimal" if opt.slsqp_success else f"Status {opt.slsqp_status}",
            delta=f"Cap Sum(q)={opt.expected_demand_ladder.sum():.1f}/{i0}",
        )

        sched_rows = []
        for t in range(12):
            rung_lbl, disc = MARKDOWN_RUNGS[int(opt.ladder_rungs[t])]
            sched_rows.append(
                {
                    "Week": t + 1,
                    "Shelf-Life Left": 12 - t,
                    "Continuous SLSQP": _format_currency(float(opt.continuous_prices[t]), currency, fx_rate),
                    "4-Rung Ladder Price": _format_price_psych(float(opt.ladder_prices[t]), currency, fx_rate),
                    "Markdown Tier": rung_lbl,
                    "Wait-Until-Clearance": _format_price_psych(float(wait_prices[t]), currency, fx_rate),
                    "SLSQP Units Sold": round(float(sim_slsqp["sold_per_week"][t]), 1),
                    "Wait Units Sold": round(float(sim_wait["sold_per_week"][t]), 1),
                    "SLSQP Rem Inv": round(float(sim_slsqp["inv_remaining"][t]), 1),
                    "Wait Rem Inv": round(float(sim_wait["inv_remaining"][t]), 1),
                }
            )
        st.dataframe(pd.DataFrame(sched_rows), use_container_width=True, hide_index=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.2), dpi=150)
        wks = np.arange(1, 13)
        ax1.plot(wks, opt.continuous_prices, "--", color="#64748B", label="Continuous SLSQP")
        ax1.step(wks, opt.ladder_prices, where="mid", marker="s", linewidth=2.3, color="#1D4ED8", label="SLSQP 4-Rung Ladder (.99)")
        ax1.step(wks, wait_prices, where="mid", linestyle=":", linewidth=2.0, color="#DC2626", label=f"Wait-Until-Clearance (Wk {clearance_wk})")
        ax1.axhline(salvage_value, color="#94A3B8", linestyle="-.", linewidth=1.1, label="Salvage Floor")
        ax1.set_xticks(wks)
        ax1.set_xlabel("Selling Week")
        ax1.set_ylabel("Price ($ USD)")
        ax1.set_title("Optimal Markdown Schedule vs Baseline")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(fontsize=8.2)

        ax2.plot(wks, sim_slsqp["inv_remaining"], marker="s", linewidth=2.3, color="#0D9488", label="SLSQP Remaining Inv")
        ax2.plot(wks, sim_wait["inv_remaining"], marker="o", linestyle="--", linewidth=2.0, color="#DC2626", label="Wait Remaining Inv")
        ax2.set_xticks(wks)
        ax2.set_xlabel("Selling Week")
        ax2.set_ylabel("Remaining Inventory (Units)")
        ax2.set_title("Inventory Burn-Down Trajectory")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8.5)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab_port:
        if snapshot is None:
            st.warning("Run `python -m markdownkit.pipeline` to populate `assets/readout_snapshot.json`.")
        else:
            bm = snapshot["policy_benchmark"]
            el = snapshot["elasticity_panel_regression"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Portfolio Gross Margin Lift",
                f"+{bm['margin_lift_pct']:.2f}%",
                delta=_format_currency(bm["margin_lift_usd"], currency, fx_rate),
            )
            c2.metric(
                "SLSQP Sell-Through %",
                f"{bm['slsqp_sell_through_pct']:.2f}%",
                delta=f"+{bm['sell_through_lift_pp']:.2f} pp vs Wait ({bm['wait_sell_through_pct']:.2f}%)",
            )
            c3.metric(
                "Salvage Waste Reduction",
                f"-{bm['salvage_waste_reduction_pct']:.2f}%",
                delta=f"-{bm['salvage_waste_reduction_units']:,.0f} salvaged units",
            )
            c4.metric(
                "Pooled Elasticity (Beta_Price)",
                f"{el['pooled_beta_price']:.3f}",
                delta=f"Decay Beta_Week={el['pooled_beta_week']:.3f} | R2={el['pooled_r2']:.3f}",
            )

            st.subheader("Cohort-Level Performance Breakdown")
            cohort_df = pd.DataFrame.from_dict(bm["cohort_summary"], orient="index").reset_index()
            cohort_df = cohort_df.rename(columns={"index": "Cohort"})
            st.dataframe(cohort_df, use_container_width=True, hide_index=True)

            st.subheader("Panel Log-Log Elasticity & Seasonal Decay Estimates")
            el_df = pd.DataFrame.from_dict(el["cohort_params"], orient="index").reset_index()
            el_df = el_df.rename(columns={"index": "Cohort"})
            st.dataframe(el_df, use_container_width=True, hide_index=True)

    with tab_charts:
        chart_files = [
            ("Elasticity & Seasonal Decay Diagnostics", "images/elasticity_decay_diagnostics.png"),
            ("SLSQP Continuous vs 4-Rung Ladder Trajectories", "images/markdown_ladder_trajectories.png"),
            ("Portfolio Margin & Sell-Through Benchmark", "images/policy_margin_sellthrough_benchmark.png"),
            ("Ladder Adoption & Inventory Burn-Down", "images/inventory_clearance_heatmap.png"),
        ]
        for title, path in chart_files:
            if Path(path).exists():
                st.subheader(title)
                st.image(path, use_container_width=True)


if __name__ == "__main__":
    main()
