"""End-to-end pipeline for Dynamic Markdown & Terminal-Inventory Optimization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from markdownkit.charts import generate_all_charts
from markdownkit.data_loader import load_or_generate_panel
from markdownkit.elasticity import fit_panel_elasticity
from markdownkit.optimizer import optimize_portfolio
from markdownkit.policy_sim import benchmark_policies


def run_pipeline(
    raw_dir: str | Path = "data/raw",
    images_dir: str | Path = "images",
    snapshot_path: str | Path = "assets/readout_snapshot.json",
    n_skus: int = 500,
    n_weeks: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run data load/generation, panel regression, SLSQP optimization, simulation, and reporting."""
    sku_df, panel_df, data_source = load_or_generate_panel(
        raw_dir=raw_dir, n_skus=n_skus, n_weeks=n_weeks, seed=seed
    )
    elasticity_model = fit_panel_elasticity(panel_df)
    opt_results, schedule_df = optimize_portfolio(sku_df, elasticity_model, n_weeks=n_weeks)
    sku_comp_df, weekly_df, summary = benchmark_policies(opt_results, elasticity_model)

    chart_paths = generate_all_charts(
        elasticity_model=elasticity_model,
        sku_comp_df=sku_comp_df,
        weekly_df=weekly_df,
        summary=summary,
        output_dir=images_dir,
    )

    rung_distribution = (
        schedule_df.groupby(["week", "rung_label"])["sku_id"]
        .count()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )

    snapshot: Dict[str, Any] = {
        "project": "Dynamic Markdown & Terminal-Inventory Price Optimization Engine",
        "data_source": data_source,
        "panel_shape": {
            "n_skus": int(sku_df["sku_id"].nunique()),
            "n_weeks": int(n_weeks),
            "n_panel_observations": int(len(panel_df)),
            "cohorts": sorted(sku_df["cohort"].unique().tolist()),
            "mean_salvage_pct_of_cost": round(float(sku_df["salvage_pct_of_cost"].mean()) * 100.0, 2),
        },
        "elasticity_panel_regression": {
            "pooled_beta_price": elasticity_model.pooled_beta_price,
            "pooled_beta_price_se": elasticity_model.pooled_beta_price_se,
            "pooled_beta_week": elasticity_model.pooled_beta_week,
            "pooled_beta_week_se": elasticity_model.pooled_beta_week_se,
            "pooled_r2": elasticity_model.pooled_r2,
            "pooled_adj_r2": elasticity_model.pooled_adj_r2,
            "cohort_params": elasticity_model.cohort_params,
        },
        "policy_benchmark": summary,
        "weekly_rung_counts": {str(k): v for k, v in rung_distribution.items()},
        "charts": [str(p).replace("\\", "/") for p in chart_paths],
    }

    snap_file = Path(snapshot_path)
    snap_file.parent.mkdir(parents=True, exist_ok=True)
    snap_file.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return snapshot


def main() -> None:
    snapshot = run_pipeline()
    el = snapshot["elasticity_panel_regression"]
    bm = snapshot["policy_benchmark"]
    print("=== Dynamic Markdown SLSQP Pipeline Readout ===")
    print(
        f"Panel: {snapshot['panel_shape']['n_skus']} SKUs x "
        f"{snapshot['panel_shape']['n_weeks']} weeks = "
        f"{snapshot['panel_shape']['n_panel_observations']:,} observations "
        f"({snapshot['data_source']})"
    )
    print(
        f"Pooled Elasticity: beta_price={el['pooled_beta_price']:.4f} "
        f"(SE={el['pooled_beta_price_se']:.4f}), "
        f"beta_week={el['pooled_beta_week']:.4f} "
        f"(SE={el['pooled_beta_week_se']:.4f}), R2={el['pooled_r2']:.4f}"
    )
    print(
        f"SLSQP Convergence: {bm['slsqp_convergence_rate_pct']:.2f}% | "
        f"SKUs beating Wait-Until-Clearance: {bm['pct_skus_slsqp_beats_wait']:.2f}%"
    )
    print(
        f"Gross Margin: SLSQP ${bm['slsqp_gross_margin_usd']:,.2f} vs "
        f"Wait ${bm['wait_gross_margin_usd']:,.2f} | "
        f"Lift: +${bm['margin_lift_usd']:,.2f} (+{bm['margin_lift_pct']:.2f}%)"
    )
    print(
        f"Revenue: SLSQP ${bm['slsqp_revenue_usd']:,.2f} vs "
        f"Wait ${bm['wait_revenue_usd']:,.2f} | "
        f"Lift: +${bm['revenue_lift_usd']:,.2f} (+{bm['revenue_lift_pct']:.2f}%)"
    )
    print(
        f"Sell-Through: SLSQP {bm['slsqp_sell_through_pct']:.2f}% vs "
        f"Wait {bm['wait_sell_through_pct']:.2f}% "
        f"(+{bm['sell_through_lift_pp']:.2f} pp)"
    )
    print(
        f"Salvage Waste Reduction: {bm['salvage_waste_reduction_units']:,.1f} units "
        f"(-{bm['salvage_waste_reduction_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()
