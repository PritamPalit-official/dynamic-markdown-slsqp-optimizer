"""Pytest suite for Dynamic Markdown & Terminal-Inventory SLSQP Optimizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from markdownkit.data_loader import COHORTS, generate_seasonal_panel, load_or_generate_panel
from markdownkit.elasticity import fit_panel_elasticity
from markdownkit.optimizer import (
    MARKDOWN_RUNGS,
    apply_psychological_ending,
    optimize_portfolio,
    optimize_sku_markdown,
)
from markdownkit.pipeline import run_pipeline
from markdownkit.policy_sim import benchmark_policies


def test_panel_generation_shape_and_salvage() -> None:
    sku_df, panel_df = generate_seasonal_panel(n_skus=500, n_weeks=12, seed=42)
    assert len(sku_df) == 500
    assert len(panel_df) == 6000
    assert set(sku_df["cohort"].unique()) == set(COHORTS)
    assert panel_df["remaining_shelf_life"].min() == 1
    assert panel_df["remaining_shelf_life"].max() == 12
    mean_salvage_ratio = float((sku_df["salvage_value"] / sku_df["unit_cost"]).mean())
    assert 0.23 <= mean_salvage_ratio <= 0.27


def test_csv_autoload_from_data_raw(tmp_path: Path) -> None:
    _, panel_df = generate_seasonal_panel(n_skus=16, n_weeks=12, seed=7)
    csv_path = tmp_path / "seasonal_panel_sample.csv"
    panel_df.to_csv(csv_path, index=False)

    sku_df, loaded_panel, source = load_or_generate_panel(raw_dir=tmp_path)
    assert source == f"csv:{csv_path.name}"
    assert len(sku_df) == 16
    assert len(loaded_panel) == 16 * 12


def test_panel_log_log_elasticity_recovery() -> None:
    _, panel_df = generate_seasonal_panel(n_skus=500, n_weeks=12, seed=42)
    model = fit_panel_elasticity(panel_df)

    assert model.n_obs == 6000
    assert model.pooled_beta_price < -1.0
    assert model.pooled_beta_week < 0.0
    assert model.pooled_r2 > 0.85

    for cohort in COHORTS:
        cp = model.cohort_params[cohort]
        assert cp["beta_price"] < -1.0
        assert cp["beta_week"] < 0.0


def test_slsqp_monotonic_ladder_inventory_cap_and_psych_endings() -> None:
    sku_df, panel_df = generate_seasonal_panel(n_skus=60, n_weeks=12, seed=42)
    model = fit_panel_elasticity(panel_df)
    results, schedule_df = optimize_portfolio(sku_df, model, n_weeks=12)

    allowed_discounts = {d for _, d in MARKDOWN_RUNGS}
    assert set(schedule_df["nominal_discount_pct"].unique()).issubset(allowed_discounts)

    for res in results:
        assert res.slsqp_success
        # Continuous prices monotonic: p_1 >= p_2 >= ... >= p_12
        assert np.all(np.diff(res.continuous_prices) <= 1e-6)
        # Discretized ladder prices monotonic
        assert np.all(np.diff(res.ladder_prices) <= 1e-6)
        # Rung indices non-decreasing
        assert np.all(np.diff(res.ladder_rungs) >= 0)
        # Salvage floor constraint
        assert np.all(res.ladder_prices >= res.salvage_value)
        assert np.all(res.continuous_prices >= res.salvage_value)
        # Psychological .99 endings on every ladder price
        for price in res.ladder_prices:
            cents = int(round(float(price) * 100)) % 100
            assert cents == 99, f"Expected .99 ending, got {price}"
        # Inventory capacity constraint: sum(q_t) <= I0
        assert float(np.sum(res.expected_demand_continuous)) <= res.i0 + 1e-2
        assert float(np.sum(res.expected_demand_ladder)) <= res.i0 + 1e-4


def test_psychological_ending_respects_floor_and_ceiling() -> None:
    p = apply_psychological_ending(49.995, p0=99.99, floor_price=12.50)
    assert p == 49.99
    p_floor = apply_psychological_ending(8.20, p0=99.99, floor_price=11.10)
    assert p_floor >= 11.10
    assert int(round(p_floor * 100)) % 100 == 99


def test_slsqp_beats_wait_until_clearance_gross_margin() -> None:
    sku_df, panel_df = generate_seasonal_panel(n_skus=500, n_weeks=12, seed=42)
    model = fit_panel_elasticity(panel_df)
    results, _ = optimize_portfolio(sku_df, model, n_weeks=12)
    sku_comp_df, _, summary = benchmark_policies(results, model)

    assert summary["slsqp_gross_margin_usd"] > summary["wait_gross_margin_usd"]
    assert summary["margin_lift_usd"] > 0.0
    assert summary["margin_lift_pct"] > 5.0
    assert summary["slsqp_sell_through_pct"] > summary["wait_sell_through_pct"]
    assert summary["salvage_waste_reduction_pct"] > 10.0
    assert summary["pct_skus_slsqp_beats_wait"] > 80.0
    assert len(sku_comp_df) == 500


def test_end_to_end_pipeline_outputs(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    snap_path = tmp_path / "assets" / "readout_snapshot.json"
    snapshot = run_pipeline(
        raw_dir=tmp_path / "empty_raw",
        images_dir=images_dir,
        snapshot_path=snap_path,
        n_skus=40,
        n_weeks=12,
        seed=42,
    )
    assert snap_path.exists()
    assert len(snapshot["charts"]) == 4
    for chart in snapshot["charts"]:
        assert Path(chart).exists()
