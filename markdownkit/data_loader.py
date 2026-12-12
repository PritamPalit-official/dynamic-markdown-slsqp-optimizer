"""Seasonal SKU-week panel data loader and deterministic generator."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

COHORTS = (
    "Winter_Outerwear",
    "Festive_Ethnic",
    "Athletic_Footwear",
    "Fresh_Bakery_Dry",
)

COHORT_SPECS: Dict[str, Dict[str, float]] = {
    "Winter_Outerwear": {
        "p0_low": 99.99,
        "p0_high": 249.99,
        "cost_ratio_low": 0.36,
        "cost_ratio_high": 0.44,
        "base_weekly_demand_low": 14.0,
        "base_weekly_demand_high": 32.0,
        "true_beta_price": -1.65,
        "true_beta_week": -0.105,
        "overstock_factor_low": 1.45,
        "overstock_factor_high": 1.95,
    },
    "Festive_Ethnic": {
        "p0_low": 79.99,
        "p0_high": 189.99,
        "cost_ratio_low": 0.34,
        "cost_ratio_high": 0.42,
        "base_weekly_demand_low": 16.0,
        "base_weekly_demand_high": 36.0,
        "true_beta_price": -1.85,
        "true_beta_week": -0.135,
        "overstock_factor_low": 1.50,
        "overstock_factor_high": 2.05,
    },
    "Athletic_Footwear": {
        "p0_low": 69.99,
        "p0_high": 169.99,
        "cost_ratio_low": 0.38,
        "cost_ratio_high": 0.45,
        "base_weekly_demand_low": 18.0,
        "base_weekly_demand_high": 40.0,
        "true_beta_price": -1.50,
        "true_beta_week": -0.075,
        "overstock_factor_low": 1.40,
        "overstock_factor_high": 1.85,
    },
    "Fresh_Bakery_Dry": {
        "p0_low": 19.99,
        "p0_high": 54.99,
        "cost_ratio_low": 0.35,
        "cost_ratio_high": 0.43,
        "base_weekly_demand_low": 25.0,
        "base_weekly_demand_high": 55.0,
        "true_beta_price": -2.10,
        "true_beta_week": -0.165,
        "overstock_factor_low": 1.55,
        "overstock_factor_high": 2.15,
    },
}

REQUIRED_COLUMNS = {
    "sku_id",
    "cohort",
    "week",
    "remaining_shelf_life",
    "I0",
    "unit_cost",
    "P0",
    "salvage_value",
    "observed_price",
    "units_sold",
}


def _round_99(value: float) -> float:
    """Round a scalar price to end in .99 while staying >= 1.99."""
    rounded = max(2, int(round(value)))
    return float(rounded) - 0.01


def generate_seasonal_panel(
    n_skus: int = 500,
    n_weeks: int = 12,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically generate a seasonal SKU-week panel dataset.

    Generates ``n_skus`` SKUs evenly distributed across 4 seasonal cohorts over
    ``n_weeks`` selling periods (default: 500 x 12 = 6,000 panel observations).
    """
    rng = np.random.default_rng(seed)
    skus_per_cohort = n_skus // len(COHORTS)
    remainder = n_skus % len(COHORTS)

    sku_rows = []
    panel_rows = []

    sku_counter = 1
    for idx, cohort in enumerate(COHORTS):
        spec = COHORT_SPECS[cohort]
        count = skus_per_cohort + (1 if idx < remainder else 0)
        for _ in range(count):
            sku_id = f"SKU_{sku_counter:04d}"
            sku_counter += 1

            p0 = _round_99(rng.uniform(spec["p0_low"], spec["p0_high"]))
            cost_ratio = rng.uniform(spec["cost_ratio_low"], spec["cost_ratio_high"])
            unit_cost = round(p0 * cost_ratio, 2)
            salvage_value = round(unit_cost * rng.uniform(0.24, 0.26), 2)

            base_weekly_demand = rng.uniform(
                spec["base_weekly_demand_low"], spec["base_weekly_demand_high"]
            )
            alpha_true = float(np.log(base_weekly_demand))

            # Expected 12-week cumulative demand at full price P0 under seasonal decay
            weeks_arr = np.arange(1, n_weeks + 1, dtype=float)
            full_price_cum_demand = float(
                np.sum(
                    np.exp(alpha_true + spec["true_beta_week"] * (weeks_arr - 1.0))
                )
            )
            overstock_factor = rng.uniform(
                spec["overstock_factor_low"], spec["overstock_factor_high"]
            )
            i0 = int(max(30, round(full_price_cum_demand * overstock_factor)))

            sku_rows.append(
                {
                    "sku_id": sku_id,
                    "cohort": cohort,
                    "I0": i0,
                    "unit_cost": unit_cost,
                    "P0": p0,
                    "salvage_value": salvage_value,
                    "salvage_pct_of_cost": round(salvage_value / unit_cost, 4),
                    "base_weekly_demand": round(base_weekly_demand, 2),
                    "alpha_true": round(alpha_true, 4),
                    "true_beta_price": spec["true_beta_price"],
                    "true_beta_week": spec["true_beta_week"],
                }
            )

            # Historical randomized markdown schedule to identify price vs week effects
            hist_discounts = rng.choice(
                [0.0, 0.10, 0.20, 0.35, 0.50],
                size=n_weeks,
                p=[0.35, 0.20, 0.20, 0.15, 0.10],
            )
            remaining_inv = float(i0)
            for week_idx, disc in enumerate(hist_discounts, start=1):
                obs_price = _round_99(p0 * (1.0 - disc))
                price_ratio = obs_price / p0
                noise = rng.normal(0.0, 0.08)
                log_q = (
                    alpha_true
                    + spec["true_beta_price"] * np.log(price_ratio)
                    + spec["true_beta_week"] * (week_idx - 1.0)
                    + noise
                )
                uncapped_demand = float(np.exp(log_q))
                sold = min(remaining_inv, max(0.5, uncapped_demand))
                remaining_inv = max(0.0, remaining_inv - sold)

                panel_rows.append(
                    {
                        "sku_id": sku_id,
                        "cohort": cohort,
                        "week": week_idx,
                        "remaining_shelf_life": n_weeks + 1 - week_idx,
                        "I0": i0,
                        "unit_cost": unit_cost,
                        "P0": p0,
                        "salvage_value": salvage_value,
                        "observed_price": obs_price,
                        "price_ratio": round(price_ratio, 4),
                        "discount_pct": round(1.0 - price_ratio, 4),
                        "uncapped_demand": round(uncapped_demand, 3),
                        "units_sold": round(sold, 3),
                    }
                )

    sku_df = pd.DataFrame(sku_rows)
    panel_df = pd.DataFrame(panel_rows)
    return sku_df, panel_df


def load_or_generate_panel(
    raw_dir: str | Path = "data/raw",
    n_skus: int = 500,
    n_weeks: int = 12,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Auto-load seasonal panel CSVs from ``raw_dir`` if present, else generate.

    Returns ``(sku_df, panel_df, source_label)``.
    """
    raw_path = Path(raw_dir)
    if raw_path.exists():
        csv_files = sorted(raw_path.glob("*.csv"))
        for csv_file in csv_files:
            candidate = pd.read_csv(csv_file)
            if REQUIRED_COLUMNS.issubset(candidate.columns):
                if "price_ratio" not in candidate.columns:
                    candidate["price_ratio"] = (
                        candidate["observed_price"] / candidate["P0"]
                    )
                if "uncapped_demand" not in candidate.columns:
                    candidate["uncapped_demand"] = candidate["units_sold"]
                sku_df = (
                    candidate[
                        [
                            "sku_id",
                            "cohort",
                            "I0",
                            "unit_cost",
                            "P0",
                            "salvage_value",
                        ]
                    ]
                    .drop_duplicates(subset=["sku_id"])
                    .reset_index(drop=True)
                )
                sku_df["salvage_pct_of_cost"] = (
                    sku_df["salvage_value"] / sku_df["unit_cost"]
                ).round(4)
                return sku_df, candidate, f"csv:{csv_file.name}"

    sku_df, panel_df = generate_seasonal_panel(
        n_skus=n_skus, n_weeks=n_weeks, seed=seed
    )
    return sku_df, panel_df, f"synthetic_seed_{seed}"
