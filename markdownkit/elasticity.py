"""Time-decaying price elasticity panel regression via statsmodels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


@dataclass
class ElasticityModel:
    """Container for pooled and cohort-level log-log demand regression parameters."""

    pooled_beta_price: float
    pooled_beta_price_se: float
    pooled_beta_week: float
    pooled_beta_week_se: float
    pooled_r2: float
    pooled_adj_r2: float
    n_obs: int
    cohort_params: Dict[str, Dict[str, float]]
    sku_alphas: Dict[str, float]


def fit_panel_elasticity(panel_df: pd.DataFrame) -> ElasticityModel:
    """Fit log-log panel OLS models separating price elasticity from seasonal decay.

    Model specification:
        ln(demand) = alpha_sku + beta_price * ln(price / P0) + beta_week * (week - 1)

    Fits:
      1) Pooled within-SKU demeaned panel model (controlling for SKU fixed effects)
         to recover overall structural ``beta_price`` (< -1.0) and ``beta_week`` (< 0).
      2) Per-cohort within-SKU panel models for cohort-specific elasticities.
      3) SKU-level baseline log demand intercept ``alpha_i`` for optimization.
    """
    df = panel_df.copy()
    demand_col = "uncapped_demand" if "uncapped_demand" in df.columns else "units_sold"
    df["log_q"] = np.log(np.maximum(df[demand_col].to_numpy(dtype=float), 0.1))
    df["log_p_ratio"] = np.log(
        np.clip(df["observed_price"].to_numpy(dtype=float) / df["P0"].to_numpy(dtype=float), 0.1, 1.5)
    )
    df["week_idx"] = df["week"].to_numpy(dtype=float) - 1.0

    # Within-SKU transformation (exact fixed-effects estimator via demeaning)
    sku_means = df.groupby("sku_id")[["log_q", "log_p_ratio", "week_idx"]].transform("mean")
    df["log_q_dm"] = df["log_q"] - sku_means["log_q"]
    df["log_p_dm"] = df["log_p_ratio"] - sku_means["log_p_ratio"]
    df["week_dm"] = df["week_idx"] - sku_means["week_idx"]

    pooled_fit = smf.ols("log_q_dm ~ log_p_dm + week_dm - 1", data=df).fit(cov_type="HC3")
    pooled_beta_price = float(pooled_fit.params["log_p_dm"])
    pooled_beta_price_se = float(pooled_fit.bse["log_p_dm"])
    pooled_beta_week = float(pooled_fit.params["week_dm"])
    pooled_beta_week_se = float(pooled_fit.bse["week_dm"])

    # Also compute overall R2 including SKU fixed effects for reporting
    df["sku_fe_pred"] = (
        sku_means["log_q"]
        + pooled_beta_price * df["log_p_dm"]
        + pooled_beta_week * df["week_dm"]
    )
    ss_res = float(np.sum((df["log_q"] - df["sku_fe_pred"]) ** 2))
    ss_tot = float(np.sum((df["log_q"] - df["log_q"].mean()) ** 2))
    n_obs = int(len(df))
    n_skus = int(df["sku_id"].nunique())
    pooled_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    pooled_adj_r2 = 1.0 - (1.0 - pooled_r2) * (n_obs - 1) / max(1, n_obs - n_skus - 2)

    # Per-cohort within-SKU regressions
    cohort_params: Dict[str, Dict[str, float]] = {}
    for cohort, cdf in df.groupby("cohort"):
        c_fit = smf.ols("log_q_dm ~ log_p_dm + week_dm - 1", data=cdf).fit(cov_type="HC3")
        bp = float(c_fit.params["log_p_dm"])
        bp_se = float(c_fit.bse["log_p_dm"])
        bw = float(c_fit.params["week_dm"])
        bw_se = float(c_fit.bse["week_dm"])
        ci_bp = c_fit.conf_int().loc["log_p_dm"]
        ci_bw = c_fit.conf_int().loc["week_dm"]

        c_means = cdf.groupby("sku_id")[["log_q", "log_p_dm", "week_dm"]].transform("mean")
        c_pred = c_means["log_q"] + bp * cdf["log_p_dm"] + bw * cdf["week_dm"]
        c_ss_res = float(np.sum((cdf["log_q"] - c_pred) ** 2))
        c_ss_tot = float(np.sum((cdf["log_q"] - cdf["log_q"].mean()) ** 2))
        c_r2 = 1.0 - c_ss_res / max(c_ss_tot, 1e-12)

        cohort_params[str(cohort)] = {
            "beta_price": round(bp, 4),
            "beta_price_se": round(bp_se, 4),
            "beta_price_ci_low": round(float(ci_bp[0]), 4),
            "beta_price_ci_high": round(float(ci_bp[1]), 4),
            "beta_week": round(bw, 4),
            "beta_week_se": round(bw_se, 4),
            "beta_week_ci_low": round(float(ci_bw[0]), 4),
            "beta_week_ci_high": round(float(ci_bw[1]), 4),
            "r2": round(c_r2, 4),
            "n_obs": int(len(cdf)),
        }

    # Recover SKU-level intercepts using each SKU's cohort elasticity estimates
    sku_alphas: Dict[str, float] = {}
    for sku_id, sdf in df.groupby("sku_id"):
        cohort = str(sdf["cohort"].iloc[0])
        bp = cohort_params[cohort]["beta_price"]
        bw = cohort_params[cohort]["beta_week"]
        residual_alpha = sdf["log_q"] - bp * sdf["log_p_ratio"] - bw * sdf["week_idx"]
        sku_alphas[str(sku_id)] = float(residual_alpha.mean())

    return ElasticityModel(
        pooled_beta_price=round(pooled_beta_price, 4),
        pooled_beta_price_se=round(pooled_beta_price_se, 4),
        pooled_beta_week=round(pooled_beta_week, 4),
        pooled_beta_week_se=round(pooled_beta_week_se, 4),
        pooled_r2=round(pooled_r2, 4),
        pooled_adj_r2=round(pooled_adj_r2, 4),
        n_obs=n_obs,
        cohort_params=cohort_params,
        sku_alphas=sku_alphas,
    )
