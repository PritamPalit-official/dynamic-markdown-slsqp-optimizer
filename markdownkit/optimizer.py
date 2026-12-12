"""Constrained nonlinear SLSQP markdown optimizer and ladder discretizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from markdownkit.elasticity import ElasticityModel

MARKDOWN_RUNGS: Tuple[Tuple[str, float], ...] = (
    ("Full Price", 0.00),
    ("20% Off", 0.20),
    ("35% Off", 0.35),
    ("50% Off", 0.50),
)


def apply_psychological_ending(price: float, p0: float, floor_price: float) -> float:
    """Round price to a .99 psychological ending within [floor_price, p0]."""
    min_int = int(np.ceil(floor_price + 0.01))
    max_int = max(min_int, int(round(p0)))
    target_int = int(np.clip(round(price), min_int, max_int))
    candidate = float(target_int) - 0.01
    if candidate > p0 + 1e-9:
        floor_int = max(min_int, int(np.floor(p0)))
        candidate = float(floor_int) - 0.01
    return round(max(floor_price, candidate), 2)


def get_ladder_prices(p0: float, floor_price: float) -> np.ndarray:
    """Return the 4 discrete business-rule ladder prices with .99 endings."""
    prices = [
        apply_psychological_ending(p0 * (1.0 - disc), p0, floor_price)
        for _, disc in MARKDOWN_RUNGS
    ]
    # Ensure strictly/weakly non-increasing rungs even for low-price SKUs
    for idx in range(1, len(prices)):
        if prices[idx] > prices[idx - 1]:
            prices[idx] = prices[idx - 1]
    return np.asarray(prices, dtype=float)


@dataclass
class SKUOptimizationResult:
    """Optimization output for a single seasonal SKU across all selling weeks."""

    sku_id: str
    cohort: str
    p0: float
    unit_cost: float
    salvage_value: float
    i0: float
    continuous_prices: np.ndarray
    ladder_prices: np.ndarray
    ladder_rungs: np.ndarray
    expected_demand_continuous: np.ndarray
    expected_demand_ladder: np.ndarray
    slsqp_success: bool
    slsqp_status: int
    slsqp_message: str


def _demand_vector(
    prices: np.ndarray,
    alpha: float,
    beta_price: float,
    beta_week: float,
    p0: float,
) -> np.ndarray:
    weeks = np.arange(len(prices), dtype=float)
    base_t = np.exp(alpha + beta_week * weeks)
    return base_t * np.power(np.maximum(prices, 1e-4) / p0, beta_price)


def _discretize_monotonic_with_capacity(
    continuous_prices: np.ndarray,
    ladder_prices: np.ndarray,
    alpha: float,
    beta_price: float,
    beta_week: float,
    p0: float,
    salvage_value: float,
    i0: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project continuous SLSQP prices onto monotonic 4-rung ladder honoring sum(q) <= I0."""
    n_weeks = len(continuous_prices)
    n_rungs = len(ladder_prices)

    # Dynamic programming: find non-decreasing rung sequence r_0 <= r_1 <= ... <= r_{T-1}
    # minimizing squared distance to continuous SLSQP prices.
    dp = np.full((n_weeks, n_rungs), np.inf)
    backptr = np.zeros((n_weeks, n_rungs), dtype=int)

    for r in range(n_rungs):
        dp[0, r] = (ladder_prices[r] - continuous_prices[0]) ** 2

    for t in range(1, n_weeks):
        for r in range(n_rungs):
            best_prev = int(np.argmin(dp[t - 1, : r + 1]))
            dp[t, r] = dp[t - 1, best_prev] + (ladder_prices[r] - continuous_prices[t]) ** 2
            backptr[t, r] = best_prev

    rungs = np.zeros(n_weeks, dtype=int)
    rungs[-1] = int(np.argmin(dp[-1]))
    for t in range(n_weeks - 2, -1, -1):
        rungs[t] = backptr[t + 1, rungs[t + 1]]

    # Capacity repair: if discrete .99 rounding pushed sum(q) slightly above I0,
    # step down one markdown rung (raise price) while preserving monotonicity.
    disc_prices = ladder_prices[rungs]
    q_disc = _demand_vector(disc_prices, alpha, beta_price, beta_week, p0)

    while float(np.sum(q_disc)) > float(i0) + 1e-6:
        best_t = -1
        best_score = -np.inf
        for t in range(n_weeks):
            if rungs[t] == 0:
                continue
            # Preserve monotonicity: r[t] - 1 >= r[t-1]
            if t > 0 and (rungs[t] - 1) < rungs[t - 1]:
                continue
            new_r = rungs[t] - 1
            old_p = ladder_prices[rungs[t]]
            new_p = ladder_prices[new_r]
            if new_p <= old_p:
                continue
            old_q = q_disc[t]
            new_q = float(
                np.exp(alpha + beta_week * t) * ((new_p / p0) ** beta_price)
            )
            delta_q = old_q - new_q
            if delta_q <= 1e-9:
                continue
            old_margin = (old_p - salvage_value) * old_q
            new_margin = (new_p - salvage_value) * new_q
            # Prefer moves that gain margin or lose least margin per unit saved
            score = (new_margin - old_margin) / delta_q
            if score > best_score:
                best_score = score
                best_t = t

        if best_t < 0:
            break
        rungs[best_t] -= 1
        disc_prices = ladder_prices[rungs]
        q_disc = _demand_vector(disc_prices, alpha, beta_price, beta_week, p0)

    return rungs, disc_prices


def optimize_sku_markdown(
    sku_id: str,
    cohort: str,
    p0: float,
    unit_cost: float,
    salvage_value: float,
    i0: float,
    alpha: float,
    beta_price: float,
    beta_week: float,
    n_weeks: int = 12,
) -> SKUOptimizationResult:
    """Solve constrained continuous SLSQP markdown schedule and discretize to 4 rungs."""
    p_floor = max(
        apply_psychological_ending(p0 * 0.50, p0, salvage_value * 1.05),
        round(salvage_value * 1.05, 2),
    )
    p_floor = min(p_floor, p0)

    weeks = np.arange(n_weeks, dtype=float)
    base_t = np.exp(alpha + beta_week * weeks)
    scale_obj = max(1.0, float(i0) * p0)
    scale_cap = max(1.0, float(i0))

    def neg_profit_and_grad(ratios: np.ndarray) -> Tuple[float, np.ndarray]:
        r_safe = np.maximum(ratios, 1e-4)
        p_safe = r_safe * p0
        q = base_t * np.power(r_safe, beta_price)
        profit = float(np.sum((p_safe - salvage_value) * q) + (salvage_value - unit_cost) * i0)
        d_profit_dp = q * (1.0 + beta_price * (p_safe - salvage_value) / p_safe)
        d_profit_dr = d_profit_dp * p0
        return -profit / scale_obj, -d_profit_dr / scale_obj

    # Linear monotonicity constraints in ratio space: r[t] - r[t+1] >= 0
    mono_matrix = np.zeros((n_weeks - 1, n_weeks), dtype=float)
    for idx in range(n_weeks - 1):
        mono_matrix[idx, idx] = 1.0
        mono_matrix[idx, idx + 1] = -1.0

    constraints = [
        {
            "type": "ineq",
            "fun": lambda r: mono_matrix @ r,
            "jac": lambda r: mono_matrix,
        },
        {
            "type": "ineq",
            "fun": lambda r: (float(i0) - float(np.sum(base_t * np.power(np.maximum(r, 1e-4), beta_price)))) / scale_cap,
            "jac": lambda r: (
                -beta_price
                * (base_t * np.power(np.maximum(r, 1e-4), beta_price))
                / np.maximum(r, 1e-4)
            )
            / scale_cap,
        },
    ]

    r_floor = p_floor / p0
    bounds = [(r_floor, 1.0) for _ in range(n_weeks)]

    candidates = [
        np.linspace(0.95, max(r_floor, 0.70), n_weeks),
        np.full(n_weeks, 0.99, dtype=float),
        np.full(n_weeks, 1.0, dtype=float),
    ]
    res = None
    for x0 in candidates:
        x0_clipped = np.clip(x0, r_floor, 1.0)
        if float(np.sum(base_t * np.power(x0_clipped, beta_price))) > float(i0):
            x0_clipped = np.full(n_weeks, 1.0, dtype=float)
        attempt = minimize(
            neg_profit_and_grad,
            x0=x0_clipped,
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 500, "disp": False},
        )
        res = attempt
        if attempt.success:
            break

    assert res is not None
    cont_prices = np.clip(res.x * p0, p_floor, p0)
    # Enforce exact numerical monotonicity after floating-point solver tolerances
    for t in range(1, n_weeks):
        if cont_prices[t] > cont_prices[t - 1]:
            cont_prices[t] = cont_prices[t - 1]

    ladder_catalog = get_ladder_prices(p0, p_floor)
    rungs, disc_prices = _discretize_monotonic_with_capacity(
        continuous_prices=cont_prices,
        ladder_prices=ladder_catalog,
        alpha=alpha,
        beta_price=beta_price,
        beta_week=beta_week,
        p0=p0,
        salvage_value=salvage_value,
        i0=float(i0),
    )

    q_cont = _demand_vector(cont_prices, alpha, beta_price, beta_week, p0)
    q_disc = _demand_vector(disc_prices, alpha, beta_price, beta_week, p0)

    return SKUOptimizationResult(
        sku_id=sku_id,
        cohort=cohort,
        p0=p0,
        unit_cost=unit_cost,
        salvage_value=salvage_value,
        i0=float(i0),
        continuous_prices=np.round(cont_prices, 2),
        ladder_prices=disc_prices,
        ladder_rungs=rungs,
        expected_demand_continuous=np.round(q_cont, 4),
        expected_demand_ladder=np.round(q_disc, 4),
        slsqp_success=bool(res.success),
        slsqp_status=int(res.status),
        slsqp_message=str(res.message),
    )


def optimize_portfolio(
    sku_df: pd.DataFrame,
    elasticity_model: ElasticityModel,
    n_weeks: int = 12,
) -> Tuple[List[SKUOptimizationResult], pd.DataFrame]:
    """Optimize markdown schedules for every SKU in ``sku_df``."""
    results: List[SKUOptimizationResult] = []
    schedule_rows = []

    for row in sku_df.itertuples(index=False):
        sku_id = str(row.sku_id)
        cohort = str(row.cohort)
        c_params = elasticity_model.cohort_params[cohort]
        alpha = elasticity_model.sku_alphas[sku_id]

        opt_res = optimize_sku_markdown(
            sku_id=sku_id,
            cohort=cohort,
            p0=float(row.P0),
            unit_cost=float(row.unit_cost),
            salvage_value=float(row.salvage_value),
            i0=float(row.I0),
            alpha=alpha,
            beta_price=float(c_params["beta_price"]),
            beta_week=float(c_params["beta_week"]),
            n_weeks=n_weeks,
        )
        results.append(opt_res)

        for t in range(n_weeks):
            rung = int(opt_res.ladder_rungs[t])
            label, disc_pct = MARKDOWN_RUNGS[rung]
            schedule_rows.append(
                {
                    "sku_id": sku_id,
                    "cohort": cohort,
                    "week": t + 1,
                    "P0": opt_res.p0,
                    "unit_cost": opt_res.unit_cost,
                    "salvage_value": opt_res.salvage_value,
                    "I0": opt_res.i0,
                    "continuous_price": float(opt_res.continuous_prices[t]),
                    "ladder_price": float(opt_res.ladder_prices[t]),
                    "rung_index": rung,
                    "rung_label": label,
                    "nominal_discount_pct": disc_pct,
                    "expected_demand_cont": float(opt_res.expected_demand_continuous[t]),
                    "expected_demand_ladder": float(opt_res.expected_demand_ladder[t]),
                }
            )

    schedule_df = pd.DataFrame(schedule_rows)
    return results, schedule_df
