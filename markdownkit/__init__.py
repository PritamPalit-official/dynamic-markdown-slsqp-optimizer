"""Dynamic Markdown & Terminal-Inventory Price Optimization Engine."""

from markdownkit.data_loader import COHORT_SPECS, load_or_generate_panel
from markdownkit.elasticity import ElasticityModel, fit_panel_elasticity
from markdownkit.optimizer import (
    MARKDOWN_RUNGS,
    apply_psychological_ending,
    optimize_portfolio,
    optimize_sku_markdown,
)
from markdownkit.policy_sim import benchmark_policies

__all__ = [
    "COHORT_SPECS",
    "MARKDOWN_RUNGS",
    "ElasticityModel",
    "apply_psychological_ending",
    "benchmark_policies",
    "fit_panel_elasticity",
    "load_or_generate_panel",
    "optimize_portfolio",
    "optimize_sku_markdown",
]
