# Dynamic Markdown & Terminal-Inventory Price Optimization Engine

[![CI](https://github.com/PritamPalit-official/dynamic-markdown-slsqp-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/PritamPalit-official/dynamic-markdown-slsqp-optimizer/actions/workflows/ci.yml)

**Live Streamlit App:** [https://pritampalit-official-dynamic-markdown-slsqp-optimize-app-7j03fb.streamlit.app/](https://pritampalit-official-dynamic-markdown-slsqp-optimize-app-7j03fb.streamlit.app/)

Constrained nonlinear markdown optimization engine for seasonal apparel and perishable retail inventory. Combines **time-decaying log-log panel elasticity estimation (`statsmodels`)** with **sequential least squares programming (`scipy.optimize.minimize`, `method='SLSQP'`)** and **4-rung business-rule ladder discretization** (`Full Price -> 20% Off -> 35% Off -> 50% Off`) with `.99` / `₹_99` psychological endings and terminal salvage floor constraints.

---

## Executive Readout (`assets/readout_snapshot.json`)

Evaluated across **500 seasonal SKUs × 12 weekly selling periods (`6,000` panel observations)** spanning `Winter_Outerwear`, `Festive_Ethnic`, `Athletic_Footwear`, and `Fresh_Bakery_Dry` (`171,371` initial on-hand units, `$7,457,595.99` total landed cost, `24.98%` mean Week-12 salvage value as % of cost):

| Metric | Wait-Until-Clearance (Wk 9–12, 50% Off) | SLSQP Dynamic Markdown (4-Rung Ladder) | Verified Lift / Impact |
| --- | ---: | ---: | ---: |
| **Total Gross Margin** | `$5,092,269.00` | `$5,924,403.83` | **`+$832,134.83` (`+16.34%`)** |
| **Total Revenue** | `$12,269,847.39` | `$13,288,894.67` | **`+$1,019,047.27` (`+8.31%`)** |
| **Portfolio Sell-Through** | `84.45%` | `94.36%` | **`+9.91 pp`** |
| **Terminal Salvage Units** | `26,641.8 units` | `9,666.5 units` | **`-16,975.3 units` (`-63.72%` waste)** |
| **SLSQP Solver Convergence** | — | `100.00%` | `100.00%` of SKUs beat baseline |

---

## Panel Elasticity & Seasonal Decay (`statsmodels`)

Within-SKU fixed-effects log-log panel regression (`N = 6,000`, pooled `R² = 0.9497`, adjusted `R² = 0.9451`):

$$\ln(q_{it}) = \alpha_i + \beta_{\text{price}} \ln\!\left(\frac{p_{it}}{P_{i0}}\right) + \beta_{\text{week}} (t - 1) + \varepsilon_{it}$$

- **Pooled Intrinsic Price Elasticity (`β_price`)**: **`-1.7756`** (`SE = 0.0100`)
- **Pooled Weekly Seasonal Decay (`β_week`)**: **`-0.1202`** (`SE = 0.0007`)

| Cohort | SKUs | `β_price` (95% CI) | `β_week` (95% CI) | Within-Panel `R²` | Margin Lift | Sell-Through (SLSQP vs Wait) | Salvage Waste Reduction |
| --- | ---: | --- | --- | ---: | ---: | --- | ---: |
| `Winter_Outerwear` | 125 | `-1.6449` (`[-1.6626, -1.6271]`) | `-0.1053` (`[-0.1064, -0.1043]`) | `0.9831` | `+15.81%` (`+$265,301.50`) | `95.54%` vs `84.84%` | `-70.60%` |
| `Festive_Ethnic` | 125 | `-1.8485` (`[-1.8665, -1.8304]`) | `-0.1343` (`[-0.1354, -0.1331]`) | `0.9863` | `+19.23%` (`+$260,954.59`) | `94.31%` vs `82.94%` | `-66.63%` |
| `Athletic_Footwear` | 125 | `-1.5157` (`[-1.5334, -1.4979]`) | `-0.0749` (`[-0.0761, -0.0738]`) | `0.9769` | `+10.75%` (`+$162,483.51`) | `95.18%` vs `88.20%` | `-59.19%` |
| `Fresh_Bakery_Dry` | 125 | `-2.1064` (`[-2.1251, -2.0877]`) | `-0.1656` (`[-0.1668, -0.1645]`) | `0.9902` | `+26.29%` (`+$143,395.23`) | `92.79%` vs `81.74%` | `-60.54%` |

---

## Diagnostic & Benchmark Visuals

| Elasticity & Seasonal Decay | 4-Rung Ladder Trajectories |
| :---: | :---: |
| ![Elasticity & Seasonal Decay](images/elasticity_decay_diagnostics.png) | ![Markdown Ladder Trajectories](images/markdown_ladder_trajectories.png) |

| Policy Margin & Sell-Through Benchmark | Portfolio Ladder Adoption & Inventory Burn-Down |
| :---: | :---: |
| ![Policy Benchmark](images/policy_margin_sellthrough_benchmark.png) | ![Inventory Clearance Heatmap](images/inventory_clearance_heatmap.png) |

---

## Architecture

```text
dynamic-markdown-slsqp-optimizer/
├── markdownkit/
│   ├── __init__.py          # Package exports
│   ├── data_loader.py       # Auto-loads CSVs in data/raw/ or deterministically generates 500x12 panel (seed=42)
│   ├── elasticity.py        # Within-SKU log-log panel OLS (statsmodels) separating beta_price and beta_week
│   ├── optimizer.py         # Normalized SLSQP continuous solver + monotonic 4-rung DP discretizer (.99 endings)
│   ├── policy_sim.py        # SLSQP Dynamic Markdown vs Wait-Until-Clearance benchmark engine
│   ├── charts.py            # 4 matplotlib diagnostic/benchmark figures (text.parse_math=False)
│   └── pipeline.py          # End-to-end CLI pipeline & snapshot generator
├── app.py                   # Streamlit Prescriptive Markdown Simulator (USD $ / INR ₹)
├── assets/
│   └── readout_snapshot.json
├── images/                  # Generated diagnostic & benchmark charts
├── tests/
│   └── test_markdown_slsqp.py
├── .github/workflows/ci.yml
├── pytest.ini
└── requirements.txt
```

---

## Quickstart & Verification

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 1. Run end-to-end optimization pipeline (generates assets/readout_snapshot.json & images/)
.\.venv\Scripts\python.exe -m markdownkit.pipeline

# 2. Run pytest verification suite (7/7 tests passing)
.\.venv\Scripts\pytest.exe -v

# 3. Launch Streamlit Prescriptive Markdown Simulator
.\.venv\Scripts\streamlit.exe run app.py
```

All 7 tests in `tests/test_markdown_slsqp.py` pass (`7 passed in 4.22s`), verifying panel generation (`500 × 12 = 6,000`), CSV auto-loading, log-log elasticity recovery (`β_price < -1.0`, `β_week < 0`), SLSQP monotonic markdown ladder constraints, inventory capacity (`∑q_t <= I_0`), `.99` psychological endings, salvage floor bounds, and SLSQP outperforming the Wait-Until-Clearance baseline.
