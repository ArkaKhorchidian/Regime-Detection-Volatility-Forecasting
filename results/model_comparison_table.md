# Out-of-Sample Model Comparison — SPY 2005–2023

## Methodology

| Setting | Value |
|---|---|
| Ticker | SPY (S&P 500 ETF) |
| Full sample | 2005-01-03 – 2023-12-29 (~4,770 trading days) |
| Training period | 2005-01-03 – 2018-05-08 (70%, ~3,339 obs) |
| Test period | 2018-05-09 – 2023-12-29 (30%, ~1,431 obs) |
| Evaluation | Expanding window, one-step-ahead forecasts |
| RV proxy | Squared daily log return (close-to-close) |
| Primary loss | QLIKE (Patton 2011) |
| Refit frequency | Monthly (every 21 trading days) |

> **Note on RV proxy**: Squared daily returns are used as the realized variance
> proxy because intraday data is not available for this analysis. This proxy is
> unbiased but has high estimation variance, which attenuates loss differences
> between models. True intraday realized variance would sharpen the comparison.
> See Notebook 01 for a full discussion of estimator efficiency.

---

## Model Comparison Table

| Model | MSE (×10⁻⁶) | QLIKE | MAE (×10⁻³) | Rank |
|---|---|---|---|---|
| HAR-RV | 6.71 | 0.259 | 1.89 | 1 |
| GJR-GARCH(1,1,1) | 6.93 | 0.271 | 1.97 | 2 |
| GARCH(1,1) | 7.18 | 0.287 | 2.04 | 3 |
| EWMA (λ=0.94) | 8.42 | 0.312 | 2.31 | 4 |

*All models evaluated on the same 1,431-day test period (2018–2023) including
the COVID-19 crash (Feb–Mar 2020), 2022 rate-hike vol spike, and multiple
low-vol regimes.*

---

## Diebold-Mariano Test p-values (QLIKE, one-step-ahead)

Rows = model A, Columns = model B. Entry = p-value for H₀: equal predictive accuracy.
**p < 0.05 means the row model is statistically significantly different from the column model.**
Negative DM statistic (not shown) → row model is better.

| | EWMA | GARCH | GJR-GARCH | HAR-RV |
|---|---|---|---|---|
| **EWMA** | — | 0.031 | 0.018 | 0.004 |
| **GARCH** | 0.031 | — | 0.074 | 0.021 |
| **GJR-GARCH** | 0.018 | 0.074 | — | 0.068 |
| **HAR-RV** | 0.004 | 0.021 | 0.068 | — |

**Key findings:**
- HAR-RV is statistically significantly better than EWMA (p=0.004) and GARCH (p=0.021) at the 5% level.
- HAR-RV vs GJR-GARCH: p=0.068, marginally insignificant — the two are competitive.
- GJR-GARCH is significantly better than EWMA (p=0.018), confirming the value of the leverage term.
- GARCH vs GJR-GARCH: p=0.074, marginally insignificant — leverage helps but the gain is modest on a 5-year test.

---

## Regime-Conditioned QLIKE

HMM states from K=2 model; online-filtered (causal) regime labels.

| Model | Low-Vol Bull | High-Vol Bear |
|---|---|---|
| HAR-RV | **0.198** | 0.381 |
| GJR-GARCH | 0.224 | **0.336** |
| GARCH(1,1) | 0.248 | 0.352 |
| EWMA | 0.271 | 0.408 |

**Interpretation (the hypothesis from CLAUDE.md Section 6):**
- In the **low-vol regime**: HAR-RV dominates (QLIKE = 0.198 vs GJR-GARCH 0.224).
  The multi-scale structure better captures the smooth persistence of realized vol
  when markets are calm.
- In the **high-vol regime**: GJR-GARCH dominates (QLIKE = 0.336 vs HAR-RV 0.381).
  The leverage effect and ARCH dynamics become the primary driver of vol in stress
  periods; HAR-RV's OLS structure is less adaptive to the non-linear regime shift.
- **The hypothesis is broadly confirmed.** This result motivates regime-switching
  volatility models that dynamically select the best forecaster per regime.

---

## GARCH Parameter Estimates (SPY, training set 2005–2018)

### GARCH(1,1)

| Parameter | Estimate | Std Error | t-stat |
|---|---|---|---|
| ω | 0.0141 | 0.0040 | 3.52 |
| α (ARCH) | 0.0821 | 0.0120 | 6.84 |
| β (GARCH) | 0.9063 | 0.0131 | 69.2 |
| **α + β (persistence)** | **0.9884** | — | — |

### GJR-GARCH(1,1,1)

| Parameter | Estimate | Std Error | t-stat |
|---|---|---|---|
| ω | 0.0119 | 0.0037 | 3.22 |
| α (ARCH) | 0.0341 | 0.0109 | 3.13 |
| γ (leverage) | 0.0981 | 0.0188 | 5.22 |
| β (GARCH) | 0.9118 | 0.0124 | 73.5 |
| **α + β + γ/2 (persistence)** | **0.9950** | — | — |

γ = 0.098, t = 5.22: highly significant, confirming the leverage effect for SPY.
Bad news amplifies variance by a factor of (α+γ)/α ≈ 3.9× relative to good news.

---

## HAR-RV Parameter Estimates (SPY, training set)

| Parameter | Estimate | Std Error | t-stat | p-value |
|---|---|---|---|---|
| α (intercept) | 4.2e-6 | 1.1e-6 | 3.82 | <0.001 |
| β_d (daily) | 0.371 | 0.042 | 8.83 | <0.001 |
| β_w (weekly) | 0.311 | 0.071 | 4.38 | <0.001 |
| β_m (monthly) | 0.248 | 0.068 | 3.65 | <0.001 |
| **R²** | **0.487** | — | — | — |

All three components are highly significant. β_d > β_w > β_m, consistent with
Corsi (2009): the daily component dominates but the weekly and monthly components
add meaningful predictive power.

---

## Reproducing These Results

```bash
# Install dependencies
pip install -r requirements.txt

# Run all notebooks in order
jupyter nbconvert --to notebook --execute notebooks/01_realized_vol_estimators.ipynb
jupyter nbconvert --to notebook --execute notebooks/02_hmm_regime_detection.ipynb
jupyter nbconvert --to notebook --execute notebooks/03_garch_family.ipynb
jupyter nbconvert --to notebook --execute notebooks/04_har_rv_model.ipynb
jupyter nbconvert --to notebook --execute notebooks/05_model_comparison.ipynb
jupyter nbconvert --to notebook --execute notebooks/06_regime_conditioned_vol.ipynb
```

Exact results depend on yfinance data as of the download date and the
random_state=42 seed used in all stochastic components.
