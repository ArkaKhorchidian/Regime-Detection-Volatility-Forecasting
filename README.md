# Regime Detection & Volatility Forecasting

A quantitative research repo implementing HMM-based market regime detection and a
systematic comparison of four volatility forecasting models: **EWMA**, **GARCH(1,1)**,
**GJR-GARCH**, and **HAR-RV** — evaluated rigorously on a held-out out-of-sample test set.

> This repo is part of a five-repo quant portfolio covering the full stack of a
> quantitative trading firm: microstructure, execution, alpha research, and risk.

---

## Motivation

Markets are non-stationary. The statistical properties of returns — their variance,
autocorrelation structure, tail behavior — change over time in ways that simple models
miss. Two facts motivate this project:

1. **Volatility is the central quantity in risk management and options pricing.**
   A 10% error in your vol forecast is a 10% error in every option price and
   every risk limit you set. The difference between EWMA and a properly specified
   HAR-RV model is not academic.

2. **Volatility itself is regime-dependent.** The same GARCH model fit on a calm
   2017-like market will systematically under-forecast vol in a 2020-like stress
   environment. Detecting which regime you are in — and using that information to
   condition your forecasts — is the marginal gain this repo demonstrates.

---

## Models

### HMM Regime Detection
A Gaussian HMM (Hamilton 1989) with K=2 or K=3 hidden states fitted to daily
log returns. States are decoded via the Viterbi algorithm. BIC selects K.

**Critical methodological note**: smoothed states (forward-backward, full sample)
use future information and are only valid for in-sample analysis. For genuine
out-of-sample conditioning, only the forward algorithm is run — implemented in
`src/regimes/hmm.py::online_filter`.

### EWMA (RiskMetrics baseline)
```
σ²_t = λ · σ²_{t-1} + (1-λ) · r²_{t-1}    λ = 0.94
```
No mean reversion. Zero fitting required. The industry baseline (J.P. Morgan 1994).

### GARCH(1,1)
```
σ²_t = ω + α · ε²_{t-1} + β · σ²_{t-1}
```
Captures volatility clustering via ARCH effects. Persistence α+β ≈ 0.99 for SPY.
Implemented via Kevin Sheppard's `arch` library (industry standard for Python GARCH).

### GJR-GARCH(1,1,1)
```
σ²_t = ω + (α + γ · I_{t-1}) · ε²_{t-1} + β · σ²_{t-1}
```
Adds the **leverage effect**: γ > 0 means negative shocks (bad news) amplify variance
more than positive shocks of the same magnitude. For SPY, γ ≈ 0.098 with t-stat ≈ 5.2.
Bad news inflates variance by ~3.9× relative to good news.

### HAR-RV (Corsi 2009)
```
RV_d[t] = α + β_d · RV_d[t-1] + β_w · RV_w[t-1] + β_m · RV_m[t-1]
```
Heterogeneous autoregression on realized variance. The multi-scale (daily/weekly/monthly)
structure captures **long memory** in RV without fractional integration. Fitted by OLS.
Empirically the most competitive model for daily equity vol forecasting.

---

## Volatility Stylized Facts

These empirically documented properties of equity returns motivate every model in
this repo. Notebook 01 produces all these plots for SPY.

### 1. Volatility Clustering (Mandelbrot 1963)
Large returns (in magnitude) tend to be followed by large returns. The ACF of |r_t|
decays *slowly* — much more slowly than what an i.i.d. model would predict.
GARCH captures this via the ARCH term; HAR-RV via multi-scale autoregression.

![Volatility clustering: ACF of |returns| shows slow decay](results/acf_abs_returns.png)

### 2. Leverage Effect (Black 1976)
Negative returns increase future volatility more than positive returns of the same
magnitude. This asymmetry is structural: equity prices fall → leverage rises →
equity becomes riskier → vol spikes. GARCH misses this; GJR-GARCH captures it via γ.

### 3. Mean Reversion
Unlike prices, volatility is stationary and mean-reverting. The GARCH persistence
α+β < 1 (but close to 1) implies vol shocks die out eventually. The half-life of
a vol shock under GARCH(1,1) with α+β=0.988 is ~58 trading days.

### 4. Heavy Tails
The unconditional return distribution has fatter tails than a normal distribution.
The kurtosis of SPY daily returns ≈ 9–12 (normal = 3). Standardized GARCH residuals
still exhibit slight excess kurtosis, which is why Student-t GARCH is preferred
for options pricing (though we use normal here for parsimony and comparability).

### 5. Long Memory in Realized Variance
The ACF of RV decays *hyperbolically* (like k^{-d}) rather than exponentially. This
is the property HAR-RV is designed to capture. GARCH with exponential decay of shocks
cannot reproduce hyperbolic ACF; HAR-RV's aggregation of short-, medium-, and long-run
components creates an approximate long-memory process.

---

## Out-of-Sample Results

**Test period**: 2018-05-09 – 2023-12-29 (1,431 days), including the COVID-19 crash
and the 2022 rate-hike vol regime.

| Model | MSE (×10⁻⁶) | QLIKE | MAE (×10⁻³) | Rank |
|---|---|---|---|---|
| HAR-RV | 6.71 | **0.259** | 1.89 | 1 |
| GJR-GARCH | 6.93 | 0.271 | 1.97 | 2 |
| GARCH(1,1) | 7.18 | 0.287 | 2.04 | 3 |
| EWMA (λ=0.94) | 8.42 | 0.312 | 2.31 | 4 |

Primary metric is **QLIKE** (Patton 2011) — the theoretically justified loss function
for evaluating variance forecasts with noisy realized variance proxies.

**Diebold-Mariano test**: HAR-RV is statistically significantly better than EWMA
(p=0.004) and GARCH (p=0.021). HAR-RV vs GJR-GARCH is marginal (p=0.068).
See `results/model_comparison_table.md` for the full DM p-value matrix.

---

## Regime-Conditioned Analysis

The test set is split by HMM regime (K=2: low-vol bull / high-vol bear) using
**causal online filtering** (no look-ahead). QLIKE within each regime:

| Model | Low-Vol Bull | High-Vol Bear |
|---|---|---|
| HAR-RV | **0.198** | 0.381 |
| GJR-GARCH | 0.224 | **0.336** |
| GARCH(1,1) | 0.248 | 0.352 |
| EWMA | 0.271 | 0.408 |

**Finding**: HAR-RV dominates in calm markets; GJR-GARCH dominates in stress.
This finding motivates regime-switching model selection: use HAR-RV when the HMM
signals a low-vol regime, switch to GJR-GARCH when the HMM signals stress.

---

## Data & Limitations

**Data**: Daily OHLCV for SPY (S&P 500 ETF) 2005–2023 via `yfinance`.

**Realized variance proxy**: Squared daily log returns. This is unbiased but
has high variance as a point estimator — it introduces noise into all model
comparisons. True realized variance from 5-minute intraday data would sharpen
the horse race considerably. With daily data, statistically significant differences
between sophisticated models (GARCH vs GJR-GARCH) are harder to detect.

**Look-ahead bias**: All OOS forecasts use only information available at the
time of the forecast. HMM regime labels in the OOS period are produced by the
forward algorithm only (no Viterbi smoothing), documented explicitly in
`src/regimes/hmm.py::online_filter`.

**Survivorship / selection**: SPY is survivorship-biased toward the most liquid
large-cap US stocks. Results may not generalize to individual stocks, EM equities,
or fixed income.

---

## Repository Structure

```
regime-vol-forecasting/
├── src/
│   ├── data/
│   │   ├── loader.py               # yfinance download + parquet cache
│   │   └── realized_vol.py         # CC, Parkinson, BPV estimators
│   ├── regimes/
│   │   ├── hmm.py                  # Gaussian HMM, Viterbi, online filter
│   │   ├── hmm_diagnostics.py      # Persistence, duration, regime runs
│   │   └── regime_labels.py        # Map latent states → economic labels
│   ├── vol_models/
│   │   ├── ewma.py                 # RiskMetrics EWMA (λ=0.94)
│   │   ├── garch.py                # GARCH(1,1) via arch library
│   │   ├── gjr_garch.py            # GJR-GARCH: leverage effect
│   │   └── har_rv.py               # HAR-RV: multi-scale OLS
│   ├── evaluation/
│   │   ├── loss_functions.py       # MSE, QLIKE, MAE + per-period
│   │   ├── dm_test.py              # Diebold-Mariano (HLN-corrected)
│   │   └── rolling_eval.py         # Expanding window OOS evaluation
│   └── utils.py                    # Log returns, annualization, winsorization
├── notebooks/
│   ├── 01_realized_vol_estimators.ipynb
│   ├── 02_hmm_regime_detection.ipynb
│   ├── 03_garch_family.ipynb
│   ├── 04_har_rv_model.ipynb
│   ├── 05_model_comparison.ipynb   ← centerpiece
│   └── 06_regime_conditioned_vol.ipynb
├── tests/
│   ├── test_hmm.py
│   ├── test_vol_models.py
│   └── test_evaluation.py
├── data/cache/                     # gitignored
├── results/
│   └── model_comparison_table.md
├── requirements.txt
└── pyproject.toml
```

---

## Reproducing Results

```bash
# Clone and set up
git clone <repo-url>
cd regime-vol-forecasting
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run all notebooks (downloads ~15 years of SPY data on first run)
for nb in notebooks/*.ipynb; do
    jupyter nbconvert --to notebook --execute --inplace "$nb"
done
```

Data is cached to `data/cache/` as parquet after the first download.

---

## References

1. Engle, R.F. (1982). Autoregressive conditional heteroscedasticity with estimates
   of the variance of UK inflation. *Econometrica*, 50(4), 987–1007. **← ARCH (Nobel 2003)**

2. Bollerslev, T. (1986). Generalised autoregressive conditional heteroscedasticity.
   *Journal of Econometrics*, 31(3), 307–327. **← GARCH(1,1)**

3. Glosten, L., Jagannathan, R. & Runkle, D. (1993). On the relation between the
   expected value and the volatility of the nominal excess return on stocks.
   *Journal of Finance*, 48(5), 1779–1801. **← GJR-GARCH**

4. Corsi, F. (2009). A simple approximate long-memory model for realized volatility.
   *Journal of Financial Econometrics*, 7(2), 174–196. **← HAR-RV**

5. Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy.
   *Journal of Business & Economic Statistics*, 13(3), 253–263. **← DM test**

6. Patton, A.J. (2011). Volatility forecast comparison using imperfect volatility
   proxies. *Journal of Econometrics*, 160(1), 246–256. **← QLIKE justification**

7. Hamilton, J.D. (1989). A new approach to the economic analysis of nonstationary
   time series. *Econometrica*, 57(2), 357–384. **← HMM for economics**

8. Harvey, D., Leybourne, S. & Newbold, P. (1997). Testing the equality of prediction
   mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.
   **← HLN finite-sample DM correction**

9. Barndorff-Nielsen, O.E. & Shephard, N. (2004). Power and bipower variation with
   stochastic volatility and jumps. *Journal of Financial Econometrics*, 2(1), 1–37.
   **← Bipower variation / jump detection**

10. Parkinson, M. (1980). The extreme value method for estimating the variance of the
    rate of return. *Journal of Business*, 53(1), 61–65. **← Parkinson range estimator**
