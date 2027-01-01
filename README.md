"""
# DP-GCA-1: Derivative Pricing — Graded Code Activity 1

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white" />
  <img src="https://img.shields.io/badge/Derivative%20Pricing-Monte%20Carlo-blue" />
  <img src="https://img.shields.io/badge/Cholesky%20%26%20VaR-Basket%20Options-orange" />
  <img src="https://img.shields.io/badge/Quantitative%20Finance-Risk%20Modeling-success" />
</p>

---

## Executive Overview

This repository provides a production-style, fully vectorized implementation of **Derivative Pricing Graded Code Activity 1 (DP-GCA-1)**. It bridges empirical market econometrics with risk-neutral multi-asset derivative valuation and institutional market risk measurement.

### Core Competencies Demonstrated

* **Stochastic Return Dynamics:** Exact distinction between arithmetic simple returns and continuously compounded log returns, time-additivity properties, and second-order Jensen's inequality (volatility drag).
* **Empirical Econometrics & Tail Risk:** Higher-moment estimation (sample skewness, excess Fisher kurtosis), asymptotic Jarque-Bera normality testing, hypothesis testing of drift significance, and non-Gaussian tail-exceedance quantification.
* **Multivariate Dependence Modeling:** Positive-definite correlation matrix factorization via lower-triangular Cholesky decomposition `C = LL^T` with numerical reconstruction verification:

$$
\|LL^T - C\|_{\infty} \approx \epsilon_{\mathrm{mach}}
$$
* **Vectorized Monte Carlo Valuation:** Tensor-based Geometric Brownian Motion (GBM) path generation in log space eliminating Python loops, risk-neutral pricing of path-independent European basket calls and puts, and Monte Carlo standard error (MCSE) diagnostics.
* **Arbitrage Consistency & Market Risk:** Automated verification of **Basket Put-Call Parity** under the simulated risk-neutral measure and analytical covariance-based **Parametric 99% 1-Day Value at Risk (VaR)**.

---

## Architecture & Quantitative Pipeline

1. **Data Ingestion & Return Transformation:** Converts adjusted-close price series into aligned simple and log return matrices with strict handling of leading `NaN` values.
2. **Distributional Diagnostics:** Evaluates Gaussian assumptions prior to specifying parametric diffusion dynamics.
3. **Dependence Factorization:** Decomposes the empirical asset correlation matrix into its lower-triangular Cholesky root to preserve cross-asset co-movement under independent standard-normal draws.
4. **Risk-Neutral Simulation Engine:** Projects a 3D shock tensor $(n_{\text{sims}} \times (T - 1) \times n_{\text{assets}})$ across a 252-day trading year using exact discrete-time log-GBM increments.
5. **Valuation, Parity & Risk Audit:** Prices ATM basket calls and puts, checks discounted expectation convergence, audits put-call parity residuals, and quantifies portfolio tail loss via analytical variance-covariance VaR.

---

## Part 1: Simple vs. Log Returns & Volatility Drag

### Problem 1.1: Return Series & Annualized Metrics

#### Objective
Compute daily simple returns $R_t$ and logarithmic returns $r_t$ from a daily adjusted-close price series, then derive the annualized arithmetic return, annualized geometric return, volatility drag, and 21-day cumulative holding return.

#### Mathematical Definitions

Simple Return and Log Return:

$$R_t = \frac{P_t - P_{t-1}}{P_{t-1}}, \qquad r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$$

Annualized Geometric Return:

$$g = \left(\frac{P_T}{P_0}\right)^{\frac{252}{n}} - 1$$

Volatility Drag (Itô Correction / Jensen's Inequality):

$$
\text{Volatility Drag} = \bar{R}_{\text{ann}} - g \approx \frac{1}{2}\sigma_{\text{ann}}^2
$$

---

## Part 2: Return Distribution Moments & Normality Diagnostics

### Problem 2.1: Jarque-Bera Test, t-Statistic & Tail Exceedance

#### Objective
Evaluate deviations from Gaussian normality on daily log returns using sample skewness $S$, excess kurtosis $K_{\text{ex}}$, the Jarque-Bera test statistic ($JB$), a one-sample t-test against zero mean, and the 3-sigma tail-exceedance ratio.

#### Mathematical Formulas

Jarque-Bera Statistic (distributed asymptotically as $\chi^2_2$ under $H_0$ of normality):

$$JB = \frac{n}{6}\left(S^2 + \frac{K_{\text{ex}}^2}{4}\right)$$

One-Sample t-Statistic ($H_0: \mu = 0$):

$$t = \frac{\bar{r}}{s / \sqrt{n}}$$

3-Sigma Tail-Exceedance Ratio:

$$\text{Tail Ratio} = \frac{\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}\left(|r_i - \bar{r}| > 3s\right)}{0.0027}$$

#### Quantitative Interpretation
Empirical equity returns routinely exhibit **leptokurtosis** ($K_{\text{ex}} > 0$) and **negative skewness** ($S < 0$), resulting in large $JB$ statistics and tail-exceedance ratios well above $1.0$. This directly motivates why constant-volatility Gaussian models underprice deep out-of-the-money options and underestimate extreme VaR breaches.

---

## Part 3: Correlation Structure & Cholesky Shock Generation

### Problem 3.1: Lower-Triangular Cholesky Decomposition

#### Objective
Compute the sample correlation matrix $C$ of simple daily returns across a multi-asset basket, factorize $C = L L^T$ using lower-triangular Cholesky decomposition, and generate correlated standard-normal shocks $\varepsilon = Z L^T$.

#### Mathematical Formulas

Cholesky Factorization (for assets 0 and 1 with correlation $\rho = C_{0,1}$):

$$C = L L^T, \qquad L_{1,1} = \sqrt{1 - \rho^2}$$

Correlated Shock Vector and Matrix:

$$\varepsilon = L z, \qquad E = Z L^T \in \mathbb{R}^{n_{\text{sims}} \times n_{\text{assets}}}$$

Equally-Weighted Portfolio-Shock Volatility:

$$
\sigma_{\mathrm{port\_shock}} = \mathrm{std}\left(\frac{1}{n}\sum_{j=1}^{n} E_{i,j}\right)
$$

---

## Part 4: Vectorized Monte Carlo Basket Option Pricing & VaR

### Problem 4.1: Correlated GBM Simulation & Risk Metrics

#### Objective
Simulate $n_{\text{sims}} = 10{,}000$ correlated terminal price paths over $T = 252$ trading days ($T - 1 = 251$ forward increments) using vectorized GBM in log space, price the equally-weighted ATM basket call and put options ($S_0 = 100, K = 100, r = 0.001$), estimate the in-the-money probability, and compute the parametric 99% 1-day basket VaR.

#### Mathematical Formulas

Correlated GBM Log-Space Evolution (Risk-Neutral Measure $\mathbb{Q}$):

$$S_T^{(j)} = S_0 \exp\left(\sum_{t=1}^{T-1}\left[\left(r - \frac{1}{2}\sigma_j^2\right)\Delta t + \sigma_j\sqrt{\Delta t}\,\varepsilon_{t,j}\right]\right), \qquad \Delta t = \frac{1}{T}$$

Equally-Weighted Basket Terminal Value & Option Prices:

$$B_T = \frac{1}{n}\sum_{j=1}^{n} S_T^{(j)}, \qquad C_0 = e^{-r}\,\mathbb{E}^{\mathbb{Q}}[\max(B_T - K, 0)], \qquad P_0 = e^{-r}\,\mathbb{E}^{\mathbb{Q}}[\max(K - B_T, 0)]$$

Monte Carlo Standard Error (MCSE) of Option Price:

$$\text{MCSE}(C_0) = \frac{e^{-r}\,\text{std}\left(\max(B_T - K, 0)\right)}{\sqrt{n_{\text{sims}}}}$$

Basket Put-Call Parity Check:

$$C_0 - P_0 = e^{-r}\left(\mathbb{E}^{\mathbb{Q}}[B_T] - K\right)$$

Parametric 99% 1-Day Basket VaR:

$$
\text{VaR}_{\text{99th percentile}} = 2.326 \times \sqrt{w^T \Sigma_{\text{daily}} w} \times S_0, \quad w = \frac{1}{n}\mathbf{1}
$$

---

## Summary Table of Outputs & Validations

| Task ID | Output Parameter | Metric / Description | Theoretical Target / Formula |
|:---|:---|:---|:---|
| P1.1 | `ann_geom_return` | Annualized geometric return | $(P_T / P_0)^{252/n} - 1$ |
| P1.2 | `vol_drag` | Volatility drag | $\bar{R}_{\text{ann}} - g$ |
| P1.3 | `holding_21d` | 21-day cumulative holding return | $\prod_{t=1}^{21}(1 + R_t) - 1$ |
| P2.1 | `jb_stat` | Jarque-Bera statistic by hand | $\frac{n}{6}(S^2 + K_{\text{ex}}^2 / 4)$ |
| P2.2 | `t_stat` | One-sample t-statistic ($H_0: \mu = 0$) | $\bar{r} / (s / \sqrt{n})$ |
| P2.3 | `tail_ratio` | 3-sigma tail-exceedance ratio | $\text{mean}(|r - \bar{r}| > 3s) / 0.0027$ |
| P3.1 | `eps[-1]` | Correlated shock for last asset | $(L z)_{-1}$ |
| P3.2 | `L[1,1]` | Cholesky diagonal | $\sqrt{1 - \rho^2}$ |
| P3.3 | `port_shock_vol` | Equally-weighted portfolio-shock volatility | $\text{std}(\text{mean}(E, \text{axis}=1), \text{ddof}=1)$ |
| P4.1 | `itm_prob` | ATM basket call in-the-money probability | $\text{mean}(B_T > K)$ |
| P4.2 | `put_price` | Discounted ATM basket put price | $e^{-r}\,\text{mean}(\max(K - B_T, 0))$ |
| P4.3 | `var_99` | Parametric 99% 1-day basket VaR | $2.326 \times \sqrt{w^T \Sigma_{\text{daily}} w} \times S_0$ |

---

## Computational Complexity & Production Considerations

* **Vectorized Tensor Execution:** Generating $Z \in \mathbb{R}^{n_{\text{sims}} \times (T-1) \times n_{\text{assets}}}$ and applying `Z @ L.T` operates in $O(n_{\text{sims}} \cdot T \cdot n_{\text{assets}}^2)$ time inside compiled BLAS/LAPACK routines rather than slow Python loops.
* **Memory Footprint:** For $n_{\text{sims}} = 10{,}000$, $T = 252$, $n_{\text{assets}} = 5$ in `float64`, the shock tensor occupies approximately $100.4\text{ MB}$. For institutional pricing ($n_{\text{sims}} > 10^6$), chunked batching or Sobol quasi-Monte Carlo sequences are recommended.
* **Model Assumptions & Known Limitations:**
  * Constant correlation and volatility across the option life (ignores volatility smiles/skews and tail-correlation spikes during stress regimes).
  * Gaussian innovations (understates jump risk and extreme kurtosis observed in Part 2).
  * Parametric delta-normal VaR assumes linear portfolio payoffs and is not sub-additive; Expected Shortfall (CVaR) is preferred under Basel III / FRTB standards.
* **Natural Production Extensions:** Variance reduction (antithetic variates, control variates using geometric basket closed-form pricing), local/stochastic volatility (Heston), Merton jump-diffusion, and Greeks computation via pathwise/likelihood-ratio methods.
"""

import numpy as np
import pandas as pd
from scipy import stats


# ==========================================
# PART 1: SIMPLE VS. LOG RETURNS
# ==========================================

def compute_returns(prices: pd.Series) -> dict:
    """
    Computes simple and log daily returns along with annualized return metrics.

    Parameters
    ----------
    prices : pd.Series
        Daily adjusted-close price series.

    Returns
    -------
    dict
        Simple returns, log returns, annualized geometric return, and volatility drag.
    """
    simple_returns = prices.pct_change().dropna()
    log_returns = np.log(prices / prices.shift(1)).dropna()
    n = len(simple_returns)

    ann_arith_return = float(simple_returns.mean() * 252.0)
    ann_geom_return = float((prices.iloc[-1] / prices.iloc[0]) ** (252.0 / n) - 1.0)
    vol_drag = float(ann_arith_return - ann_geom_return)

    return {
        'simple_returns': simple_returns,
        'log_returns': log_returns,
        'ann_arith_return': ann_arith_return,
        'ann_geom_return': ann_geom_return,
        'vol_drag': vol_drag,
        'n': int(n)
    }


# ==========================================
# PART 2: DISTRIBUTION DIAGNOSTICS
# ==========================================

def analyze_distribution(log_returns: pd.Series) -> dict:
    """
    Computes moments, Jarque-Bera statistic, one-sample t-statistic,
    and 3-sigma tail-exceedance ratio for daily log returns.

    Parameters
    ----------
    log_returns : pd.Series
        Daily logarithmic return series.

    Returns
    -------
    dict
        Distribution moments and normality diagnostic metrics.
    """
    returns_arr = np.asarray(log_returns, dtype=float)
    n = len(returns_arr)
    mean = float(np.mean(returns_arr))
    std = float(np.std(returns_arr, ddof=1))
    skew = float(stats.skew(returns_arr, bias=False))
    kurt = float(stats.kurtosis(returns_arr, fisher=True, bias=False))

    jb_stat = float((n / 6.0) * (skew**2 + (kurt**2) / 4.0))
    t_stat = float(mean / (std / np.sqrt(n)))
    exceedance_frac = float(np.mean(np.abs(returns_arr - mean) > 3.0 * std))
    tail_ratio = float(exceedance_frac / 0.0027)

    return {
        'returns': returns_arr,
        'n': int(n),
        'mean': mean,
        'std': std,
        'skew': skew,
        'kurt': kurt,
        'jb_stat': jb_stat,
        't_stat': t_stat,
        'tail_ratio': tail_ratio
    }


# ==========================================
# PART 3: CORRELATED SHOCKS (CHOLESKY)
# ==========================================

def build_correlated_shocks(
    prices_df: pd.DataFrame,
    n_sims: int = 10000,
    seed: int = 42
) -> dict:
    """
    Correlation matrix, lower-triangular Cholesky factor, and seeded correlated shocks.

    Parameters
    ----------
    prices_df : pd.DataFrame
        Daily adjusted-close prices for the asset basket.
    n_sims : int
        Number of simulated shock draws (default = 10000).
    seed : int
        Random number generator seed (default = 42).

    Returns
    -------
    dict
        Correlation matrix, Cholesky factor L, correlated shocks, n_assets, and tickers.
    """
    returns_df = prices_df.pct_change().dropna()

    corr = returns_df.corr().to_numpy()
    L = np.linalg.cholesky(corr)
    n_assets = prices_df.shape[1]
    tickers = list(prices_df.columns)

    np.random.seed(seed)
    Z = np.random.randn(n_sims, n_assets)
    shocks = Z @ L.T

    return {
        'corr': corr,
        'L': L,
        'shocks': shocks,
        'n_assets': int(n_assets),
        'tickers': tickers
    }


# ==========================================
# PART 4: MONTE CARLO BASKET OPTION & VAR
# ==========================================

def simulate_basket_price(
    prices_df: pd.DataFrame,
    S0: float = 100.0,
    r: float = 0.001,
    T: int = 252,
    K: float = 100.0,
    n_sims: int = 10000,
    seed: int = 42
) -> dict:
    """
    Vectorized Monte Carlo correlated-GBM basket-call pricing simulation.

    Parameters
    ----------
    prices_df : pd.DataFrame
        Daily adjusted-close prices for the asset basket.
    S0 : float
        Initial price per asset (default = 100.0).
    r : float
        Risk-free rate (default = 0.001).
    T : int
        Day-count horizon in trading days (default = 252, simulating T-1 forward steps).
    K : float
        Option strike price (default = 100.0).
    n_sims : int
        Number of Monte Carlo paths (default = 10000).
    seed : int
        Random number generator seed (default = 42).

    Returns
    -------
    dict
        Terminal basket prices, call price, volatilities, correlation matrix, and metadata.
    """
    returns_df = prices_df.pct_change().dropna()
    daily_vol = returns_df.std(ddof=1).to_numpy()
    ann_vol = daily_vol * np.sqrt(252.0)
    corr = returns_df.corr().to_numpy()
    L = np.linalg.cholesky(corr)
    n_assets = prices_df.shape[1]
    dt = 1.0 / T

    np.random.seed(seed)
    Z = np.random.randn(n_sims, T - 1, n_assets)
    eps = Z @ L.T

    log_increments = (r - 0.5 * ann_vol**2) * dt + ann_vol * np.sqrt(dt) * eps
    terminal_prices = S0 * np.exp(log_increments.sum(axis=1))

    basket_terminal = terminal_prices.mean(axis=1)
    call_payoffs = np.maximum(basket_terminal - K, 0.0)
    call_price = float(np.exp(-r) * np.mean(call_payoffs))
    call_mcse = float(np.exp(-r) * np.std(call_payoffs, ddof=1) / np.sqrt(n_sims))

    return {
        'basket_terminal': basket_terminal,
        'call_price': call_price,
        'call_mcse': call_mcse,
        'daily_vol': daily_vol,
        'ann_vol': ann_vol,
        'corr': corr,
        'S0': float(S0),
        'r': float(r),
        'K': float(K),
        'n_sims': int(n_sims)
    }


def compute_basket_risk_and_put(result_p4: dict) -> dict:
    """
    Computes ITM call probability, ATM basket put price, put-call parity residual,
    and parametric 99% 1-day VaR.

    Parameters
    ----------
    result_p4 : dict
        Output dictionary from simulate_basket_price().

    Returns
    -------
    dict
        ITM probability, put price, parity residual, and parametric 99% 1-day VaR.
    """
    bt = result_p4['basket_terminal']
    K = result_p4['K']
    r = result_p4['r']
    S0 = result_p4['S0']
    call_price = result_p4['call_price']

    itm_prob = float(np.mean(bt > K))
    put_price = float(np.exp(-r) * np.mean(np.maximum(K - bt, 0.0)))
    parity_rhs = float(np.exp(-r) * (np.mean(bt) - K))
    parity_residual = float((call_price - put_price) - parity_rhs)

    w = np.ones(len(result_p4['daily_vol'])) / len(result_p4['daily_vol'])
    sigma_daily = np.outer(result_p4['daily_vol'], result_p4['daily_vol']) * result_p4['corr']
    port_daily_vol = float(np.sqrt(w @ sigma_daily @ w))
    var_99 = float(2.326 * port_daily_vol * S0)

    return {
        'itm_prob': itm_prob,
        'put_price': put_price,
        'parity_residual': parity_residual,
        'var_99': var_99
    }


# ==========================================
# EXECUTION TEST & VALIDATION RUNNER
# ==========================================

if __name__ == "__main__":
    print("Executing Derivative Pricing Graded Code Activity 1 Pipeline...\n")

    # Generate synthetic 5-asset price series for standalone validation
    rng = np.random.default_rng(42)
    n_days, n_assets = 252, 5
    tickers = [f"Asset_{i+1}" for i in range(n_assets)]
    sim_returns = rng.normal(loc=0.0003, scale=0.015, size=(n_days, n_assets))
    prices_df = pd.DataFrame(
        100.0 * np.exp(np.cumsum(sim_returns, axis=0)),
        columns=tickers
    )

    # Part 1: Returns & Volatility Drag
    res_p1 = compute_returns(prices_df[tickers[0]])
    print("--- Part 1: Simple vs. Log Returns ---")
    print(f"Annualized Arithmetic Return : {res_p1['ann_arith_return']:.4f}")
    print(f"Annualized Geometric Return  : {res_p1['ann_geom_return']:.4f}")
    print(f"Volatility Drag              : {res_p1['vol_drag']:.4f}")

    # Part 2: Distribution Diagnostics
    res_p2 = analyze_distribution(res_p1['log_returns'])
    print("\n--- Part 2: Distribution Diagnostics ---")
    print(f"Jarque-Bera Statistic        : {res_p2['jb_stat']:.4f}")
    print(f"One-Sample t-Statistic       : {res_p2['t_stat']:.4f}")
    print(f"3-Sigma Tail-Exceedance Ratio: {res_p2['tail_ratio']:.4f}")

    # Part 3: Correlated Shocks (Cholesky)
    res_p3 = build_correlated_shocks(prices_df, n_sims=10000, seed=42)
    np.random.seed(42)
    z_vec = np.random.standard_normal(res_p3['n_assets'])
    eps_last = (res_p3['L'] @ z_vec)[-1]
    chol_diag = np.sqrt(1.0 - res_p3['corr'][0, 1] ** 2)
    chol_err = np.max(np.abs(res_p3['L'] @ res_p3['L'].T - res_p3['corr']))
    port_shock_vol = np.std(res_p3['shocks'].mean(axis=1), ddof=1)
    print("\n--- Part 3: Cholesky Correlated Shocks ---")
    print(f"Correlated Shock eps[-1]     : {eps_last:.4f}")
    print(f"Cholesky Diagonal L[1,1]     : {chol_diag:.4f}")
    print(f"Max |L L^T - C| Residual     : {chol_err:.2e}")
    print(f"Portfolio-Shock Volatility   : {port_shock_vol:.4f}")

    # Part 4: Monte Carlo Basket Option & VaR
    res_p4 = simulate_basket_price(prices_df, S0=100.0, r=0.001, T=252, K=100.0, n_sims=10000, seed=42)
    risk_p4 = compute_basket_risk_and_put(res_p4)
    print("\n--- Part 4: Monte Carlo Basket Option & VaR ---")
    print(f"ATM Basket Call Price        : {res_p4['call_price']:.4f} (+/- {res_p4['call_mcse']:.4f} MCSE)")
    print(f"Call ITM Probability         : {risk_p4['itm_prob']:.4f}")
    print(f"ATM Basket Put Price         : {risk_p4['put_price']:.4f}")
    print(f"Put-Call Parity Residual     : {risk_p4['parity_residual']:.2e}")
    print(f"Parametric 99% 1-Day VaR     : {risk_p4['var_99']:.4f}")

    # Automated sanity assertions
    assert chol_err < 1e-12, "Cholesky reconstruction failed."
    assert abs(risk_p4['parity_residual']) < 1e-12, "Put-call parity check failed."
    print("\nAll numerical integrity checks passed.")
