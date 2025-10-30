# Tail Risk Modeling Toolkit

This repository collects reproducible Python utilities for studying, diagnosing, and trading on equity tail-risk behaviour with Bloomberg data. The code focuses on power-law option asymptotics and extreme-value theory (EVT) diagnostics so that practitioners can build data-driven tail hedges and factor portfolios.

## Repository layout

| File | Description |
| --- | --- |
| `tail_option_screener.py` | Bloomberg-based screener that calibrates a power-law option model on far out-of-the-money anchors and flags mispriced tail options or spreads. |
| `historical_tail_option_screener.py` | Daily backfill of the tail option screener that tracks model P/L and multiple precision metrics through time. |
| `get_3m_options_dataframe.py` | Utility to download the ~3-month option chain for a single underlier and return a tidy pandas DataFrame. |
| `fat_tail_diagnostics.py` | Pulls spot histories and runs fat-tail tests (Hill estimator, Jarque–Bera, Anderson–Darling, tail exceedances) across multiple assets. |
| `tail_risk_portfolio.py` | Constructs a cross-sectional long/short factor portfolio based on EVT fits to GARCH-standardised residuals. Outputs factor returns and latest tail metrics CSV files. |
| `tail_factor_returns.csv`, `tail_metrics_latest.csv` | Example outputs from `tail_risk_portfolio.py`. |
| `Figure_*.png`, `Code output.docx` | Sample artefacts illustrating the modelling results. |

## Prerequisites

All scripts assume access to the Bloomberg Desktop or Server API via [`blpapi`](https://www.bloomberg.com/professional/support/api-library/). The following Python packages are required across the utilities:

* Core stack: `pandas`, `numpy`, `scipy`, `matplotlib`
* Time-series volatility modelling: `arch`
* Bloomberg interface: `blpapi`

Install them with:

```bash
pip install blpapi pandas numpy scipy matplotlib arch
```

> **Note**: The Bloomberg API is not available in offline environments. Each script guards against connection failures but requires a running Bloomberg terminal or B-PIPE session when executed.

## Configuration

Every script exposes user-editable constants near the top of the file:

* **Bloomberg connectivity** – `HOST` and `PORT` default to the Desktop API (`localhost:8194`). Update them if you use B-PIPE or a proxy server.
* **Ticker universes** – arrays such as `TICKERS` define which equities or indices to analyse. Replace them with your desired coverage.
* **Tail model hyper-parameters** – constants like `ALPHA_DEFAULT`, `RIGHT_TAIL_MONEYNESS_MIN`, `LEFT_TAIL_MONEYNESS_MAX`, and EVT thresholds should be tuned to your asset class.
* **Lookback windows and formation settings** – for the portfolio script, adjust `LOOKBACK_DAYS`, `FORMATION_WIN`, `MIN_OBS_PER_NAME`, and the long/short percentiles to fit your investment horizon.

Because Bloomberg entitlements differ across users, confirm that all requested fields (pricing, greeks, total return indices) are permitted for your account.

## Usage

1. **Screen live options (`tail_option_screener.py`)**
   ```bash
   python tail_option_screener.py
   ```
   The script connects to Bloomberg, fetches ~90-day option chains for each ticker, calibrates the `PowerLawOptionsModel` on far OTM anchors, and prints trades where the model indicates meaningful edge. Vertical spreads are proposed when two attractive legs are found.

2. **Generate historical tail trade metrics (`historical_tail_option_screener.py`)**
   ```bash
   python historical_tail_option_screener.py
   ```
   This batch job walks through historical anchor quotes, tracks model vs market P/L under a survival filter, and exports CSV summaries of metrics such as cumulative payoff, Brier scores, and higher-moment precision indicators.

3. **Download a single 3M option chain (`get_3m_options_dataframe.py`)**
   ```bash
   python get_3m_options_dataframe.py
   ```
   It wraps the Bloomberg session in a context manager, locates the expiry closest to the target tenor (default 90 days), and prints/saves a tidy DataFrame with quotes, greeks, and metadata for calls and puts.

4. **Run fat-tail diagnostics (`fat_tail_diagnostics.py`)**
   ```bash
   python fat_tail_diagnostics.py
   ```
   The diagnostic report highlights deviations from normality, estimated tail indices via Hill’s method, and exceedance ratios for multiple sigma thresholds. Optional matplotlib plots compare empirical and Gaussian tails.

5. **Construct a tail-risk factor portfolio (`tail_risk_portfolio.py`)**
   ```bash
   python tail_risk_portfolio.py
   ```
   For each ticker, the script cleans Bloomberg total-return history, fits a t-GARCH(1,1) model, applies Peaks-Over-Threshold (POT) EVT on residuals, and forms a monthly long/short basket that favours lighter right tails and heavier left tails. Results are written to `tail_factor_returns.csv` and `tail_metrics_latest.csv`, and diagnostic charts are displayed for review.

## Suggested workflow

1. Update the ticker universe and calibration constants to your coverage universe.
2. Use `fat_tail_diagnostics.py` to understand which assets exhibit heavy tails and to calibrate reasonable tail indices.
3. Deploy `tail_option_screener.py` (or the historical variant) to identify attractive tail hedges or to backtest strategies.
4. Run `tail_risk_portfolio.py` periodically (monthly) to maintain a systematic tail-factor exposure and monitor the CSV outputs for performance attribution.

## Troubleshooting

* **Bloomberg connection errors** – ensure the Desktop API is running (`bbcomm.exe`) or that your B-PIPE host/port is reachable. Firewall settings often block port 8194.
* **Missing data fields** – some datasets (e.g., greeks) require specific subscriptions. Replace unavailable fields or request additional entitlements.
* **Model calibration failures** – thin liquidity or stale quotes can prevent anchor selection. Adjust minimum bid/ask thresholds or widen the moneyness filters.
* **EVT fit warnings** – increase `FORMATION_WIN` or relax `MIN_OBS_PER_NAME` if short histories lead to unstable parameter estimates.

## License

No explicit licence file is provided. Treat the code as proprietary research material unless the repository owner states otherwise.
