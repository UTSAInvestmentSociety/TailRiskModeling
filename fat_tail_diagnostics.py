#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Bloomberg fat-tail diagnostics for multiple tickers.

Requirements:
  pip install blpapi numpy pandas scipy matplotlib
  - Bloomberg Desktop API running (or Server API with correct HOST/PORT).

What it does:
  1) Pulls daily PX_LAST for specified tickers over a date range.
  2) Computes log-returns.
  3) Runs multiple fat-tail diagnostics per ticker:
      - Excess kurtosis
      - Jarque-Bera test
      - Anderson-Darling test (normality)
      - Hill estimator for left/right tails
      - Empirical vs Normal tail exceedances (|Z|>z thresholds)
  4) Prints a summary table and per-ticker details.

Caveats:
  - Bloomberg permissions/entitlements apply.
  - For short series, tail estimates can be unstable.
  - Choose tail fraction k carefully (see HILL_K_FRACTION).
"""

import datetime as dt
import math
import sys
from collections import namedtuple
import os

import numpy as np
import pandas as pd
from scipy import stats

# Optional plotting
PLOT = True
if PLOT:
    import matplotlib.pyplot as plt

# ---------------------------
# Bloomberg connection config
# ---------------------------
HOST = "localhost"
PORT = 8194

# ---------------------------
# User-configurable parameters
# ---------------------------
TICKERS = [
    # Equities
    "AAPL US Equity",
    "MSFT US Equity",
    # Commodities (futures continuous tickers vary by client setup; adjust as needed)
    "CL1 Comdty",   # WTI 1st generic future
    "GC1 Comdty",   # Gold 1st generic future
    # Index
    "SPX Index",
    # FX (spot)
    "EURUSD Curncy",
    "USDJPY Curncy",
]
FIELD = "PX_LAST"
START_DATE = "20100101"
END_DATE = dt.datetime.today().strftime("%Y%m%d")

# Return & tail settings
MIN_OBS = 500               # Require at least this many daily points
HILL_K_FRACTION = 0.05      # Fraction of sample to use in tail (e.g., 5%)
TAIL_Z_THRESHOLDS = [1.645, 1.96, 2.326, 3.0]  # 95%, 97.5%, 99%, ~99.87%

# ---------------
# Bloomberg utils
# ---------------
def fetch_bloomberg_history(tickers, field, start, end, periodicity="DAILY"):
    """
    Use blpapi to fetch historical data for tickers/field over [start, end].
    Returns a dict: {ticker: DataFrame(date, field)} with business-day index.
    """
    import blpapi

    sessionOptions = blpapi.SessionOptions()
    sessionOptions.setServerHost(HOST)
    sessionOptions.setServerPort(PORT)

    session = blpapi.Session(sessionOptions)
    if not session.start():
        raise RuntimeError("Failed to start Bloomberg session.")
    if not session.openService("//blp/refdata"):
        session.stop()
        raise RuntimeError("Failed to open //blp/refdata service.")

    refDataService = session.getService("//blp/refdata")
    request = refDataService.createRequest("HistoricalDataRequest")

    for t in tickers:
        request.getElement("securities").appendValue(t)
    request.getElement("fields").appendValue(field)
    request.set("startDate", start)
    request.set("endDate", end)
    request.set("periodicitySelection", periodicity)
    # Adjustments: for equities, you may want to include splits/dividends; uncomment if needed:
    # request.set("adjustmentNormal", True)
    # request.set("adjustmentAbnormal", True)
    # request.set("adjustmentSplit", True)

    session.sendRequest(request)

    out = {}
    while True:
        ev = session.nextEvent()
        for msg in ev:
            if msg.messageType() == blpapi.Name("HistoricalDataResponse"):
                secData = msg.getElement("securityData")
                security = secData.getElementAsString("security")
                fieldData = secData.getElement("fieldData")
                rows = []
                for i in range(fieldData.numValues()):
                    item = fieldData.getValueAsElement(i)
                    dt_bbg = item.getElementAsDatetime("date")
                    val = np.nan
                    if item.hasElement(field):
                        try:
                            val = item.getElementAsFloat(field)
                        except Exception:
                            try:
                                val = item.getElementAsInteger(field)
                            except Exception:
                                pass
                    rows.append((pd.Timestamp(dt_bbg), val))
                df = pd.DataFrame(rows, columns=["date", field]).set_index("date").sort_index()
                df = df[~df[field].isna()]
                out[security] = df
        if ev.eventType() == blpapi.Event.RESPONSE:
            break

    session.stop()
    return out

# -------------------------
# Stats / tail diagnostics
# -------------------------
HillResult = namedtuple("HillResult", ["k", "alpha_hat"])

def hill_tail_index(x, k=None, side="right"):
    """
    Hill estimator for Pareto tail index alpha from sample x.
    - side: 'right' for upper tail, 'left' for lower (we flip sign for left).
    - k: number of top order statistics to use (default: floor(HILL_K_FRACTION * n))
    Returns alpha_hat (larger = thinner tail; smaller ~ heavier tail).
    """
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 50:
        return HillResult(k=0, alpha_hat=np.nan)

    if side == "left":
        # Consider tail of -x (so that left tail becomes right tail)
        x = -x

    x_sorted = np.sort(x)
    if k is None:
        k = max(10, int(HILL_K_FRACTION * n))
        k = min(k, n - 5)  # keep some buffer
    if k <= 0 or k >= n:
        return HillResult(k=k, alpha_hat=np.nan)

    # Hill estimator uses top k order stats: x_(n-k+1),..., x_(n)
    tail = x_sorted[-k:]
    xk = tail[0]  # threshold ~ x_(n-k+1)
    logs = np.log(tail) - np.log(xk)
    # Guard: if nonpositive tail values (can happen with returns), transform to |x| or a shifted scale
    if not np.all(np.isfinite(logs)) or np.any(tail <= 0) or xk <= 0:
        # Fallback: use absolute values (this makes interpretation rougher)
        tail = np.abs(x_sorted[-k:])
        xk = np.min(tail)
        if xk <= 0:
            return HillResult(k=k, alpha_hat=np.nan)
        logs = np.log(tail) - np.log(xk)

    gamma_hat = np.mean(logs)  # Hill's gamma = 1/alpha
    if gamma_hat <= 0:
        return HillResult(k=k, alpha_hat=np.inf)
    alpha_hat = 1.0 / gamma_hat
    return HillResult(k=k, alpha_hat=alpha_hat)

def gaussian_exceedance_check(r, thresholds=TAIL_Z_THRESHOLDS):
    """
    Compare empirical tail exceedances of standardized returns vs Normal(0,1).
    Returns DataFrame with empirical vs normal probabilities for |Z|>z.
    """
    r = np.asarray(r)
    r = r[np.isfinite(r)]
    if r.size < 50:
        return pd.DataFrame(columns=["z", "empirical", "normal", "ratio"])

    z = (r - np.mean(r)) / np.std(r, ddof=1)
    out = []
    for thr in thresholds:
        emp = np.mean(np.abs(z) > thr)
        norm = 2 * (1 - stats.norm.cdf(thr))
        ratio = np.nan if norm == 0 else emp / norm
        out.append((thr, emp, norm, ratio))
    return pd.DataFrame(out, columns=["z", "empirical", "normal", "ratio"])

def run_diagnostics(returns):
    """
    Compute fat-tail diagnostics on a return series.
    """
    r = np.asarray(returns)
    r = r[np.isfinite(r)]
    n = r.size
    if n < MIN_OBS:
        return {
            "n": n,
            "mean": np.nan,
            "stdev": np.nan,
            "excess_kurtosis": np.nan,
            "jb_stat": np.nan, "jb_p": np.nan,
            "ad_stat": np.nan, "ad_crit_5pct": np.nan, "ad_reject_5pct": np.nan,
            "hill_right_k": np.nan, "hill_right_alpha": np.nan,
            "hill_left_k": np.nan, "hill_left_alpha": np.nan,
            "exceedance_table": pd.DataFrame(),
            "note": f"Insufficient observations (<{MIN_OBS})."
        }

    mean = float(np.mean(r))
    sd = float(np.std(r, ddof=1))

    # Excess kurtosis (Fisher)
    ex_kurt = stats.kurtosis(r, fisher=True, bias=False)

    # Jarque-Bera test (sensitive to skewness & kurtosis)
    jb_stat, jb_p = stats.jarque_bera(r)

    # Anderson-Darling for normality (critical values depend on test)
    # scipy.stats.anderson returns crit values for several sig levels
    ad_res = stats.anderson(r, dist='norm')
    # Record 5% critical value (closest)
    # ad_res.significance_level: array([15., 10., 5., 2.5, 1. ])
    # ad_res.critical_values align with these.
    try:
        idx_5 = list(ad_res.significance_level).index(5.0)
        ad_crit_5 = ad_res.critical_values[idx_5]
    except ValueError:
        # default to middle critical value
        ad_crit_5 = ad_res.critical_values[2]
    ad_reject_5 = ad_res.statistic > ad_crit_5

    # Hill estimator (right tail & left tail)
    # Use raw returns; if negative values break Hill log step, fallback handled inside.
    hill_right = hill_tail_index(r, side="right")
    hill_left = hill_tail_index(r, side="left")

    # Exceedance ratios vs Normal
    exc_tbl = gaussian_exceedance_check(r)

    return {
        "n": n,
        "mean": mean,
        "stdev": sd,
        "excess_kurtosis": float(ex_kurt),
        "jb_stat": float(jb_stat), "jb_p": float(jb_p),
        "ad_stat": float(ad_res.statistic), "ad_crit_5pct": float(ad_crit_5), "ad_reject_5pct": bool(ad_reject_5),
        "hill_right_k": hill_right.k, "hill_right_alpha": float(hill_right.alpha_hat) if np.isfinite(hill_right.alpha_hat) else np.nan,
        "hill_left_k": hill_left.k, "hill_left_alpha": float(hill_left.alpha_hat) if np.isfinite(hill_left.alpha_hat) else np.nan,
        "exceedance_table": exc_tbl,
        "note": ""
    }

def pretty_print_summary(summary):
    """
    Print a compact summary DataFrame across tickers.
    """
    rows = []
    for tkr, res in summary.items():
        rows.append({
            "ticker": tkr,
            "n": res["n"],
            "excess_kurtosis": res["excess_kurtosis"],
            "JB p": res["jb_p"],
            "AD stat": res["ad_stat"],
            "AD crit (5%)": res["ad_crit_5pct"],
            "AD reject @5%": res["ad_reject_5pct"],
            "Hill α (right)": res["hill_right_alpha"],
            "Hill α (left)": res["hill_left_alpha"],
            "note": res["note"]
        })
    df = pd.DataFrame(rows).set_index("ticker")
    # Heuristic flags
    df["fat_tail_flag"] = (
        (df["excess_kurtosis"] > 0.5) |
        (df["JB p"] < 0.05) |
        (df["AD reject @5%"] == True) |
        (df["Hill α (right)"] < 4.0) |   # alpha < 4 suggests tails heavier than normal (normal has "infinite" alpha in Pareto sense)
        (df["Hill α (left)"] < 4.0)
    )
    print("\n=== Fat-tail summary across tickers ===")
    print(df.round(4))
    print("\nHeuristic: 'fat_tail_flag' = True if any of the conditions indicate heavier-than-normal tails.\n")
    return df

def qq_plot(z, title="QQ Plot vs Normal"):
    (osm, osr), _ = stats.probplot(z, dist="norm")
    plt.figure()
    plt.scatter(osm, osr, s=12, alpha=0.7)
    plt.plot([min(osm), max(osm)], [min(osm), max(osm)], 'r--', lw=1)
    plt.title(title)
    plt.xlabel("Theoretical Quantiles (Normal)")
    plt.ylabel("Sample Quantiles")

def tail_ccdf_plot(z, title="Tail CCDF vs Normal"):
    # Empirical CCDF of |Z|
    az = np.sort(np.abs(z))
    ccdf_emp = 1.0 - np.arange(1, len(az) + 1) / (len(az) + 1.0)
    plt.figure()
    plt.semilogy(az, ccdf_emp, '.', alpha=0.6, markersize=4, label="Empirical |Z| CCDF")
    # Normal CCDF
    grid = np.linspace(0, max(3.5, np.percentile(az, 99.9)), 400)
    ccdf_norm = 2 * (1 - stats.norm.cdf(grid))
    plt.semilogy(grid, ccdf_norm, 'r--', lw=1, label="Normal |Z| CCDF")
    plt.title(title)
    plt.xlabel("|Z|")
    plt.ylabel("CCDF")
    plt.legend()

# -------------------------
# Main
# -------------------------
def main():
    print(f"Connecting to Bloomberg at {HOST}:{PORT} ...")
    try:
        hist = fetch_bloomberg_history(TICKERS, FIELD, START_DATE, END_DATE, periodicity="DAILY")
    except Exception as e:
        print("Error fetching Bloomberg data:", str(e))
        sys.exit(1)

    if not hist:
        print("No data returned.")
        sys.exit(1)

    # Align onto a common business-day calendar per ticker and compute log returns
    results = {}
    for tkr, df in hist.items():
        df = df.copy()
        df = df[~df[FIELD].isna()]
        df = df.sort_index()
        # Ensure business-day frequency (forward-fill gaps cautiously if needed)
        # For robustness, just compute returns on observed days:
        px = df[FIELD].astype(float)
        # Guard against nonpositive prices (futures may occasionally report zeros on holidays; drop)
        px = px[px > 0]
        r = np.log(px).diff().dropna()  # log returns
        if r.size < MIN_OBS:
            diag = {
                "n": int(r.size),
                "mean": np.nan,
                "stdev": np.nan,
                "excess_kurtosis": np.nan,
                "jb_stat": np.nan, "jb_p": np.nan,
                "ad_stat": np.nan, "ad_crit_5pct": np.nan, "ad_reject_5pct": np.nan,
                "hill_right_k": np.nan, "hill_right_alpha": np.nan,
                "hill_left_k": np.nan, "hill_left_alpha": np.nan,
                "exceedance_table": pd.DataFrame(),
                "note": f"Insufficient observations (<{MIN_OBS})."
            }
            results[tkr] = diag
            continue

        diag = run_diagnostics(r.values)
        results[tkr] = diag

        # --- Optional plots ---
        if PLOT:
            # Create output directory if it doesn't exist
            out_dir = "Tail Diagnostics"
            os.makedirs(out_dir, exist_ok=True)

            # Standardize residuals
            z = (r - r.mean()) / r.std(ddof=1)

            # QQ plot
            qq_plot(z, title=f"{tkr} — QQ Plot vs Normal")
            qq_filename = os.path.join(out_dir, f"{tkr.replace(' ', '_')}_QQ_Plot.png")
            plt.savefig(qq_filename, dpi=300, bbox_inches='tight')
            print(f"Saved: {qq_filename}")
            plt.show()

            # Tail CCDF plot
            tail_ccdf_plot(z, title=f"{tkr} — Tail CCDF vs Normal")
            ccdf_filename = os.path.join(out_dir, f"{tkr.replace(' ', '_')}_Tail_CCDF.png")
            plt.savefig(ccdf_filename, dpi=300, bbox_inches='tight')
            print(f"Saved: {ccdf_filename}")
            plt.show()

        # Print exceedance table per ticker
        print(f"\n--- Exceedance ratios for {tkr} ---")
        if not diag["exceedance_table"].empty:
            tbl = diag["exceedance_table"].copy()
            print(tbl.to_string(index=False, float_format=lambda x: f"{x:0.5f}"))
        else:
            print("Insufficient data for exceedance check.")

        # Per-ticker quick glance
        print(f"\nDiagnostics for {tkr}:")
        print(f"  n={diag['n']}, mean={diag['mean']:.6f}, stdev={diag['stdev']:.6f}")
        print(f"  Excess kurtosis={diag['excess_kurtosis']:.4f}")
        print(f"  Jarque–Bera: stat={diag['jb_stat']:.4f}, p={diag['jb_p']:.6f}")
        print(f"  Anderson–Darling (norm): stat={diag['ad_stat']:.4f}, crit@5%={diag['ad_crit_5pct']:.4f}, reject@5%={diag['ad_reject_5pct']}")
        print(f"  Hill α (right tail): k={diag['hill_right_k']}, alpha={diag['hill_right_alpha']:.4f}")
        print(f"  Hill α (left  tail): k={diag['hill_left_k']}, alpha={diag['hill_left_alpha']:.4f}")
        if diag["note"]:
            print(f"  Note: {diag['note']}")

    # Print summary table & heuristic flag
    summary_df = pretty_print_summary(results)

    if PLOT:
        plt.show()

if __name__ == "__main__":
    main()
