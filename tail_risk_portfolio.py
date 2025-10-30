#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tail-Risk Factor Portfolio using Bloomberg data + EVT (POT) on GARCH residuals

Updates:
- More history (default ~3y + buffer) for better EVT fits
- Robust price cleaning (ffill/bfill; optional tolerance)
- Month-end alignment via resample('M').last() + pad to trading index
- Relaxed formation requirements; configurable min obs per name
- Fallback: if all monthly windows fail, build portfolio once at last date
- Extra diagnostics to understand failures quickly

Requires: blpapi, pandas, numpy, arch, scipy, matplotlib
"""

import datetime as dt
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

# Bloomberg
import blpapi

# GARCH + EVT
from arch import arch_model
from scipy.stats import genpareto

import matplotlib.pyplot as plt

import os


# =========================
# User Config / Parameters
# =========================

# Example universe: large semis (edit as desired)
TICKERS = [
    "NVDA UW Equity","AVGO UW Equity","INTC UW Equity","QCOM UW Equity","MU UW Equity",
    "AMD UW Equity","AVT UW Equity","TXN UW Equity","ADI UW Equity","MRVL UW Equity",
    "GFS UW Equity","ON UW Equity","MCHP UW Equity","SWKS UW Equity","QRVO UW Equity",
    "VSH UN Equity","MPWR UW Equity","CRUS UW Equity","AEIS UW Equity","DIOD UW Equity",
    "SYNA UW Equity","SMTC UW Equity","MTSI UW Equity","FORM UW Equity","ALGM UW Equity",
    "SLAB UW Equity","AOSL UW Equity","RMBS UW Equity","ALAB UW Equity","CRDO UW Equity",
    "LSCC UW Equity","POWI UW Equity","MXL UW Equity","AMBA UW Equity","SKYT UR Equity",
    "SITM UQ Equity","INDI UR Equity","LASR UW Equity","CEVA UW Equity","NVTS UQ Equity",
    "KOPN UR Equity","NVEC UR Equity","AEVA UW Equity","ATOM UR Equity",
]

# Bloomberg connection (Desktop API; adjust if using B-PIPE)
HOST = "localhost"
PORT = 8194

# Fields: prefer total return index, fallback to last price
TR_FIELDS = ["TOT_RETURN_INDEX_NET_DVDS", "TOT_RETURN_INDEX_GROSS_DVDS"]
PX_FIELD = "PX_LAST"

# History window (~3y + buffer)
TODAY = dt.date.today()
LOOKBACK_DAYS = 1200  # ~3y + buffer; increase if you want even more
START_DATE = (TODAY - dt.timedelta(days=LOOKBACK_DAYS)).strftime("%Y%m%d")
END_DATE = TODAY.strftime("%Y%m%d")

# EVT thresholds on standardized residuals
LEFT_Q = 0.05
RIGHT_Q = 0.95

# Formation & rebalancing
FORMATION_WIN = 80          # trading days in lookback for tail estimation
MIN_OBS_PER_NAME = 60       # min observations required in formation window
MIN_NAMES_PER_REBAL = 4     # minimum names needed to form a cross-section
LONG_PCT = 0.30             # top 30% lightest tails -> long
SHORT_PCT = 0.30            # bottom 30% heaviest tails -> short

# Output files
TAIL_METRICS_CSV = "tail_metrics_latest.csv"
FACTOR_RETURNS_CSV = "tail_factor_returns.csv"


# =========================
# Bloomberg Helpers
# =========================

def start_bloomberg_session(host=HOST, port=PORT):
    opts = blpapi.SessionOptions()
    opts.setServerHost(host)
    opts.setServerPort(port)
    session = blpapi.Session(opts)
    if not session.start():
        raise RuntimeError("Failed to start Bloomberg session.")
    if not session.openService("//blp/refdata"):
        raise RuntimeError("Failed to open //blp/refdata service.")
    return session


def fetch_hist(session, tickers: List[str], fields: List[str], start: str, end: str) -> Dict[str, pd.DataFrame]:
    """
    Returns dict[ticker] -> DataFrame with columns = fields and index = date.
    """
    svc = session.getService("//blp/refdata")
    req = svc.createRequest("HistoricalDataRequest")
    for t in tickers:
        req.getElement("securities").appendValue(t)
    for f in fields:
        req.getElement("fields").appendValue(f)
    req.set("periodicityAdjustment", "CALENDAR")
    req.set("periodicitySelection", "DAILY")
    req.set("nonTradingDayFillOption", "NON_TRADING_WEEKDAYS")
    req.set("nonTradingDayFillMethod", "PREVIOUS_VALUE")
    req.set("startDate", start)
    req.set("endDate", end)

    session.sendRequest(req)

    out: Dict[str, pd.DataFrame] = {}
    while True:
        ev = session.nextEvent(5000)
        for msg in ev:
            if msg.messageType() == blpapi.Name("HistoricalDataResponse"):
                sec_data = msg.getElement("securityData")
                sec = sec_data.getElementAsString("security")
                field_data = sec_data.getElement("fieldData")
                rows = []
                for i in range(field_data.numValues()):
                    e = field_data.getValueAsElement(i)
                    row = {"date": e.getElementAsDatetime("date")}
                    for f in fields:
                        if e.hasElement(f):
                            row[f] = e.getElementAsFloat(f)
                    rows.append(row)
                df = pd.DataFrame(rows).set_index("date").sort_index()
                out[sec] = df
        if ev.eventType() == blpapi.Event.RESPONSE:
            break
    return out


# =========================
# Data Prep & Utilities
# =========================

def select_price_series(df: pd.DataFrame) -> pd.Series:
    """Prefer total return index if available; else PX_LAST."""
    for f in TR_FIELDS:
        if f in df.columns and df[f].notna().sum() > 0:
            s = df[f].astype(float)
            if (s > 0).all():
                return s
    return df[PX_FIELD].astype(float)


def compute_returns(price: pd.Series) -> pd.Series:
    return price.pct_change().dropna()


def max_drawdown(series: pd.Series) -> float:
    cum = (1 + series).cumprod()
    peak = cum.cummax()
    dd = cum / peak - 1.0
    return float(dd.min())


# =========================
# GARCH + EVT
# =========================

def fit_t_garch(returns: pd.Series):
    """
    Fit t-GARCH(1,1). Returns (mu, sigma, resid, std_resid)
    """
    am = arch_model(returns * 100.0, vol='GARCH', p=1, q=1, dist='t', mean='Constant')
    res = am.fit(disp='off')
    mu = res.params.get('mu', 0.0) / 100.0
    sigma = res.conditional_volatility.values / 100.0
    resid = returns.values - mu
    std_resid = resid / sigma
    idx = returns.index
    return (
        pd.Series(mu, index=idx),
        pd.Series(sigma, index=idx),
        pd.Series(resid, index=idx),
        pd.Series(std_resid, index=idx),
    )


@dataclass
class TailMetrics:
    left_alpha: float
    right_alpha: float
    left_xi: float
    right_xi: float
    left_es_99: float
    right_es_99: float


def fit_gpd_tail(std_resid: pd.Series, side: str, q: float) -> Tuple[float, float, float]:
    """
    Fit GPD to exceedances of standardized residuals.
    side: 'left' or 'right'
    q: quantile (0.05 for left, 0.95 for right)
    Returns (xi, beta, u)
    """
    x = std_resid.dropna().values
    if side == 'left':
        u = np.quantile(x, q)
        y = (u - x)[x < u]  # positive exceedances
    else:
        u = np.quantile(x, q)
        y = (x - u)[x > u]  # positive exceedances

    if len(y) < 30:
        # Not enough exceedances → light-tail prior
        return 0.34, 1.0, u  # xi≈0.34 => alpha≈2.94

    xi, loc, beta = genpareto.fit(y, floc=0.0)
    return float(xi), float(beta), float(u)


def gpd_var_es(u: float, xi: float, beta: float, p: float, tail_prob_above_u: float, side: str) -> Tuple[float, float]:
    """
    VaR/ES for standardized residual tail beyond threshold u via POT.
    """
    if side == 'right':
        scale = ((1 - p) / tail_prob_above_u)
        var = u + (beta / xi) * (scale ** (-xi) - 1.0)
        es = var + (beta - xi * (var - u)) / (1 - xi) if xi < 1 else np.inf
    else:
        scale = (p / tail_prob_above_u)
        var = u - (beta / xi) * (scale ** (-xi) - 1.0)
        es = var - (beta - xi * (u - var)) / (1 - xi) if xi < 1 else -np.inf
    return float(var), float(es)


def tail_metrics_from_stdres(std_resid: pd.Series, left_q=LEFT_Q, right_q=RIGHT_Q) -> TailMetrics:
    xi_L, beta_L, u_L = fit_gpd_tail(std_resid, 'left', left_q)
    alpha_L = 1.0 / xi_L if xi_L != 0 else np.inf
    lam_L = (std_resid < u_L).mean()
    _, es_L = gpd_var_es(u_L, xi_L, beta_L, p=0.01, tail_prob_above_u=lam_L, side='left')

    xi_R, beta_R, u_R = fit_gpd_tail(std_resid, 'right', right_q)
    alpha_R = 1.0 / xi_R if xi_R != 0 else np.inf
    lam_R = (std_resid > u_R).mean()
    _, es_R = gpd_var_es(u_R, xi_R, beta_R, p=0.99, tail_prob_above_u=lam_R, side='right')

    return TailMetrics(
        left_alpha=alpha_L,
        right_alpha=alpha_R,
        left_xi=xi_L,
        right_xi=xi_R,
        left_es_99=es_L,
        right_es_99=es_R,
    )


# =========================
# Portfolio Construction
# =========================

def build_factor_weights(alpha_left: pd.Series, long_pct=LONG_PCT, short_pct=SHORT_PCT) -> pd.Series:
    """
    Long the lightest left tails (highest alpha), short the heaviest (lowest alpha).
    Equal-weight within each side; dollar-neutral overall.
    """
    n = len(alpha_left)
    k_long = max(1, int(np.floor(n * long_pct)))
    k_short = max(1, int(np.floor(n * short_pct)))

    ranked = alpha_left.sort_values(ascending=True)  # small alpha = heavier tails
    short_names = ranked.index[:k_short]
    long_names = ranked.index[-k_long:]

    w = pd.Series(0.0, index=alpha_left.index)
    w.loc[long_names] = 1.0 / k_long
    w.loc[short_names] = -1.0 / k_short
    return w


# =========================
# Main
# =========================

def main():
    # --- Download ---
    print(f"Connecting to Bloomberg on {HOST}:{PORT} ...")
    session = start_bloomberg_session(HOST, PORT)
    print(f"Requesting data {START_DATE} to {END_DATE} ...")
    data = fetch_hist(session, TICKERS, TR_FIELDS + [PX_FIELD], START_DATE, END_DATE)
    session.stop()

    # --- Prices & returns (robust cleaning) ---
    prices = {}
    for tkr, df in data.items():
        if df.empty:
            continue
        s = select_price_series(df)
        prices[tkr] = s.rename(tkr)

    price_df = pd.concat(prices.values(), axis=1).sort_index()

    # Optional: drop very incomplete names before filling (e.g., >20% NaNs)
    # keep = price_df.isna().mean() <= 0.20
    # price_df = price_df.loc[:, keep]

    price_df = price_df.ffill().bfill()
    rets = price_df.pct_change().dropna()
    rets.index = pd.to_datetime(rets.index).tz_localize(None)
    rets = rets.sort_index()

    # For reporting performance, focus on last ~1y but form weights from rolling windows
    if len(rets) > 800:
        rets_eval = rets.iloc[-260:].copy()   # ≈ last 1Y for performance stats
    else:
        rets_eval = rets.copy()

    # --- Month-ends aligned to trading days ---
    month_ends = rets.resample('M').last().index

    def idx_at_or_before(d):
        ix = rets.index.get_indexer([d], method='pad')
        return None if ix[0] == -1 else ix[0]

    # --- Rolling formation & weights ---
    all_weights = []
    for d in month_ends:
        end_ix = idx_at_or_before(d)
        if end_ix is None or end_ix <= 0:
            continue
        start_ix = max(0, end_ix - FORMATION_WIN)
        window = rets.iloc[start_ix:end_ix]
        if window.empty:
            continue

        alphas = {}
        for tkr in window.columns:
            rr = window[tkr].dropna()
            if len(rr) < MIN_OBS_PER_NAME:
                continue
            try:
                _, _, _, std_r = fit_t_garch(rr)
                tm = tail_metrics_from_stdres(std_r)
                alphas[tkr] = tm.left_alpha
            except Exception:
                continue

        # Require a minimal cross-section (relative to window size)
        min_needed = max(MIN_NAMES_PER_REBAL, int(0.25 * len(window.columns)))
        if len(alphas) < min_needed:
            continue

        alpha_s = pd.Series(alphas)
        w = build_factor_weights(alpha_s, LONG_PCT, SHORT_PCT)
        if w.abs().sum() > 0:
            w.name = rets.index[end_ix]
            all_weights.append(w)

    # --- Fallback if no weights generated ---
    if not all_weights:
        print("[INFO] Fallback: single-date formation using full window.")
        window = rets.copy()
        alphas = {}
        for tkr in window.columns:
            rr = window[tkr].dropna()
            if len(rr) >= MIN_OBS_PER_NAME:
                try:
                    _, _, _, std_r = fit_t_garch(rr)
                    tm = tail_metrics_from_stdres(std_r)
                    alphas[tkr] = tm.left_alpha
                except Exception:
                    pass
        if len(alphas) < max(3, MIN_NAMES_PER_REBAL):
            raise RuntimeError(
                "Still no rebalance possible: insufficient valid series or tail fits failed. "
                "Try expanding the universe, pulling even more history, or relaxing thresholds."
            )
        alpha_s = pd.Series(alphas)
        w = build_factor_weights(alpha_s, LONG_PCT, SHORT_PCT)
        w.name = rets.index[-1]
        all_weights = [w]

    weights_df = pd.DataFrame(all_weights).fillna(0.0)
    weights_df = weights_df.reindex(rets.index).ffill().fillna(0.0)

    # --- Factor returns ---
    common_cols = rets.columns.intersection(weights_df.columns)
    factor_ret = (weights_df[common_cols] * rets[common_cols]).sum(axis=1)

    # --- Performance (report on last ~1y) ---
    aligned = factor_ret.reindex(rets_eval.index).dropna()
    ann = 252
    cum = (1 + aligned).cumprod()
    ann_ret = (cum.iloc[-1]) ** (ann / len(aligned)) - 1 if len(aligned) > 0 else np.nan
    ann_vol = aligned.std() * np.sqrt(ann) if len(aligned) > 1 else np.nan
    sharpe = ann_ret / ann_vol if ann_vol and ann_vol > 0 else np.nan
    mdd = max_drawdown(aligned) if len(aligned) > 1 else np.nan

    # --- Tail metrics snapshot (latest full-sample fit) ---
    tail_info = {}
    for tkr in rets.columns:
        rr = rets[tkr].dropna()
        if len(rr) >= MIN_OBS_PER_NAME:
            try:
                _, _, _, std_r = fit_t_garch(rr)
                tm = tail_metrics_from_stdres(std_r)
                tail_info[tkr] = tm
            except Exception:
                pass

    tail_df = pd.DataFrame({
        tkr: {
            "alpha_left": tail_info[tkr].left_alpha,
            "alpha_right": tail_info[tkr].right_alpha,
            "xi_left": tail_info[tkr].left_xi,
            "xi_right": tail_info[tkr].right_xi,
            "ES_left_1pct_stdres": tail_info[tkr].left_es_99,
            "ES_right_99pct_stdres": tail_info[tkr].right_es_99,
        }
        for tkr in tail_info.keys()
    }).T

    print("\n=== Diagnostics ===")
    print(f"[DEBUG] rets shape: {rets.shape}, tickers: {len(rets.columns)}")
    print(f"[DEBUG] month_ends considered: {len(month_ends)}")
    print(f"[DEBUG] weights generated: {len(all_weights)}")
    if len(all_weights) > 0:
        print(f"[DEBUG] first weights date: {weights_df.index[weights_df.notna().any(axis=1)][0].date()}")
        print(f"[DEBUG] last weights date : {weights_df.index[weights_df.notna().any(axis=1)][-1].date()}")

    print("\n=== Tail-Risk Factor Performance (≈ last 1Y) ===")
    print(f"Annualized return: {ann_ret: .2%}")
    print(f"Annualized vol   : {ann_vol: .2%}")
    print(f"Sharpe (rf=0)    : {sharpe: .2f}")
    print(f"Max drawdown     : {mdd: .2%}")

    # --- Save outputs ---
    if not tail_df.empty:
        tail_df.to_csv(TAIL_METRICS_CSV)
        print(f"Saved tail metrics → {TAIL_METRICS_CSV}")
    pd.DataFrame({"factor_ret": factor_ret}).to_csv(FACTOR_RETURNS_CSV)
    print(f"Saved factor returns → {FACTOR_RETURNS_CSV}")


    # --- Plots ---
    # Create output folder if it doesn't exist
    output_dir = "Tail Portfolio Results"
    os.makedirs(output_dir, exist_ok=True)

    # --- 1️⃣ Full cumulative return plot ---
    plt.figure()
    cum_growth = (1 + factor_ret).cumprod()
    cum_growth.plot(title="Tail-Risk Factor Cumulative Return")
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.tight_layout()

    # Save the plot
    full_path = os.path.join(output_dir, "Tail_Risk_Factor_Cumulative_Return.png")
    plt.savefig(full_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {full_path}")

    plt.show()


    # --- 2️⃣ Last 12-month cumulative return plot ---
    plt.figure()

    # Filter to the last 12 months
    one_year_ago = factor_ret.index.max() - pd.DateOffset(months=12)
    factor_last12 = factor_ret.loc[factor_ret.index >= one_year_ago]

    # Rebase to start at 1.0 exactly at the beginning of the period
    cum_growth_last12 = (1 + factor_last12).cumprod()
    cum_growth_last12 = cum_growth_last12 / cum_growth_last12.iloc[0]

    # Plot
    cum_growth_last12.plot(title="Tail-Risk Factor Cumulative Return (Last 12 Months)")
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.tight_layout()

    # Save the plot
    last12_path = os.path.join(output_dir, "Tail_Risk_Factor_Cumulative_Return_Last12M.png")
    plt.savefig(last12_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {last12_path}")

    plt.show()


    # --- 3️⃣ Rolling 21-day volatility plot ---
    plt.figure()
    aligned.rolling(21).std().mul(np.sqrt(252)).plot(title="Tail-Risk Factor Rolling Vol (21d)")
    plt.xlabel("Date")
    plt.ylabel("Vol (ann.)")
    plt.tight_layout()

    # Save the plot
    vol_path = os.path.join(output_dir, "Tail_Risk_Factor_Rolling_Vol_21d.png")
    plt.savefig(vol_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {vol_path}")

    plt.show()



if __name__ == "__main__":
    main()
