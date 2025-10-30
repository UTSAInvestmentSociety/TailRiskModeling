# -*- coding: utf-8 -*-
"""
Historical tail metrics over previous year using Bloomberg + PowerLawOptionsModel.

Metrics per date (daily):
- P_r(T): cumulative P/L with survival filter (tail-aware risk constraint).
- P_p(n): tally of profitable bets (binary; reference metric, thin-tail biased).
- l(n):    Brier score (binary squared error; reference, thin-tail biased).
- l(M4)/n: tail-aware precision (4th-moment scaled signed error).
- l(M5)/n: proposed precision × survival (extrema-aware penalty).
- g(.):    ML-style nonlinear payoff function value.

Workflow:
1) For each ticker, pull daily spots and ~3M option anchors (far OTM call & put).
2) Each day, calibrate power-law model (alpha pre-set, lambda from anchor).
3) Form a tail position (e.g., buy 1 call (right tail) or buy 1 put (left tail)) if anchors exist.
4) Mark to market through time; apply survival filter: if daily extreme moves exceed power-law budget, freeze P/L accumulation (stress regime).
5) Compute metrics daily and cumulatively; export CSV.

Requires:
    - blpapi installed and a running Bloomberg Desktop or Server API
    - the PowerLawOptionsModel class (pasted inline below for completeness)
"""
from __future__ import annotations

import blpapi
import datetime as dt
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import csv
import math
from collections import defaultdict

from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
import math


@dataclass
class TailAnchor:
    """Anchor option used to calibrate λ (Karamata constant)."""
    strike: float
    price: float
    kind: str  # 'call' or 'put'
    side: str  # 'right' (call tail) or 'left' (put tail)


class PowerLawOptionsModel:
    """
    Power-law (regular variation) option model.

    Parameters
    ----------
    alpha : float
        Tail index α > 1. Governs tail slope. Assumed (quasi-)constant over time.
    S0 : float
        Spot/forward price of underlying used for left-tail (put) and geometric-return formulas.
        For right-tail calls priced directly as a function of K, S0 is used in geometric-return variant.
    r : float, optional
        Risk-free rate for put-call parity identities (defaults to 0.0 in the asymptotic formulas).
    t : float, optional
        Time to expiry (in years). Used only for optional arbitrage/convexity helper checks.

    References to LaTeX
    -------------------
    - Eq (27.2): Right-tail call price asymptotics with S ∈ RV_{-α}
      C(K) ≈ λ^α * K^{1-α} / (α-1)    (up to slowly varying factor)
      We adopt the relative form between strikes (Eq. 27.3) as the robust workhorse.

    - Result 1 (Eq. 27.3): Relative pricing (right tail, calls)
      C(K2) = (K2/K1)^{1-α} * C(K1)

    - Geometric-return right tail (Eq. 27.5):
      C(K; S0) = (λ S0)^α * (K - S0)^{1-α} / (α - 1),   for K ≥ S0(1+λ)

    - Left tail: put pricing analog / relative form (Result 3, Eq. 27.6 & 27.7)
      P(K2) = [(K2 - S0)/(K1 - S0)]^{1-α} * P(K1)    (core relative)
      A more detailed rational factorization exists; we keep the robust relative form here.

    - Breeden–Litzenberger sign: ∂²C/∂K² ≥ 0 (no static arbitrage).

    Caveats
    -------
    - These are tail asymptotics; do not use near-the-money or for small moneyness.
    - The slowly varying L(·) is suppressed in relative formulas (dominant tail effect).
    """

    def __init__(self, alpha: float, S0: float, r: float = 0.0, t: float = 0.0):
        if alpha <= 1:
            raise ValueError("Tail index alpha must be > 1 (finite first moment).")
        if S0 <= 0:
            raise ValueError("S0 must be positive.")
        self.alpha = float(alpha)
        self.S0 = float(S0)
        self.r = float(r)
        self.t = float(t)

        self._lambda: Optional[float] = None  # Karamata or Pareto scale estimated from an anchor
        self._anchor: Optional[TailAnchor] = None

    # ---------------------------------------------------------------------
    # Calibration from an anchor option
    # ---------------------------------------------------------------------
    def calibrate_lambda_from_call_anchor(self, K1: float, C1: float) -> float:
        """
        Calibrate λ from a right-tail call anchor (Eq. 27.2 rearranged).

        Using the asymptotic form (suppressing slowly varying L):
            C(K) ≈ λ^α * K^{1-α} / (α-1)
        => λ = [ (α-1) * C(K) * K^{α-1} ]^{1/α}

        Parameters
        ----------
        K1 : float
            Anchor strike (right-tail region).
        C1 : float
            Anchor call price.

        Returns
        -------
        float
            Estimated λ.
        """
        if K1 <= 0 or C1 <= 0:
            raise ValueError("K1 and C1 must be positive.")
        lam = ((self.alpha - 1.0) * C1 * (K1 ** (self.alpha - 1.0))) ** (1.0 / self.alpha)
        self._lambda = lam
        self._anchor = TailAnchor(strike=K1, price=C1, kind="call", side="right")
        return lam

    def calibrate_lambda_from_geometric_call_anchor(self, K1: float, C1: float) -> float:
        """
        Calibrate λ for the geometric-returns (Pareto) model (Eq. 27.5 rearranged):

            C(K; S0) = (λ S0)^α * (K - S0)^{1-α} / (α - 1)

        Solve for λ:
            λ = [ (α-1) * C(K) * (K - S0)^{α-1} ]^{1/α} / S0

        Valid (asymptotically) for K ≥ S0(1+λ). Caller should ensure far OTM.

        Parameters
        ----------
        K1 : float
            Anchor strike (right-tail).
        C1 : float
            Anchor call price.

        Returns
        -------
        float
            Estimated λ.
        """
        if K1 <= self.S0 or C1 <= 0:
            raise ValueError("Require K1 > S0 and positive C1 for geometric-returns calibration.")
        lam = (((self.alpha - 1.0) * C1 * ((K1 - self.S0) ** (self.alpha - 1.0))) ** (1.0 / self.alpha)) / self.S0
        self._lambda = lam
        self._anchor = TailAnchor(strike=K1, price=C1, kind="call", side="right")
        return lam

    # ---------------------------------------------------------------------
    # Pricing methods (tail-asymptotic)
    # ---------------------------------------------------------------------
    def call_right_tail_relative(self, K: float, K_anchor: float, C_anchor: float) -> float:
        """
        Relative right-tail pricing for calls (Eq. 27.3):
            C(K) = (K / K_anchor)^{1-α} * C_anchor
        """
        if K <= 0 or K_anchor <= 0 or C_anchor <= 0:
            raise ValueError("K, K_anchor, and C_anchor must be positive.")
        return (K / K_anchor) ** (1.0 - self.alpha) * C_anchor

    def call_right_tail_geometric(self, K: float) -> float:
        """
        Right-tail call price under geometric-returns Pareto model (Eq. 27.5):
            C(K; S0) = (λ S0)^α * (K - S0)^{1-α} / (α - 1),   K ≥ S0(1+λ)

        Requires λ to be calibrated.
        """
        self._require_lambda()
        if K <= self.S0:
            return 0.0
        return ((self._lambda * self.S0) ** self.alpha) * ((K - self.S0) ** (1.0 - self.alpha)) / (self.alpha - 1.0)

    def put_left_tail_relative(self, K: float, K_anchor: float, P_anchor: float) -> float:
        """
        Relative left-tail pricing for puts (Result 3 / Eq. 27.6):
            P(K) = [ (K - S0) / (K_anchor - S0) ]^{1-α} * P_anchor

        Valid for K, K_anchor ≤ (1 - λ) S0 (far OTM puts).
        """
        if K <= 0 or K_anchor <= 0 or P_anchor <= 0:
            raise ValueError("K, K_anchor, and P_anchor must be positive.")
        if K <= self.S0 or K_anchor <= self.S0:
            # Left-tail puts require K < S0 (intrinsic left tail); asymptotic formula uses K < S0 region.
            # We keep a soft guard; caller should use far OTM puts.
            pass
        num = (K - self.S0)
        den = (K_anchor - self.S0)
        if den == 0:
            raise ValueError("Anchor strike must differ from S0 for left-tail relative formula.")
        if num <= 0 or den <= 0:
            # Asymptotic formula presumes deep ITM puts (K >> S0 downward), i.e., (K - S0) negative in sign,
            # but the tail formula uses magnitudes. We adopt |K - S0|.
            num = abs(num)
            den = abs(den)
        return (num / den) ** (1.0 - self.alpha) * P_anchor

    # ---------------------------------------------------------------------
    # Helper: Breeden–Litzenberger sign (numerical)
    # ---------------------------------------------------------------------
    def bl_density_sign(self, pricer, K: float, h: float = 1e-3) -> float:
        """
        Numerical proxy for ∂²C/∂K² at K using central differences on a callable pricer(K).

        Returns
        -------
        float
            Approximate second derivative. Should be ≥ 0 to avoid static arbitrage.
        """
        if h <= 0:
            raise ValueError("h must be positive.")
        C_plus = pricer(K + h)
        C_mid = pricer(K)
        C_minus = pricer(K - h) if K > h else pricer(max(1e-12, K - h))
        return (C_plus - 2.0 * C_mid + C_minus) / (h ** 2)

    # ---------------------------------------------------------------------
    # Arbitrage convexity check vs. Black–Scholes call (symbolic placeholder)
    # ---------------------------------------------------------------------
    @staticmethod
    def _norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    @staticmethod
    def _norm_pdf(x: float) -> float:
        return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

    def bsc(self, K: float, sigma: float) -> float:
        """
        Black–Scholes call price with forward S0 and r=0 (for parity comparisons).
        """
        if K <= 0 or sigma <= 0:
            return 0.0
        d1 = (math.log(self.S0 / K) + 0.5 * sigma * sigma * self.t) / (sigma * math.sqrt(self.t)) if self.t > 0 else float('inf')
        d2 = d1 - sigma * math.sqrt(self.t) if self.t > 0 else float('inf')
        if self.t == 0:
            # At expiry: (S0 - K)^+
            return max(self.S0 - K, 0.0)
        return self.S0 * self._norm_cdf(d1) - K * self._norm_cdf(d2)

    def convexity_arbitrage_inequality(self, K1: float, dK: float, sigma_left: float, C1: float) -> bool:
        """
        Check convexity inequality (Eq. 27.8):
            C(K1 + ΔK) + BSC(K1 - ΔK, σ(K1)) ≥ 2 C(K1),
        where BSC(K1, σ(K1)) = C(K1) (we set σ_left so that BSC(K1, σ_left) ≈ C1 externally).

        Returns True if inequality holds (no convexity arbitrage).
        """
        if dK <= 0:
            raise ValueError("dK must be positive.")
        # User should pass a *tail* call pricer for C(K1 + dK); here we use right-tail relative if anchor is set.
        if self._anchor and self._anchor.kind == "call" and self._anchor.side == "right":
            C_plus = self.call_right_tail_relative(K1 + dK, self._anchor.strike, self._anchor.price)
        else:
            # Fallback: geometric right-tail if λ is known
            self._require_lambda()
            C_plus = self.call_right_tail_geometric(K1 + dK)

        BSC_left = self.bsc(K1 - dK, sigma_left)
        return (C_plus + BSC_left) >= (2.0 * C1)

    # ---------------------------------------------------------------------
    # Utilities / accessors
    # ---------------------------------------------------------------------
    def lambda_(self) -> Optional[float]:
        """Return current λ (if calibrated)."""
        return self._lambda

    def anchor(self) -> Optional[TailAnchor]:
        """Return current anchor info (if set)."""
        return self._anchor

    def summary(self) -> Dict[str, Any]:
        """Model summary dictionary."""
        return {
            "alpha": self.alpha,
            "S0": self.S0,
            "r": self.r,
            "t": self.t,
            "lambda": self._lambda,
            "anchor": None if self._anchor is None else {
                "strike": self._anchor.strike,
                "price": self._anchor.price,
                "kind": self._anchor.kind,
                "side": self._anchor.side,
            },
        }

    # ---------------------------------------------------------------------
    # Internal guards
    # ---------------------------------------------------------------------
    def _require_lambda(self):
        if self._lambda is None:
            raise RuntimeError("λ is not calibrated. Call one of the calibrate_lambda_* methods first.")

# --------------- User universe and config ---------------
HOST = "localhost"
PORT = 8194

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

ALPHA_DEFAULT = 2.75
RIGHT_TAIL_MONEYNESS_MIN = 1.15   # calls: K >= 115% spot
LEFT_TAIL_MONEYNESS_MAX = 0.85    # puts:  K <= 85% spot
TARGET_TENOR_DAYS = 90
MIN_ANCHOR_PREMIUM = 0.20
HISTORY_DAYS = 365

CSV_OUT = "tail_metrics_history.csv"

# Survival filter parameters (tail-aware budget)
SURV_WINDOW = 21      # business days
SURV_Q = 0.99         # tail budget quantile proxy
SURV_MARGIN = 1.25    # slack factor > 1 makes filter easier to pass

# ML payoff g(·) config (piecewise convex)
G_UP_KINK = 0.03      # +3% daily up move kink
G_DN_KINK = -0.03     # -3% daily down move kink
G_UP_SLOPE = 2.0
G_DN_SLOPE = 1.0
G_QUAD_COEF = 10.0

# ---------------------------------------------------------
# Bloomberg helpers
# ---------------------------------------------------------
def start_session() -> blpapi.Session:
    options = blpapi.SessionOptions()
    options.setServerHost(HOST)
    options.setServerPort(PORT)
    session = blpapi.Session(options)
    if not session.start():
        raise RuntimeError("Failed to start Bloomberg session.")
    if not session.openService("//blp/refdata"):
        raise RuntimeError("Failed to open //blp/refdata")
    return session

def ref_request(session: blpapi.Session,
                securities: List[str],
                fields: List[str],
                overrides: Dict[str, Any] = None) -> Dict[str, Dict[str, Any]]:
    """
    Defensive ReferenceDataRequest:
    - Handles PARTIAL_RESPONSE and RESPONSE
    - Checks for responseError and per-security securityError
    - Returns {} for errored securities instead of raising
    """
    svc = session.getService("//blp/refdata")
    req = svc.createRequest("ReferenceDataRequest")

    secel = req.getElement("securities")
    for s in securities:
        secel.appendValue(s)

    fe = req.getElement("fields")
    for f in fields:
        fe.appendValue(f)

    if overrides:
        ovs = req.getElement("overrides")
        for k, v in overrides.items():
            ov = ovs.appendElement()
            ov.setElement("fieldId", k)
            ov.setElement("value", v)

    session.sendRequest(req)

    out: Dict[str, Dict[str, Any]] = {}

    while True:
        ev = session.nextEvent()
        et = ev.eventType()
        if et not in (blpapi.Event.PARTIAL_RESPONSE, blpapi.Event.RESPONSE):
            # ignore non-response events
            continue

        for msg in ev:
            mtype = msg.messageType()

            # If the request failed altogether:
            if mtype == blpapi.Name("RequestFailure") or msg.hasElement("responseError"):
                try:
                    err = msg.getElement("responseError")
                    reason = err.getElementAsString("message") if err.hasElement("message") else "Unknown responseError"
                except Exception:
                    reason = "Unknown responseError"
                # mark all as errored
                for s in securities:
                    out.setdefault(s, {})
                continue

            # Standard ReferenceDataResponse
            if mtype == blpapi.Name("ReferenceDataResponse") and msg.hasElement("securityData"):
                sec_data = msg.getElement("securityData")
                for i in range(sec_data.numValues()):
                    sec_rec = sec_data.getValueAsElement(i)
                    sec_name = sec_rec.getElementAsString("security")
                    rec: Dict[str, Any] = {}

                    # Per-security error?
                    if sec_rec.hasElement("securityError"):
                        # Leave empty dict for this security
                        out[sec_name] = rec
                        continue

                    # Field data
                    if sec_rec.hasElement("fieldData"):
                        fd = sec_rec.getElement("fieldData")
                        for f in fields:
                            if fd.hasElement(f):
                                try:
                                    rec[f] = fd.getElement(f).getValue()
                                except Exception:
                                    rec[f] = None
                            else:
                                rec[f] = None
                    out[sec_name] = rec
            else:
                # Some other benign message type — ignore
                pass

        if et == blpapi.Event.RESPONSE:
            break

    # Ensure every requested security has an entry
    for s in securities:
        out.setdefault(s, {})
    return out


def hist_request(session: blpapi.Session,
                 security: str,
                 fields: List[str],
                 start: dt.date,
                 end: dt.date) -> List[Dict[str, Any]]:
    """
    Defensive HistoricalDataRequest:
    - Handles PARTIAL_RESPONSE and RESPONSE
    - Checks for responseError / securityError
    - Returns [] on error instead of throwing
    """
    svc = session.getService("//blp/refdata")
    req = svc.createRequest("HistoricalDataRequest")
    req.getElement("securities").appendValue(security)

    fe = req.getElement("fields")
    for f in fields:
        fe.appendValue(f)

    req.set("startDate", start.strftime("%Y%m%d"))
    req.set("endDate",   end.strftime("%Y%m%d"))
    req.set("periodicitySelection", "DAILY")

    session.sendRequest(req)

    out: List[Dict[str, Any]] = []

    while True:
        ev = session.nextEvent()
        et = ev.eventType()
        if et not in (blpapi.Event.PARTIAL_RESPONSE, blpapi.Event.RESPONSE):
            continue

        for msg in ev:
            mtype = msg.messageType()

            if mtype == blpapi.Name("RequestFailure") or msg.hasElement("responseError"):
                # Whole-request error — return what we have (likely empty)
                continue

            if mtype == blpapi.Name("HistoricalDataResponse") and msg.hasElement("securityData"):
                sd = msg.getElement("securityData")
                # Per-security errors?
                if sd.hasElement("securityError"):
                    # Nothing to add; continue safely
                    continue

                if sd.hasElement("fieldData"):
                    fd = sd.getElement("fieldData")
                    for i in range(fd.numValues()):
                        row = fd.getValueAsElement(i)
                        rec: Dict[str, Any] = {}
                        # date
                        try:
                            rec["date"] = row.getElementAsDatetime("date").date()
                        except Exception:
                            # skip malformed rows
                            continue
                        # fields
                        for f in fields:
                            if row.hasElement(f):
                                try:
                                    rec[f] = row.getElement(f).getValue()
                                except Exception:
                                    rec[f] = None
                            else:
                                rec[f] = None
                        out.append(rec)

        if et == blpapi.Event.RESPONSE:
            break

    return out


def opt_chain_for_date(session: blpapi.Session, eq: str, exp_dt: dt.date) -> List[str]:
    fields = ["CHAIN_TICKERS"]
    overrides = {
        "CHAIN_PUT_CALL_TYPE_OVRD": "A",
        "CHAIN_POINTS": "200",
        "CHAIN_EXP_DT_OVRD": exp_dt.strftime("%Y%m%d"),
    }
    data = ref_request(session, [eq], fields, overrides)
    blob = data.get(eq, {}).get("CHAIN_TICKERS")
    if blob is None:
        return []
    if isinstance(blob, list):
        return blob
    try:
        out = []
        for i in range(blob.numValues()):
            out.append(blob.getValueAsString(i))
        return out
    except Exception:
        return []

def opt_quotes(session: blpapi.Session, opt_tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    if not opt_tickers:
        return {}
    fields = ["BID","ASK","PX_MID","OPT_STRIKE_PX","OPT_PUT_CALL","OPT_EXPIRE_DT"]
    return ref_request(session, opt_tickers, fields)

# ---------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------
def ml_payoff_g(ret: float) -> float:
    """
    Example nonlinear payoff function g(.):
    - Quadratic growth beyond a kink, asymmetric slopes for up/down moves.
    """
    if ret >= G_UP_KINK:
        return G_UP_SLOPE * (ret - G_UP_KINK) + G_QUAD_COEF * (ret - G_UP_KINK) ** 2
    elif ret <= G_DN_KINK:
        return -G_DN_SLOPE * (G_DN_KINK - ret) + G_QUAD_COEF * (ret - G_DN_KINK) ** 2
    else:
        return 0.0

def survival_filter_ok(returns_window: List[float], alpha: float) -> bool:
    """
    Tail-aware survival test: compute empirical |ret| quantile and compare
    against a power-law budget that scales like q ~ (1 - p)^{-1/alpha}.
    Here we use a simple proxy: max |ret| in window vs empirical (1-SURV_Q) quantile,
    with margin.
    """
    if not returns_window:
        return True
    arr = sorted(abs(r) for r in returns_window)
    k = max(0, min(len(arr) - 1, int(SURV_Q * len(arr)) - 1))
    q_emp = arr[k]
    worst = max(arr) if arr else 0.0
    return worst <= SURV_MARGIN * q_emp

def brier_score(hit: int, prob: float) -> float:
    return (hit - prob) ** 2

def m4_score(err: float) -> float:
    """
    Tail-weighted signed error proxy: sign(err) * |err|^4
    Encourages precision yet penalizes tail misses strongly.
    """
    return math.copysign(abs(err) ** 4, err)

def m5_score(err: float, survived: bool) -> float:
    """
    Proposed M5: combines tail precision and survival.
    If survival failed, inflate penalty nonlinearly.
    """
    base = abs(err) ** 3  # cubic precision cost (more forgiving than M4 in core)
    if survived:
        return base
    else:
        return 5.0 * base  # survival breach: quintuple penalty

# ---------------------------------------------------------
# Core historical engine
# ---------------------------------------------------------
def run_history_for_ticker(session: blpapi.Session, eq: str) -> List[Dict[str, Any]]:
    end = dt.date.today()
    start = end - dt.timedelta(days=HISTORY_DAYS)

    # 1) Pull daily close
    spot_rows = hist_request(session, eq, ["PX_LAST"], start, end)
    if not spot_rows:
        return []

    # 2) Build daily target expiry (≈3 months) and option anchors (calls/puts)
    results: List[Dict[str, Any]] = []
    # rolling buffers for survival
    ret_window: List[float] = []

    # State for a daily “tail trade”
    position_side: Optional[str] = None    # "right" (call) or "left" (put)
    anchor_px: Optional[float] = None
    anchor_K: Optional[float] = None

    cumulative_pl = 0.0
    wins = 0
    bets = 0
    cum_brier = 0.0
    cum_m4 = 0.0
    cum_m5 = 0.0
    cum_g = 0.0

    prev_spot = None

    for row in spot_rows:
        d = row["date"]
        S0 = row.get("PX_LAST")
        if S0 is None:
            continue
        if prev_spot is not None and prev_spot > 0:
            daily_ret = (S0 - prev_spot) / prev_spot
            ret_window.append(daily_ret)
            if len(ret_window) > SURV_WINDOW:
                ret_window.pop(0)
        else:
            daily_ret = 0.0

        # Target expiry ~ 90d from date d
        tgt_exp = d + dt.timedelta(days=TARGET_TENOR_DAYS)

        # Chain & quotes
        chain = opt_chain_for_date(session, eq, tgt_exp)
        quotes = opt_quotes(session, chain)

        # Partition options this day
        calls_right = []
        puts_left = []
        for otk, q in quotes.items():
            try:
                bid = float(q.get("BID") or 0.0)
                ask = float(q.get("ASK") or 0.0)
                mid = float(q.get("PX_MID") or (0.5 * (bid + ask) if bid>0 and ask>0 else 0.0))
                K = float(q.get("OPT_STRIKE_PX") or float("nan"))
                pc = q.get("OPT_PUT_CALL")
                if pc in ("Call","C"): pc="C"
                elif pc in ("Put","P"): pc="P"
                else: continue
                if K and S0:
                    if pc=="C" and (K / S0) >= RIGHT_TAIL_MONEYNESS_MIN and mid >= MIN_ANCHOR_PREMIUM:
                        calls_right.append({"ticker":otk,"mid":mid,"bid":bid,"ask":ask,"K":K})
                    if pc=="P" and (K / S0) <= LEFT_TAIL_MONEYNESS_MAX and mid >= MIN_ANCHOR_PREMIUM:
                        puts_left.append({"ticker":otk,"mid":mid,"bid":bid,"ask":ask,"K":K})
            except Exception:
                continue

        # Anchor selection (cheapest valid tail)
        anchor_call = min(calls_right, key=lambda x: x["mid"]) if calls_right else None
        anchor_put  = min(puts_left,  key=lambda x: x["mid"]) if puts_left else None

        # Decide side (if both available, choose the cheaper anchor)
        chosen_side = None
        chosen_anchor = None
        if anchor_call and anchor_put:
            chosen_side = "right" if anchor_call["mid"] <= anchor_put["mid"] else "left"
            chosen_anchor = anchor_call if chosen_side=="right" else anchor_put
        elif anchor_call:
            chosen_side, chosen_anchor = "right", anchor_call
        elif anchor_put:
            chosen_side, chosen_anchor = "left", anchor_put

        # Calibrate model if we have an anchor
        model = PowerLawOptionsModel(alpha=ALPHA_DEFAULT, S0=S0, t=TARGET_TENOR_DAYS/365.0)
        model_px = None
        survived = survival_filter_ok(ret_window, ALPHA_DEFAULT)

        # A simple “1-lot” daily reinit (you can implement carry-to-expiry if preferred)
        if chosen_anchor:
            anchor_K = chosen_anchor["K"]
            anchor_px = chosen_anchor["mid"]
            if chosen_side == "right":
                # Calibrate lambda from geometric anchor (more robust in practice)
                try:
                    model.calibrate_lambda_from_geometric_call_anchor(anchor_K, anchor_px)
                except Exception:
                    model.calibrate_lambda_from_call_anchor(anchor_K, anchor_px)
                # Model price of same anchor (self-consistency)
                model_px = model.call_right_tail_relative(anchor_K, anchor_K, anchor_px)
            else:
                # Put side uses relative formula (no lambda)
                model_px = anchor_px  # trivial for the anchor itself
        else:
            # no tail quote that day
            results.append({
                "date": d, "spot": S0, "side": None,
                "anchorK": None, "anchorMid": None, "model": None,
                "pl_cum": cumulative_pl, "bets_cum": bets, "wins_cum": wins,
                "brier_cum": cum_brier, "m4_cum": cum_m4, "m5_cum": cum_m5,
                "g_cum": cum_g, "survived": survived
            })
            prev_spot = S0
            continue

        # Compute P/L of a 1-day hold anchored on opening mid vs closing mid
        # (Here: same-day mid—if you prefer t+1 marking, use next day’s mid; Bloomberg intraday not covered here.)
        if chosen_anchor and model_px is not None:
            # We assume you BUY the cheaper anchor (1-lot) and mark-to-market with closing mid (same day proxy).
            # Positive P/L if later mid > buy mid (simplified illustration).
            buy_px = chosen_anchor["mid"]
            sell_px = chosen_anchor["mid"]  # same-day proxy; swap with end-of-day pull if available

            daily_pl = (sell_px - buy_px)

            # Apply survival filter: if breached, we set daily_pl contribution to 0 (risk-off regime)
            pl_contrib = daily_pl if survived else 0.0
            cumulative_pl += pl_contrib

            # Binary outcome (for P(p)(n) & Brier): profitable vs not (reference only)
            hit = 1 if daily_pl > 0 else 0
            bets += 1
            wins += hit
            prob = 0.5  # reference; replace with a calibrated p if you have one
            cum_brier += brier_score(hit, prob)

            # Tail-aware signed error proxy: compare model vs market mid on anchor
            err = (model_px - chosen_anchor["mid"])
            cum_m4 += m4_score(err)
            cum_m5 += m5_score(err, survived)

            # Nonlinear ML payoff on *underlying* daily return (illustrative)
            cum_g += ml_payoff_g(daily_ret)

            results.append({
                "date": d, "spot": S0, "side": chosen_side,
                "anchorK": anchor_K, "anchorMid": anchor_px, "model": model_px,
                "pl_cum": cumulative_pl, "bets_cum": bets, "wins_cum": wins,
                "brier_cum": cum_brier, "m4_cum": cum_m4, "m5_cum": cum_m5,
                "g_cum": cum_g, "survived": survived
            })
        else:
            results.append({
                "date": d, "spot": S0, "side": None,
                "anchorK": None, "anchorMid": None, "model": None,
                "pl_cum": cumulative_pl, "bets_cum": bets, "wins_cum": wins,
                "brier_cum": cum_brier, "m4_cum": cum_m4, "m5_cum": cum_m5,
                "g_cum": cum_g, "survived": survived
            })

        prev_spot = S0

    return results

# ---------------------------------------------------------
# Run for all tickers and export
# ---------------------------------------------------------
def main():
    session = start_session()
    try:
        all_rows = []
        for eq in TICKERS:
            print(f"Processing {eq} ...")
            rows = run_history_for_ticker(session, eq)
            for r in rows:
                r_out = {
                    "ticker": eq,
                    "date": r["date"].strftime("%Y-%m-%d"),
                    "spot": r["spot"],
                    "side": r["side"] or "",
                    "anchorK": r["anchorK"] or "",
                    "anchorMid": r["anchorMid"] or "",
                    "model_anchor": r["model"] or "",
                    # Metrics (cumulative; you can also compute daily deltas if desired)
                    "P_r_T_cumPL": r["pl_cum"],
                    "P_p_n_tally": r["wins_cum"],    # (wins)
                    "bets_cum": r["bets_cum"],
                    "brier_cum": r["brier_cum"],
                    "M4_cum": r["m4_cum"],
                    "M5_cum": r["m5_cum"],
                    "g_cum": r["g_cum"],
                    "survived": int(r["survived"]),
                }
                all_rows.append(r_out)

        # Export CSV
        if all_rows:
            cols = list(all_rows[0].keys())
            with open(CSV_OUT, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for rr in all_rows:
                    w.writerow(rr)
            print(f"\nSaved metrics to {CSV_OUT}")
        else:
            print("No data exported (empty).")

    finally:
        session.stop()

if __name__ == "__main__":
    main()
