# -*- coding: utf-8 -*-
"""
Tail-asymptotic option screener with Bloomberg + PowerLawOptionsModel

Prereqs:
    pip install blpapi

Run:
    python tail_option_screener.py

What it does:
    - For each equity ticker:
        * Pull spot and ~3M option chain (calls & puts)
        * Select far OTM "anchor" per side and calibrate λ for tail model
        * Price other far OTM strikes via relative formulas
        * Flag likely-profitable buys (model >= ask) / sells (model <= bid)
        * Build simple vertical spread candidates
"""

from __future__ import annotations

import blpapi
import sys
import datetime as dt
from collections import defaultdict
from math import isnan
from typing import List, Dict, Any, Tuple, Optional

# ---------------------------------------------------------------------
# >>>> Paste your PowerLawOptionsModel class implementation here <<<<
# Or import it if you placed it in a separate module (recommended):
#
# from tail_model import PowerLawOptionsModel
# ---------------------------------------------------------------------

# === Begin minimal inline version (shortened docstring) ===
from dataclasses import dataclass

# -*- coding: utf-8 -*-
"""
Power-law tail option pricing (Chapter 27)

Implements the core asymptotic pricing relations derived from:
- Regularly varying survival tails with index α > 1
- Anchor-based calibration (λ from an observed tail option)
- Relative pricing across strikes (calls and puts)
- Geometric-returns (Pareto I) variant for the right/left tails
- Basic arbitrage/convexity checks (Breeden–Litzenberger sign; spread convexity)

Notes
-----
This model is *tail-asymptotic*. Use for far OTM (right tail calls, left tail puts).
It is *relative* to an anchor option and *scale-free* once α is fixed.
"""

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


# === End inline class ===

# ---------------------------------------------------------
# Bloomberg config
# ---------------------------------------------------------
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

# Approx 3 months ahead from today
TARGET_TENOR_DAYS = 90
TENOR_TOLERANCE_DAYS = 20  # +/- window

# Model hyperparams
ALPHA_DEFAULT = 2.75               # tail index; tweak per asset class if needed
RIGHT_TAIL_MONEYNESS_MIN = 1.15    # calls: K >= 115% spot
LEFT_TAIL_MONEYNESS_MAX = 0.85     # puts: K <= 85% spot
MIN_BID_ASK_LIQUIDITY = 0.05       # skip quotes thinner than 5c
MIN_ANCHOR_PREMIUM = 0.20          # avoid dust anchors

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

def ref_request(session: blpapi.Session, securities: List[str], fields: List[str], overrides: Dict[str, Any] = None) -> Dict[str, Dict[str, Any]]:
    """
    ReferenceDataRequest, returns dict: sec -> {field:value}
    """
    svc = session.getService("//blp/refdata")
    req = svc.createRequest("ReferenceDataRequest")
    for sec in securities:
        req.getElement("securities").appendValue(sec)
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
        for msg in ev:
            if msg.messageType() == blpapi.Name("ReferenceDataResponse"):
                sec_data = msg.getElement("securityData")
                for i in range(sec_data.numValues()):
                    sec_rec = sec_data.getValueAsElement(i)
                    sec_name = sec_rec.getElementAsString("security")
                    fd = sec_rec.getElement("fieldData")
                    rec = {}
                    for f in fields:
                        if fd.hasElement(f):
                            try:
                                rec[f] = fd.getElement(f).getValue()
                            except Exception:
                                rec[f] = None
                        else:
                            rec[f] = None
                    out[sec_name] = rec
        if ev.eventType() == blpapi.Event.RESPONSE:
            break
    return out

def parse_chain_tickers(chain_blob) -> List[str]:
    """
    chain_blob is typically a Sequence of items with 'Security Description' style elements.
    Use the commonly provided 'CHAIN_TICKERS' vector; else adapt to your schema.
    """
    if chain_blob is None:
        return []
    # Bloomberg often returns CHAIN_TICKERS as array of strings directly:
    if isinstance(chain_blob, list):
        return chain_blob
    # Fallback: try to iterate if it's a blpapi object
    try:
        tickers = []
        for i in range(chain_blob.numValues()):
            tickers.append(chain_blob.getValueAsString(i))
        return tickers
    except Exception:
        return []

# ---------------------------------------------------------
# Universe retrieval
# ---------------------------------------------------------
def get_spot_and_chain(session: blpapi.Session, eq: str, target_expiry: dt.date) -> Tuple[float, List[str]]:
    """
    Pull spot and the ~3M option chain tickers for an equity.
    We use CHAIN_TICKERS with overrides to target expiry and put/call 'A' (all).
    """
    fields = ["PX_LAST", "CHAIN_TICKERS"]

    overrides = {
        # These overrides differ across entitlements; adjust as needed:
        # Common ones include:
        #   "CHAIN_INCLUDE_ROOT": "Y",
        #   "CHAIN_PUT_CALL_TYPE_OVRD": "A"  # A=all, P=puts, C=calls
        #   "CHAIN_POINTS": "50"              # limit number of contracts
        #   "CHAIN_EXP_DT_OVRD": "YYYYMMDD"
        "CHAIN_PUT_CALL_TYPE_OVRD": "A",
        "CHAIN_POINTS": "200",
        "CHAIN_EXP_DT_OVRD": target_expiry.strftime("%Y%m%d"),
    }

    data = ref_request(session, [eq], fields, overrides)
    rec = data.get(eq, {})
    spot = rec.get("PX_LAST", None)
    chain = parse_chain_tickers(rec.get("CHAIN_TICKERS"))
    return float(spot) if spot is not None else float("nan"), chain

def filter_3m_date(session: blpapi.Session, eq: str) -> dt.date:
    """
    Heuristic: choose listed option expiry closest to TARGET_TENOR_DAYS.
    Use 'OPT_EXPIRE_DT' list via a small request to the underlying for 'FUT_IVOL_DT' style fields if needed.
    Simpler: approximate target by adding TARGET_TENOR_DAYS to today, then rely on CHAIN_EXP_DT_OVRD hook.
    """
    today = dt.date.today()
    return today + dt.timedelta(days=TARGET_TENOR_DAYS)

def get_option_quotes(session: blpapi.Session, opt_tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Pull option-level quotes for a set of option tickers.
    """
    if not opt_tickers:
        return {}
    fields = [
        "BID", "ASK", "PX_MID",
        "IMPLIED_VOLATILITY",
        "OPT_STRIKE_PX", "OPT_PUT_CALL", "OPT_EXPIRE_DT",
    ]
    return ref_request(session, opt_tickers, fields)

# ---------------------------------------------------------
# Screening logic
# ---------------------------------------------------------
def classify_side(strike: float, S0: float) -> str:
    if strike >= S0:
        return "right"   # call tail
    else:
        return "left"    # put tail

def pick_anchor(options: List[Dict[str, Any]], side: str, S0: float) -> Optional[Dict[str, Any]]:
    """
    Choose an anchor option:
      - Right tail (calls): minimal mid premium among far OTM with K/S0 >= RIGHT_TAIL_MONEYNESS_MIN and price >= MIN_ANCHOR_PREMIUM
      - Left tail (puts): minimal mid premium among far OTM with K/S0 <= LEFT_TAIL_MONEYNESS_MAX and price >= MIN_ANCHOR_PREMIUM
    """
    cands = []
    for o in options:
        strike = o["strike"]; mid = o["mid"]
        if mid is None or strike is None:
            continue
        if mid <= MIN_ANCHOR_PREMIUM:
            continue
        m = strike / S0
        if side == "right":
            if m >= RIGHT_TAIL_MONEYNESS_MIN and o["pc"] == "C":
                cands.append((mid, o))
        else:
            if m <= LEFT_TAIL_MONEYNESS_MAX and o["pc"] == "P":
                cands.append((mid, o))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])  # cheapest valid tail
    return cands[0][1]

def likely_profitable_flags(model: PowerLawOptionsModel,
                            anchor: Dict[str, Any],
                            options: List[Dict[str, Any]],
                            side: str) -> List[Dict[str, Any]]:
    """
    Use model + anchor to score other tail contracts.
    Buy screen:
        - Calls/right tail: model_price >= ask (underpriced ask) -> BUY call
        - Puts/left tail:   model_price >= ask                   -> BUY put
    Also propose simple vertical spread with nearest cheaper favorable leg.

    Returns list of flagged trades with rationale.
    """
    out = []
    K_a, mid_a, bid_a, ask_a = anchor["strike"], anchor["mid"], anchor["bid"], anchor["ask"]
    # Anchor should calibrate λ for calls/right tail; puts use relative formula directly.
    if side == "right":
        try:
            # Prefer geometric calibration if K_a > S0; else use pure right-tail formula
            if K_a > model.S0:
                model.calibrate_lambda_from_geometric_call_anchor(K_a, mid_a)
            else:
                model.calibrate_lambda_from_call_anchor(K_a, mid_a)
        except Exception:
            return out

    # Evaluate peers
    for o in options:
        if o is anchor:
            continue
        K, bid, ask, mid, pc = o["strike"], o["bid"], o["ask"], o["mid"], o["pc"]
        if None in (K, bid, ask, mid) or ask < MIN_BID_ASK_LIQUIDITY:
            continue
        # Require to remain in corresponding tail
        if side == "right" and not (K / model.S0 >= RIGHT_TAIL_MONEYNESS_MIN and pc == "C"):
            continue
        if side == "left" and not (K / model.S0 <= LEFT_TAIL_MONEYNESS_MAX and pc == "P"):
            continue

        # Model price
        try:
            if side == "right":
                # robust relative pricing from anchor (Eq. 27.3)
                model_px = model.call_right_tail_relative(K, K_a, mid_a)
            else:
                model_px = model.put_left_tail_relative(K, K_a, mid_a)  # anchor mid as reference
        except Exception:
            continue

        edge_buy = model_px - ask
        edge_sell = bid - model_px

        if edge_buy > 0:
            out.append({
                "action": "BUY",
                "ticker": o["ticker"],
                "K": K, "pc": pc, "exp": o["exp"],
                "bid": bid, "ask": ask, "mid": mid,
                "model_px": model_px,
                "edge_buy": edge_buy,
                "anchor": (anchor["ticker"], K_a, mid_a),
            })
        elif edge_sell > 0:
            out.append({
                "action": "SELL",
                "ticker": o["ticker"],
                "K": K, "pc": pc, "exp": o["exp"],
                "bid": bid, "ask": ask, "mid": mid,
                "model_px": model_px,
                "edge_sell": edge_sell,
                "anchor": (anchor["ticker"], K_a, mid_a),
            })

    # Attempt a simple vertical spread suggestion (same side)
    # Take top 2 BUYs with different strikes to form a debit spread (right: long lower-K, short higher-K; left: long higher-K, short lower-K).
    buys = [t for t in out if t["action"] == "BUY"]
    if len(buys) >= 2:
        # sort by moneyness appropriate to side
        if side == "right":
            buys.sort(key=lambda x: x["K"])  # lower K is more valuable for calls
            long_leg, short_leg = buys[0], buys[1]
        else:
            buys.sort(key=lambda x: -x["K"])  # higher K is more valuable for puts (left tail)
            long_leg, short_leg = buys[0], buys[1]
        spread_cost = long_leg["ask"] - short_leg["bid"]
        spread_model = long_leg["model_px"] - short_leg["model_px"]
        if spread_model > spread_cost and spread_cost > 0:
            out.append({
                "action": "BUY_SPREAD",
                "long": (long_leg["ticker"], long_leg["K"], long_leg["ask"]),
                "short": (short_leg["ticker"], short_leg["K"], short_leg["bid"]),
                "model_value": spread_model,
                "market_cost": spread_cost,
                "edge": spread_model - spread_cost,
                "side": side
            })
    return out

def screen_ticker(session: blpapi.Session, eq: str) -> Dict[str, Any]:
    exp_target = filter_3m_date(session, eq)
    S0, chain = get_spot_and_chain(session, eq, exp_target)
    if S0 != S0 or S0 <= 0 or not chain:
        return {"ticker": eq, "error": "No spot or chain", "results": []}

    # Pull quotes for chain
    quotes = get_option_quotes(session, chain)
    # Normalize options
    options = []
    for otkr, rec in quotes.items():
        try:
            bid = float(rec.get("BID") or 0.0)
            ask = float(rec.get("ASK") or 0.0)
            mid = float(rec.get("PX_MID") or (0.5 * (bid + ask) if bid>0 and ask>0 else 0.0))
            strike = float(rec.get("OPT_STRIKE_PX") or float('nan'))
            pc = rec.get("OPT_PUT_CALL")
            exp = rec.get("OPT_EXPIRE_DT")
            if pc in ("Put", "P"): pc = "P"
            elif pc in ("Call", "C"): pc = "C"
            else: continue
            options.append({
                "ticker": otkr, "bid": bid, "ask": ask, "mid": mid,
                "strike": strike, "pc": pc, "exp": exp
            })
        except Exception:
            continue

    # Partition by side using moneyness filters
    calls_right = [o for o in options if o["pc"] == "C" and o["strike"] / S0 >= RIGHT_TAIL_MONEYNESS_MIN]
    puts_left  = [o for o in options if o["pc"] == "P" and o["strike"] / S0 <= LEFT_TAIL_MONEYNESS_MAX]

    # Pick anchors
    anchor_call = pick_anchor(calls_right, side="right", S0=S0)
    anchor_put  = pick_anchor(puts_left,  side="left",  S0=S0)

    # Build model
    model = PowerLawOptionsModel(alpha=ALPHA_DEFAULT, S0=S0, t=TARGET_TENOR_DAYS/365.0)

    flagged = []
    if anchor_call:
        flagged += likely_profitable_flags(model, anchor_call, calls_right, side="right")
    if anchor_put:
        # For puts we use relative formula; no lambda calibration required
        flagged += likely_profitable_flags(model, anchor_put, puts_left, side="left")

    # Rank by absolute edge
    for f in flagged:
        f["edge"] = f.get("edge_buy", 0.0) + f.get("edge_sell", 0.0) + f.get("edge", 0.0)
    flagged.sort(key=lambda x: -abs(x.get("edge", 0.0)))

    return {
        "ticker": eq,
        "spot": S0,
        "expiry_hint": exp_target,
        "anchor_call": anchor_call,
        "anchor_put": anchor_put,
        "results": flagged[:12],  # top ideas
    }

# ---------------------------------------------------------
# Pretty print
# ---------------------------------------------------------
def print_trade_sheet(report: Dict[str, Any]) -> None:
    hdr = f"\n=== {report['ticker']} ===  Spot={report.get('spot'):.4f}  TargetExp~{report.get('expiry_hint')}"
    print(hdr)
    if report.get("anchor_call"):
        ac = report["anchor_call"]
        print(f"  Anchor CALL: {ac['ticker']} K={ac['strike']} mid={ac['mid']} bid/ask={ac['bid']}/{ac['ask']}")
    if report.get("anchor_put"):
        ap = report["anchor_put"]
        print(f"  Anchor PUT : {ap['ticker']} K={ap['strike']} mid={ap['mid']} bid/ask={ap['bid']}/{ap['ask']}")

    if not report["results"]:
        print("  No likely-profitable tail ideas under current filters.")
        return

    for r in report["results"]:
        if r["action"] in ("BUY", "SELL"):
            side = "CALL" if r["pc"] == "C" else "PUT"
            edg = r.get("edge_buy", r.get("edge_sell", 0.0))
            print(f"  {r['action']:4s} {side}  {r['ticker']}  K={r['K']:.2f}  exp={r['exp']}  "
                  f"bid/ask={r['bid']:.2f}/{r['ask']:.2f}  model={r['model_px']:.2f}  edge={edg:.2f}  "
                  f"(anchor={r['anchor'][0]}, Ka={r['anchor'][1]}, mid={r['anchor'][2]:.2f})")
        elif r["action"] == "BUY_SPREAD":
            long_tkr, long_K, long_ask = r["long"]
            short_tkr, short_K, short_bid = r["short"]
            print(f"  BUY_SPREAD {r['side'].upper()}  long:{long_tkr} K={long_K:.2f} ask={long_ask:.2f}  "
                  f"short:{short_tkr} K={short_K:.2f} bid={short_bid:.2f}  "
                  f"model={r['model_value']:.2f}  mkt_cost={r['market_cost']:.2f}  edge={r['edge']:.2f}")

# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():
    session = start_session()
    try:
        for eq in TICKERS:
            report = screen_ticker(session, eq)
            print_trade_sheet(report)
    finally:
        session.stop()

if __name__ == "__main__":
    main()
