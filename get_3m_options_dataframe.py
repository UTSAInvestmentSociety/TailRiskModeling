#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3M Options Chain Extractor using a custom BloombergSession context manager.

- Implements Option A: a context manager wrapper around blpapi.Session
- Finds the expiry closest to ~90 calendar days
- Pulls option chain tickers (calls & puts) for that expiry
- Fetches quotes/greeks and normalizes into a tidy DataFrame
"""

import sys
import math
import datetime as dt
from typing import List, Dict, Any, Optional

import blpapi
import pandas as pd

# -----------------------------
# Config
# -----------------------------
HOST = "localhost"
PORT = 8194
TARGET_TENOR_DAYS = 90
CHAIN_POINTS = 400
UNDERLIER = "MU US 10/31/25 P187.5 Equity"   # change as needed

OPT_FIELDS = [
    "OPT_EXPIRE_DT", "OPT_STRIKE_PX", "OPT_PUT_CALL",
    "PX_BID", "PX_ASK", "PX_MID", "PX_LAST",
    "IMPL_VOLATILITY", "DELTA_MID", "GAMMA_MID", "THETA_MID", "VEGA_MID",
    "OPT_UNDL_PX", "PX_VOLUME", "OPEN_INT"
]

# -----------------------------
# Utilities
# -----------------------------
def to_number(x) -> float:
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if s in ("", "N.A.", "NA", "N/A", "—", "-", "NaN"):
            return float("nan")
        try:
            return float(s.replace(",", ""))
        except Exception:
            return float("nan")
    return float("nan")

def parse_bbg_date(val) -> Optional[dt.date]:
    if val is None or val != val:
        return None
    if isinstance(val, dt.date):
        return val
    try:
        return val.date()
    except Exception:
        pass
    for fmt_ in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%Y%m%d"):
        try:
            return dt.datetime.strptime(str(val), fmt_).date()
        except Exception:
            continue
    return None

# -----------------------------
# Context manager (Option A)
# -----------------------------
class BloombergSession:
    def __init__(self, host: str = HOST, port: int = PORT):
        self._opts = blpapi.SessionOptions()
        self._opts.setServerHost(host)
        self._opts.setServerPort(port)
        self._session: Optional[blpapi.Session] = None

    def __enter__(self) -> blpapi.Session:
        self._session = blpapi.Session(self._opts)
        if not self._session.start():
            raise RuntimeError("Failed to start Bloomberg session.")
        if not self._session.openService("//blp/refdata"):
            raise RuntimeError("Failed to open //blp/refdata service.")
        return self._session

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._session is not None:
            self._session.stop()

# -----------------------------
# Bloomberg helpers
# -----------------------------
def _send_request(session: blpapi.Session, request: blpapi.Request):
    session.sendRequest(request)
    msgs = []
    while True:
        ev = session.nextEvent()
        for msg in ev:
            if ev.eventType() in (blpapi.Event.PARTIAL_RESPONSE, blpapi.Event.RESPONSE):
                msgs.append(msg)
        if ev.eventType() == blpapi.Event.RESPONSE:
            break
    return msgs

def bbg_reference(session: blpapi.Session, tickers_fields: Dict[str, List[str]]) -> Dict[str, Dict[str, Any]]:
    """ReferenceDataRequest → {security: {field: value}}."""
    svc = session.getService("//blp/refdata")
    req = svc.createRequest("ReferenceDataRequest")
    added = set()
    for sec, flist in tickers_fields.items():
        req.getElement("securities").appendValue(sec)
        for f in flist:
            if f and f not in added:
                req.getElement("fields").appendValue(f)
                added.add(f)
    msgs = _send_request(session, req)
    out: Dict[str, Dict[str, Any]] = {}
    for msg in msgs:
        if msg.messageType() != blpapi.Name("ReferenceDataResponse"):
            continue
        if not msg.hasElement("securityData"):
            continue
        sec_data = msg.getElement("securityData")
        for s in sec_data.values():
            sec = s.getElementAsString("security")
            rec: Dict[str, Any] = {}
            if s.hasElement("fieldData"):
                fd = s.getElement("fieldData")
                for f in tickers_fields.get(sec, []):
                    if f and fd.hasElement(f):
                        try:
                            rec[f] = fd.getElement(f).getValue()
                        except Exception:
                            rec[f] = None
            out[sec] = rec
    return out

# -----------------------------
# Option chain utilities
# -----------------------------
def list_option_expiries(session: blpapi.Session, underlier: str) -> List[dt.date]:
    data = bbg_reference(session, {underlier: ["OPT_EXPIRE_DT_LIST"]})
    raw = data.get(underlier, {}).get("OPT_EXPIRE_DT_LIST")
    out: List[dt.date] = []
    if raw is None:
        return out
    # Try vector-like first
    try:
        for i in range(raw.numValues()):
            out.append(parse_bbg_date(raw.getValue(i)))
        return [d for d in out if isinstance(d, dt.date)]
    except Exception:
        pass
    # Fallback to list
    if isinstance(raw, list):
        for v in raw:
            out.append(parse_bbg_date(v))
        return [d for d in out if isinstance(d, dt.date)]
    # Single value?
    d = parse_bbg_date(raw)
    return [d] if isinstance(d, dt.date) else []

def closest_expiry(expiries: List[dt.date], target_days: int = TARGET_TENOR_DAYS) -> Optional[dt.date]:
    if not expiries:
        return None
    target = dt.date.today() + dt.timedelta(days=target_days)
    return min(expiries, key=lambda d: abs((d - target).days))

def option_chain_for_expiry(session: blpapi.Session, underlier: str, expiry: dt.date) -> List[str]:
    """Ask Bloomberg to enumerate listed options for a specific expiry (calls & puts)."""
    svc = session.getService("//blp/refdata")
    req = svc.createRequest("ReferenceDataRequest")
    req.getElement("securities").appendValue(underlier)
    req.getElement("fields").appendValue("CHAIN_TICKERS")

    ovs = req.getElement("overrides")
    ov = ovs.appendElement(); ov.setElement("fieldId", "CHAIN_PUT_CALL_TYPE_OVRD"); ov.setElement("value", "A")
    ov = ovs.appendElement(); ov.setElement("fieldId", "CHAIN_EXP_DT_OVRD"); ov.setElement("value", expiry.strftime("%Y%m%d"))
    ov = ovs.appendElement(); ov.setElement("fieldId", "CHAIN_POINTS"); ov.setElement("value", str(CHAIN_POINTS))
    ov = ovs.appendElement(); ov.setElement("fieldId", "CHAIN_INCLUDE_NONTRADED_OVRD"); ov.setElement("value", "Y")

    msgs = _send_request(session, req)
    tickers: List[str] = []
    for msg in msgs:
        if msg.messageType() != blpapi.Name("ReferenceDataResponse"):
            continue
        if not msg.hasElement("securityData"):
            continue
        sdata = msg.getElement("securityData")
        for rec in sdata.values():
            if not rec.hasElement("fieldData"):
                continue
            fd = rec.getElement("fieldData")
            if not fd.hasElement("CHAIN_TICKERS"):
                continue
            blob = fd.getElement("CHAIN_TICKERS")
            try:
                for i in range(blob.numValues()):
                    tickers.append(blob.getValueAsString(i))
                continue
            except Exception:
                pass
            if isinstance(blob, list):
                tickers += [x for x in blob if isinstance(x, str)]
            else:
                try:
                    tickers.append(str(blob))
                except Exception:
                    pass
    return sorted(set([t for t in tickers if isinstance(t, str)]))

def fetch_option_quotes(session: blpapi.Session, opt_tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not opt_tickers:
        return out
    batch = 300
    for i in range(0, len(opt_tickers), batch):
        chunk = opt_tickers[i:i+batch]
        res = bbg_reference(session, {t: OPT_FIELDS for t in chunk})
        out.update(res)
    return out

# -----------------------------
# Main API
# -----------------------------
def get_3m_options_dataframe(underlier: str = UNDERLIER) -> pd.DataFrame:
    with BloombergSession(HOST, PORT) as session:
        expiries = list_option_expiries(session, underlier)
        exp = closest_expiry(expiries, TARGET_TENOR_DAYS)
        if not exp:
            raise RuntimeError(f"No option expiries for {underlier}")

        chain = option_chain_for_expiry(session, underlier, exp)
        if not chain:
            raise RuntimeError(f"No chain tickers for {underlier} @ {exp}")

        quotes = fetch_option_quotes(session, chain)

    rows = []
    for opt, rec in quotes.items():
        if not rec:
            continue
        rows.append({
            "option": opt,
            "underlier": underlier,
            "expiry": parse_bbg_date(rec.get("OPT_EXPIRE_DT")),
            "put_call": rec.get("OPT_PUT_CALL"),
            "strike": to_number(rec.get("OPT_STRIKE_PX")),
            "bid": to_number(rec.get("PX_BID")),
            "ask": to_number(rec.get("PX_ASK")),
            "mid": to_number(rec.get("PX_MID")),
            "last": to_number(rec.get("PX_LAST")),
            "impl_vol": to_number(rec.get("IMPL_VOLATILITY")),
            "delta": to_number(rec.get("DELTA_MID")),
            "gamma": to_number(rec.get("GAMMA_MID")),
            "theta": to_number(rec.get("THETA_MID")),
            "vega": to_number(rec.get("VEGA_MID")),
            "und_px": to_number(rec.get("OPT_UNDL_PX")),
            "volume": to_number(rec.get("PX_VOLUME")),
            "open_int": to_number(rec.get("OPEN_INT")),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Empty option quote set returned.")

    # Basic clean / sort
    if "expiry" in df.columns:
        df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce").dt.date
    for col in ["strike","bid","ask","mid","last","impl_vol","delta","gamma","theta","vega","und_px","volume","open_int"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values(["strike","put_call"], kind="mergesort").reset_index(drop=True)

    return df

# -----------------------------
# Entry
# -----------------------------
if __name__ == "__main__":
    try:
        df = get_3m_options_dataframe(UNDERLIER)
        print(df.head(20))
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
