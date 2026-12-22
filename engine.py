from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PKT_TZ = ZoneInfo("Asia/Karachi")

_OKX_HOST = "www.okx" + ".com"
_GATE_HOST = "api.gateio" + ".ws"
_MEXC_HOST = "api.mexc" + ".com"

OKX_TICKERS_URL = f"https://{_OKX_HOST}/api/v5/market/tickers"
OKX_CANDLES_URL = f"https://{_OKX_HOST}/api/v5/market/candles"
GATE_TICKERS_URL = f"https://{_GATE_HOST}/api/v4/futures/usdt/tickers"
GATE_CANDLES_URL = f"https://{_GATE_HOST}/api/v4/futures/usdt/candlesticks"
MEXC_KLINES_URL = f"https://{_MEXC_HOST}/api/v3/klines"

DEFAULT_SMC_COINS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT",
    "ADAUSDT", "AVAXUSDT", "SUIUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT",
    "PEPEUSDT", "SHIBUSDT", "WIFUSDT", "ARBUSDT", "OPUSDT", "NEARUSDT",
    "APTUSDT", "INJUSDT", "RENDERUSDT", "FETUSDT", "TONUSDT", "ATOMUSDT",
    "UNIUSDT", "FILUSDT", "TIAUSDT", "SEIUSDT", "JUPUSDT", "AAVEUSDT",
]

def fmt_price(val: float) -> str:
    """Formats crypto prices cleanly with full precision and no truncation."""
    if val is None or val == 0:
        return "-"
    av = abs(val)
    if av >= 1000:
        return f"{val:,.2f}"
    if av >= 1:
        return f"{val:.4f}".rstrip("0").rstrip(".")
    if av >= 0.01:
        return f"{val:.6f}".rstrip("0").rstrip(".")
    return f"{val:.8f}".rstrip("0").rstrip(".")

def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=1,
        backoff_factor=0.15,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=24, pool_maxsize=24)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 SMC-Institutional-Bot/7.0"})
    return session

def fetch_top_liquid_usdt_pairs(limit: int = 120) -> List[str]:
    """
    Fetches the top N highest-volume USDT perpetual swap pairs from OKX (or Gate.io fallback)
    so the scanner continuously finds coins already sitting at institutional entry zones.
    """
    session = make_session()
    try:
        r = session.get(OKX_TICKERS_URL, params={"instType": "SWAP"}, timeout=7)
        if r.status_code == 200:
            rows = r.json().get("data", [])
            usdt_rows = []
            for item in rows:
                inst_id = str(item.get("instId", ""))
                if inst_id.endswith("-USDT-SWAP"):
                    base = inst_id.replace("-USDT-SWAP", "")
                    if not base.isalnum():
                        continue
                    try:
                        vol_usdt = float(item.get("volCcy24h", 0)) * float(item.get("last", 0))
                    except Exception:
                        vol_usdt = 0.0
                    usdt_rows.append((f"{base}USDT", vol_usdt))
            usdt_rows.sort(key=lambda x: x[1], reverse=True)
            if len(usdt_rows) >= 40:
                return [sym for sym, _ in usdt_rows[:limit]]
    except Exception:
        pass

    try:
        r = session.get(GATE_TICKERS_URL, timeout=7)
        if r.status_code == 200:
            rows = r.json()
            if isinstance(rows, list):
                gate_rows = []
                for item in rows:
                    c = str(item.get("contract", ""))
                    if c.endswith("_USDT"):
                        sym = c.replace("_USDT", "USDT")
                        try:
                            vol = float(item.get("volume_24h_quote", 0))
                        except Exception:
                            vol = 0.0
                        gate_rows.append((sym, vol))
                gate_rows.sort(key=lambda x: x[1], reverse=True)
                if len(gate_rows) >= 40:
                    return [sym for sym, _ in gate_rows[:limit]]
    except Exception:
        pass

    return DEFAULT_SMC_COINS

def fetch_klines(session: requests.Session, symbol: str, interval: str = "1h", limit: int = 210) -> pd.DataFrame:
    base_coin = symbol[:-4] if symbol.endswith("USDT") else symbol

    # 1. OKX Perpetual Swap Public API
    okx_map = {"15m": "15m", "1h": "1H", "4h": "4H", "1d": "1D"}
    okx_inst = f"{base_coin}-USDT-SWAP"
    try:
        r = session.get(
            OKX_CANDLES_URL,
            params={"instId": okx_inst, "bar": okx_map.get(interval, "1H"), "limit": str(min(limit, 300))},
            timeout=5,
        )
        if r.status_code == 200:
            rows = r.json().get("data", [])
            if len(rows) >= 60:
                rows = list(reversed(rows))
                df = pd.DataFrame(
                    rows,
                    columns=["open_time", "open", "high", "low", "close", "volume", "volCcy", "volCcyQuote", "confirm"],
                )
                for c in ["open", "high", "low", "close", "volume"]:
                    df[c] = df[c].astype(float)
                df["open_time"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms", utc=True).dt.tz_convert(PKT_TZ)
                return df[["open_time", "open", "high", "low", "close", "volume"]]
    except Exception:
        pass

    # 2. Gate.io Futures Public API Fallback
    gate_contract = f"{base_coin}_USDT"
    try:
        r = session.get(
            GATE_CANDLES_URL,
            params={"contract": gate_contract, "interval": interval, "limit": min(limit, 200)},
            timeout=5,
        )
        if r.status_code == 200:
            rows = r.json()
            if isinstance(rows, list) and len(rows) >= 60:
                df = pd.DataFrame(rows)
                df["open_time"] = pd.to_datetime(df["t"].astype(np.int64), unit="s", utc=True).dt.tz_convert(PKT_TZ)
                df["open"] = df["o"].astype(float)
                df["high"] = df["h"].astype(float)
                df["low"] = df["l"].astype(float)
                df["close"] = df["c"].astype(float)
                df["volume"] = df["v"].astype(float)
                return df[["open_time", "open", "high", "low", "close", "volume"]]
    except Exception:
        pass

    # 3. MEXC Public API Fallback
    mexc_map = {"15m": "15m", "1h": "60m", "4h": "4h", "1d": "1d"}
    try:
        r = session.get(
            MEXC_KLINES_URL,
            params={"symbol": symbol, "interval": mexc_map.get(interval, "60m"), "limit": min(limit, 200)},
            timeout=5,
        )
        if r.status_code == 200:
            raw = r.json()
            if isinstance(raw, list) and len(raw) >= 60:
                df = pd.DataFrame(
                    raw,
                    columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_vol"],
                )
                for c in ["open", "high", "low", "close", "volume"]:
                    df[c] = df[c].astype(float)
                df["open_time"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms", utc=True).dt.tz_convert(PKT_TZ)
                return df[["open_time", "open", "high", "low", "close", "volume"]]
    except Exception:
        pass

    return pd.DataFrame()

def find_fractal_pivots(df: pd.DataFrame, left: int = 2, right: int = 2) -> List[Dict[str, Any]]:
    pivots: List[Dict[str, Any]] = []
    highs = df["high"].values
    lows = df["low"].values
    n = len(df) - 1

    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        if highs[i] == np.max(win_h) and np.sum(win_h == highs[i]) == 1:
            pivots.append({"idx": i, "type": "HIGH", "price": float(highs[i])})
        elif lows[i] == np.min(win_l) and np.sum(win_l == lows[i]) == 1:
            pivots.append({"idx": i, "type": "LOW", "price": float(lows[i])})

    cleaned: List[Dict[str, Any]] = []
    for p in pivots:
        if not cleaned:
            cleaned.append(p)
        elif cleaned[-1]["type"] == p["type"]:
            if p["type"] == "HIGH" and p["price"] > cleaned[-1]["price"]:
                cleaned[-1] = p
            elif p["type"] == "LOW" and p["price"] < cleaned[-1]["price"]:
                cleaned[-1] = p
        else:
            cleaned.append(p)
    return cleaned

def get_4h_context(session: requests.Session, symbol: str, df_4h_override: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    df4 = df_4h_override if (df_4h_override is not None and not df_4h_override.empty) else fetch_klines(session, symbol, interval="4h", limit=210)
    if df4.empty or len(df4) < 60:
        return {"bias": "NEUTRAL", "ext_highs": [], "ext_lows": []}

    closes = df4["close"]
    ema50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(closes.ewm(span=min(200, len(df4)), adjust=False).mean().iloc[-1])
    last_close = float(closes.iloc[-1])

    if (last_close > ema50 and ema50 >= ema200) or (last_close > ema200 and last_close > ema50):
        bias = "BULLISH"
    elif (last_close < ema50 and ema50 <= ema200) or (last_close < ema200 and last_close < ema50):
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"

    pivs_4h = find_fractal_pivots(df4, left=3, right=3)
    ext_highs = sorted([p["price"] for p in pivs_4h if p["type"] == "HIGH"])
    ext_lows = sorted([p["price"] for p in pivs_4h if p["type"] == "LOW"], reverse=True)
    return {"bias": bias, "ext_highs": ext_highs, "ext_lows": ext_lows}

def compute_volume_poc(df: pd.DataFrame, start_idx: int, end_idx: int, bins: int = 28) -> Optional[float]:
    """
    Computes Fixed-Range Volume Profile Point of Control (PoC) — the exact price
    with highest traded volume across an impulse or accumulation range (Videos 6, 9, 10).
    """
    sub = df.iloc[max(0, start_idx) : min(len(df), end_idx + 1)]
    if len(sub) < 4:
        return None
    lo = float(sub["low"].min())
    hi = float(sub["high"].max())
    if hi <= lo:
        return None

    edges = np.linspace(lo, hi, bins + 1)
    vol_hist = np.zeros(bins, dtype=float)
    typical = (sub["high"].values + sub["low"].values + sub["close"].values) / 3.0
    vols = sub["volume"].values

    bin_idxs = np.clip(np.digitize(typical, edges) - 1, 0, bins - 1)
    for b, v in zip(bin_idxs, vols):
        vol_hist[b] += float(v)

    max_b = int(np.argmax(vol_hist))
    return float((edges[max_b] + edges[max_b + 1]) / 2.0)


def find_deep_fvgs_and_ob(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    direction: str,
    fib_618: float,
    fib_786: float,
) -> tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Finds Fair Value Gaps (FVG) + Order Block (last opposite-colored candle before displacement)
    overlapping the 0.618-0.786 Golden Pocket (Video 1 & Video 11).
    """
    fvgs: List[Dict[str, Any]] = []
    lo_bound = min(fib_618, fib_786)
    hi_bound = max(fib_618, fib_786)

    for i in range(max(1, start_idx), min(len(df) - 2, end_idx + 1)):
        c_prev = df.iloc[i - 1]
        c_next = df.iloc[i + 1]

        if direction == "LONG":
            if float(c_next["low"]) > float(c_prev["high"]):
                gap_low = float(c_prev["high"])
                gap_high = float(c_next["low"])
                overlaps_gp = (gap_low <= hi_bound * 1.005) and (gap_high >= lo_bound * 0.995)
                is_deep = gap_high <= max(fib_618 * 1.008, lo_bound)
                if overlaps_gp or is_deep:
                    fvgs.append({
                        "idx": i,
                        "low": gap_low,
                        "high": gap_high,
                        "mid": (gap_low + gap_high) / 2.0,
                        "overlaps_gp": overlaps_gp,
                    })
        else:
            if float(c_next["high"]) < float(c_prev["low"]):
                gap_low = float(c_next["high"])
                gap_high = float(c_prev["low"])
                overlaps_gp = (gap_high >= lo_bound * 0.995) and (gap_low <= hi_bound * 1.005)
                is_deep = gap_low >= min(fib_618 * 0.992, hi_bound)
                if overlaps_gp or is_deep:
                    fvgs.append({
                        "idx": i,
                        "low": gap_low,
                        "high": gap_high,
                        "mid": (gap_low + gap_high) / 2.0,
                        "overlaps_gp": overlaps_gp,
                    })

    ob_zone: Optional[Dict[str, Any]] = None
    search_end = fvgs[-1]["idx"] if fvgs else min(len(df) - 2, start_idx + 4)
    for j in range(search_end, max(0, start_idx - 2) - 1, -1):
        row = df.iloc[j]
        if direction == "LONG" and float(row["close"]) < float(row["open"]):
            ob_zone = {"idx": j, "low": float(row["low"]), "high": float(row["high"])}
            break
        if direction == "SHORT" and float(row["close"]) > float(row["open"]):
            ob_zone = {"idx": j, "low": float(row["low"]), "high": float(row["high"])}
            break

    return fvgs, ob_zone
def _select_external_liquidity_tp(
    direction: str,
    entry_price: float,
    sl_price: float,
    imp_extreme: float,
    ltf_pivots: List[Dict[str, Any]],
    htf_ext_levels: List[float],
    min_rr: float = 2.0,
) -> tuple[float, str]:
    """
    Targets the next unmitigated External Liquidity Swing (major prior swing high/low on LTF or 4H)
    beyond the local BOS impulse—producing high-R:R swing targets without arbitrary TP guesses.
    """
    risk_dist = abs(entry_price - sl_price)
    min_tp_dist = max(risk_dist * min_rr, abs(imp_extreme - entry_price) * 1.12)
    max_tp_dist = risk_dist * 9.0

    candidates: List[tuple[float, str]] = []

    if direction == "LONG":
        for p in ltf_pivots:
            if p["type"] == "HIGH" and p["price"] > imp_extreme * 1.003:
                candidates.append((float(p["price"]), "LTF External Swing High"))
        for lvl in htf_ext_levels:
            if lvl > imp_extreme * 1.003:
                candidates.append((float(lvl), "4H External Liquidity High"))

        candidates.sort(key=lambda x: x[0])
        for price_lvl, label in candidates:
            dist = price_lvl - entry_price
            if min_tp_dist <= dist <= max_tp_dist:
                return price_lvl, label

        leg = max(imp_extreme - sl_price, risk_dist)
        ext_target = round(imp_extreme + 0.618 * leg, 8)
        if ext_target - entry_price < risk_dist * min_rr:
            ext_target = round(imp_extreme + 1.0 * leg, 8)
        return ext_target, "Fib -0.618 External Expansion"

    else:
        for p in ltf_pivots:
            if p["type"] == "LOW" and p["price"] < imp_extreme * 0.997:
                candidates.append((float(p["price"]), "LTF External Swing Low"))
        for lvl in htf_ext_levels:
            if lvl < imp_extreme * 0.997:
                candidates.append((float(lvl), "4H External Liquidity Low"))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for price_lvl, label in candidates:
            dist = entry_price - price_lvl
            if min_tp_dist <= dist <= max_tp_dist:
                return price_lvl, label

        leg = max(sl_price - imp_extreme, risk_dist)
        ext_target = round(imp_extreme - 0.618 * leg, 8)
        if entry_price - ext_target < risk_dist * min_rr:
            ext_target = round(imp_extreme - 1.0 * leg, 8)
        return ext_target, "Fib -0.618 External Expansion"


def _check_inducement_sweep(
    df: pd.DataFrame,
    imp_extreme_idx: int,
    direction: str,
    zone_top: float,
    zone_bot: float,
) -> bool:
    """
    Checks if price created an internal pullback swing (Inducement / Liquidity) in front
    of the FVG/Golden Pocket and swept it into the entry zone (Video 11).
    """
    n_closed = len(df) - 1
    if n_closed - imp_extreme_idx < 4:
        return False

    sub_pivots = find_fractal_pivots(df.iloc[imp_extreme_idx : n_closed + 1], left=1, right=1)
    if direction == "LONG":
        idm_lows = [p["price"] for p in sub_pivots if p["type"] == "LOW" and p["price"] > zone_top]
        if not idm_lows:
            return False
        recent_low = float(df["low"].iloc[max(imp_extreme_idx + 1, n_closed - 5) : n_closed + 1].min())
        return recent_low < min(idm_lows)
    else:
        idm_highs = [p["price"] for p in sub_pivots if p["type"] == "HIGH" and p["price"] < zone_bot]
        if not idm_highs:
            return False
        recent_high = float(df["high"].iloc[max(imp_extreme_idx + 1, n_closed - 5) : n_closed + 1].max())
        return recent_high > max(idm_highs)


def detect_smc_choch_bos_fib(
    df: pd.DataFrame,
    pivot_bars: int = 2,
    htf_ctx: Optional[Dict[str, Any]] = None,
    min_rr: float = 2.0,
) -> Dict[str, Any]:
    """
    Model 1: CHoCH + BOS + Inducement Liquidity + 0.618-0.786 Fib + FVG/OB + Volume PoC.
    """
    if df.empty or len(df) < 70:
        return {"valid": False}

    pivots = find_fractal_pivots(df, left=pivot_bars, right=pivot_bars)
    if len(pivots) < 6:
        return {"valid": False}

    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    live_price = float(closes[-1])
    n_closed = len(df) - 1
    htf_ctx = htf_ctx or {"bias": "NEUTRAL", "ext_highs": [], "ext_lows": []}

    for k in range(len(pivots) - 4, 1, -1):
        p0, p1, p2, p3, p4 = pivots[k - 1], pivots[k], pivots[k + 1], pivots[k + 2], pivots[k + 3]

        # CASE A: BULLISH CHoCH -> BOS -> PULLBACK TO GOLDEN POCKET + FVG/OB/PoC
        if (
            p0["type"] == "HIGH"
            and p1["type"] == "LOW"
            and p2["type"] == "HIGH"
            and p3["type"] == "LOW"
            and p4["type"] == "HIGH"
            and p0["price"] > p2["price"]
            and p1["price"] > p3["price"]
            and p4["price"] > p2["price"]
        ):
            choch_level = p2["price"]
            bos_level = p4["price"]

            choch_close_idx = next((idx for idx in range(p3["idx"] + 1, p4["idx"] + 1) if closes[idx] > choch_level), None)
            if choch_close_idx is None:
                continue

            bos_close_idx = next((idx for idx in range(p4["idx"] + 1, n_closed) if closes[idx] > bos_level), None)
            if bos_close_idx is None or (n_closed - bos_close_idx) > 48:
                continue

            rel_peak = int(np.argmax(highs[p4["idx"] : n_closed]))
            imp_high_idx = p4["idx"] + rel_peak
            if (n_closed - 1 - imp_high_idx) < 2:
                continue

            imp_high = float(highs[imp_high_idx])
            imp_low = float(p3["price"])
            imp_low_idx = int(p3["idx"])
            leg_range = imp_high - imp_low
            if leg_range / max(imp_low, 1e-12) < 0.015:
                continue

            fib_500 = imp_high - 0.500 * leg_range
            fib_618 = imp_high - 0.618 * leg_range
            fib_705 = imp_high - 0.705 * leg_range
            fib_786 = imp_high - 0.786 * leg_range

            if float(np.min(closes[imp_high_idx + 1 : n_closed])) < fib_786:
                continue

            deep_fvgs, ob_zone = find_deep_fvgs_and_ob(df, imp_low_idx, imp_high_idx, "LONG", fib_618, fib_786)
            chosen_fvg = deep_fvgs[-1] if deep_fvgs else None
            poc_lvl = compute_volume_poc(df, imp_low_idx, imp_high_idx)
            poc_in_gp = poc_lvl is not None and (fib_786 * 0.995 <= poc_lvl <= fib_618 * 1.005)

            if chosen_fvg:
                entry_price = round((fib_618 * 0.45) + (chosen_fvg["high"] * 0.55), 8)
                if poc_in_gp and poc_lvl is not None:
                    entry_price = round((entry_price * 0.65) + (poc_lvl * 0.35), 8)
                entry_price = min(max(entry_price, fib_786), fib_618 * 1.003)
                zone_top = max(fib_618, chosen_fvg["high"])
                zone_bot = min(fib_786, chosen_fvg["low"])
            else:
                entry_price = round((fib_618 * 0.65) + (poc_lvl * 0.35), 8) if (poc_in_gp and poc_lvl) else fib_618
                zone_top = fib_618
                zone_bot = fib_786

            sl_base = min(fib_786, zone_bot, ob_zone["low"] if ob_zone else fib_786)
            sl_price = round(sl_base * 0.9965, 8)
            if entry_price <= sl_price or live_price <= sl_price:
                continue

            prior_pivots = [p for p in pivots if p["idx"] < imp_low_idx]
            tp_price, tp_label = _select_external_liquidity_tp(
                "LONG", entry_price, sl_price, imp_high, prior_pivots, htf_ctx.get("ext_highs", []), min_rr
            )
            if tp_price <= max(live_price * 1.005, imp_high):
                continue

            has_idm = _check_inducement_sweep(df, imp_high_idx, "LONG", zone_top, zone_bot)
            return {
                "valid": True,
                "model": "BOS + Fib + FVG/OB",
                "direction": "LONG",
                "choch_level": choch_level,
                "bos_level": bos_level,
                "imp_low": imp_low,
                "imp_high": imp_high,
                "fib_500": fib_500,
                "fib_618": fib_618,
                "fib_705": fib_705,
                "fib_786": fib_786,
                "fvg": chosen_fvg,
                "ob": ob_zone,
                "poc": poc_lvl if poc_in_gp else None,
                "has_idm": has_idm,
                "zone_top": zone_top,
                "zone_bot": zone_bot,
                "entry": entry_price,
                "sl": sl_price,
                "tp": tp_price,
                "tp_label": tp_label,
                "live_price": live_price,
            }
        # CASE B: BEARISH CHoCH -> BOS -> PULLBACK TO GOLDEN POCKET + FVG/OB/PoC
        if (
            p0["type"] == "LOW"
            and p1["type"] == "HIGH"
            and p2["type"] == "LOW"
            and p3["type"] == "HIGH"
            and p4["type"] == "LOW"
            and p0["price"] < p2["price"]
            and p1["price"] < p3["price"]
            and p4["price"] < p2["price"]
        ):
            choch_level = p2["price"]
            bos_level = p4["price"]

            choch_close_idx = next((idx for idx in range(p3["idx"] + 1, p4["idx"] + 1) if closes[idx] < choch_level), None)
            if choch_close_idx is None:
                continue

            bos_close_idx = next((idx for idx in range(p4["idx"] + 1, n_closed) if closes[idx] < bos_level), None)
            if bos_close_idx is None or (n_closed - bos_close_idx) > 48:
                continue

            rel_trough = int(np.argmin(lows[p4["idx"] : n_closed]))
            imp_low_idx = p4["idx"] + rel_trough
            if (n_closed - 1 - imp_low_idx) < 2:
                continue

            imp_low = float(lows[imp_low_idx])
            imp_high = float(p3["price"])
            imp_high_idx = int(p3["idx"])
            leg_range = imp_high - imp_low
            if leg_range / max(imp_low, 1e-12) < 0.015:
                continue

            fib_500 = imp_low + 0.500 * leg_range
            fib_618 = imp_low + 0.618 * leg_range
            fib_705 = imp_low + 0.705 * leg_range
            fib_786 = imp_low + 0.786 * leg_range

            if float(np.max(closes[imp_low_idx + 1 : n_closed])) > fib_786:
                continue

            deep_fvgs, ob_zone = find_deep_fvgs_and_ob(df, imp_high_idx, imp_low_idx, "SHORT", fib_618, fib_786)
            chosen_fvg = deep_fvgs[-1] if deep_fvgs else None
            poc_lvl = compute_volume_poc(df, imp_high_idx, imp_low_idx)
            poc_in_gp = poc_lvl is not None and (fib_618 * 0.995 <= poc_lvl <= fib_786 * 1.005)

            if chosen_fvg:
                entry_price = round((fib_618 * 0.45) + (chosen_fvg["low"] * 0.55), 8)
                if poc_in_gp and poc_lvl is not None:
                    entry_price = round((entry_price * 0.65) + (poc_lvl * 0.35), 8)
                entry_price = max(min(entry_price, fib_786), fib_618 * 0.997)
                zone_top = max(fib_786, chosen_fvg["high"])
                zone_bot = min(fib_618, chosen_fvg["low"])
            else:
                entry_price = round((fib_618 * 0.65) + (poc_lvl * 0.35), 8) if (poc_in_gp and poc_lvl) else fib_618
                zone_top = fib_786
                zone_bot = fib_618

            sl_base = max(fib_786, zone_top, ob_zone["high"] if ob_zone else fib_786)
            sl_price = round(sl_base * 1.0035, 8)
            if entry_price >= sl_price or live_price >= sl_price:
                continue

            prior_pivots = [p for p in pivots if p["idx"] < imp_high_idx]
            tp_price, tp_label = _select_external_liquidity_tp(
                "SHORT", entry_price, sl_price, imp_low, prior_pivots, htf_ctx.get("ext_lows", []), min_rr
            )
            if tp_price >= min(live_price * 0.995, imp_low):
                continue

            has_idm = _check_inducement_sweep(df, imp_low_idx, "SHORT", zone_top, zone_bot)
            return {
                "valid": True,
                "model": "BOS + Fib + FVG/OB",
                "direction": "SHORT",
                "choch_level": choch_level,
                "bos_level": bos_level,
                "imp_low": imp_low,
                "imp_high": imp_high,
                "fib_500": fib_500,
                "fib_618": fib_618,
                "fib_705": fib_705,
                "fib_786": fib_786,
                "fvg": chosen_fvg,
                "ob": ob_zone,
                "poc": poc_lvl if poc_in_gp else None,
                "has_idm": has_idm,
                "zone_top": zone_top,
                "zone_bot": zone_bot,
                "entry": entry_price,
                "sl": sl_price,
                "tp": tp_price,
                "tp_label": tp_label,
                "live_price": live_price,
            }

    return {"valid": False}


def detect_amd_ifvg_poc_setup(
    df: pd.DataFrame,
    htf_ctx: Optional[Dict[str, Any]] = None,
    min_rr: float = 2.0,
) -> Dict[str, Any]:
    """
    Model 2 (Videos 2, 6, 9, 10): Accumulation Range -> Manipulation Liquidity Sweep
    -> Inverse FVG (IFVG) + Volume PoC Retest -> External Distribution Target.
    """
    if df.empty or len(df) < 60:
        return {"valid": False}

    n_closed = len(df) - 1
    live_price = float(df.iloc[-1]["close"])
    htf_ctx = htf_ctx or {"bias": "NEUTRAL", "ext_highs": [], "ext_lows": []}
    pivots = find_fractal_pivots(df, left=2, right=2)

    # Scan recent 14-to-28 candle consolidation box followed by manipulation sweep in last 14 candles
    for box_len in (18, 24):
        box_end = n_closed - 8
        box_start = box_end - box_len
        if box_start < 10:
            continue

        acc_df = df.iloc[box_start:box_end]
        acc_high = float(acc_df["high"].max())
        acc_low = float(acc_df["low"].min())
        acc_range = acc_high - acc_low
        if acc_range <= 0 or (acc_range / max(acc_low, 1e-12)) > 0.065 or (acc_range / max(acc_low, 1e-12)) < 0.008:
            continue

        poc_lvl = compute_volume_poc(df, box_start, box_end)
        post_df = df.iloc[box_end:n_closed]
        if len(post_df) < 4:
            continue

        # BULLISH AMD: Manipulation sweeps below acc_low, then reclaims above acc_low + PoC
        post_low = float(post_df["low"].min())
        if post_low < acc_low * 0.9985 and float(post_df["close"].iloc[-1]) > acc_low:
            sweep_rel = int(np.argmin(post_df["low"].values))
            sweep_idx = box_end + sweep_rel
            if sweep_rel < 1 or (len(post_df) - 1 - sweep_rel) < 1:
                continue

            # Check for Bearish FVG on the drop that got inverted (closed above) on the reclaim
            ifvg_zone = None
            for i in range(max(box_end - 2, 1), sweep_idx):
                if float(df.iloc[i + 1]["high"]) < float(df.iloc[i - 1]["low"]):
                    g_low = float(df.iloc[i + 1]["high"])
                    g_high = float(df.iloc[i - 1]["low"])
                    if float(post_df["close"].max()) > g_high:
                        ifvg_zone = {"idx": i, "low": g_low, "high": g_high}

            if ifvg_zone is None and poc_lvl is None:
                continue

            anchor = ifvg_zone["high"] if ifvg_zone else float(poc_lvl)
            entry_price = round((anchor * 0.6) + (float(poc_lvl) * 0.4), 8) if poc_lvl else round(anchor, 8)
            sl_price = round(post_low * 0.9965, 8)
            if entry_price <= sl_price or live_price <= sl_price:
                continue

            prior_pivots = [p for p in pivots if p["idx"] < box_start]
            tp_price, tp_label = _select_external_liquidity_tp(
                "LONG", entry_price, sl_price, acc_high, prior_pivots, htf_ctx.get("ext_highs", []), min_rr
            )
            if tp_price <= max(live_price * 1.005, acc_high):
                continue

            return {
                "valid": True,
                "model": "AMD + IFVG + PoC",
                "direction": "LONG",
                "choch_level": acc_low,
                "bos_level": acc_high,
                "imp_low": post_low,
                "imp_high": acc_high,
                "fib_500": (acc_high + post_low) / 2.0,
                "fib_618": entry_price,
                "fib_705": round((entry_price + post_low) / 2.0, 8),
                "fib_786": round(post_low + 0.214 * (acc_high - post_low), 8),
                "fvg": ifvg_zone,
                "ob": None,
                "poc": poc_lvl,
                "has_idm": True,
                "zone_top": max(entry_price * 1.002, ifvg_zone["high"] if ifvg_zone else entry_price),
                "zone_bot": min(entry_price * 0.998, ifvg_zone["low"] if ifvg_zone else entry_price),
                "entry": entry_price,
                "sl": sl_price,
                "tp": tp_price,
                "tp_label": f"AMD Distribution ({tp_label})",
                "live_price": live_price,
            }

        # BEARISH AMD: Manipulation sweeps above acc_high, then reclaims below acc_high + PoC
        post_high = float(post_df["high"].max())
        if post_high > acc_high * 1.0015 and float(post_df["close"].iloc[-1]) < acc_high:
            sweep_rel = int(np.argmax(post_df["high"].values))
            sweep_idx = box_end + sweep_rel
            if sweep_rel < 1 or (len(post_df) - 1 - sweep_rel) < 1:
                continue

            ifvg_zone = None
            for i in range(max(box_end - 2, 1), sweep_idx):
                if float(df.iloc[i + 1]["low"]) > float(df.iloc[i - 1]["high"]):
                    g_low = float(df.iloc[i - 1]["high"])
                    g_high = float(df.iloc[i + 1]["low"])
                    if float(post_df["close"].min()) < g_low:
                        ifvg_zone = {"idx": i, "low": g_low, "high": g_high}

            if ifvg_zone is None and poc_lvl is None:
                continue

            anchor = ifvg_zone["low"] if ifvg_zone else float(poc_lvl)
            entry_price = round((anchor * 0.6) + (float(poc_lvl) * 0.4), 8) if poc_lvl else round(anchor, 8)
            sl_price = round(post_high * 1.0035, 8)
            if entry_price >= sl_price or live_price >= sl_price:
                continue

            prior_pivots = [p for p in pivots if p["idx"] < box_start]
            tp_price, tp_label = _select_external_liquidity_tp(
                "SHORT", entry_price, sl_price, acc_low, prior_pivots, htf_ctx.get("ext_lows", []), min_rr
            )
            if tp_price >= min(live_price * 0.995, acc_low):
                continue

            return {
                "valid": True,
                "model": "AMD + IFVG + PoC",
                "direction": "SHORT",
                "choch_level": acc_high,
                "bos_level": acc_low,
                "imp_low": acc_low,
                "imp_high": post_high,
                "fib_500": (post_high + acc_low) / 2.0,
                "fib_618": entry_price,
                "fib_705": round((entry_price + post_high) / 2.0, 8),
                "fib_786": round(post_high - 0.214 * (post_high - acc_low), 8),
                "fvg": ifvg_zone,
                "ob": None,
                "poc": poc_lvl,
                "has_idm": True,
                "zone_top": max(entry_price * 1.002, ifvg_zone["high"] if ifvg_zone else entry_price),
                "zone_bot": min(entry_price * 0.998, ifvg_zone["low"] if ifvg_zone else entry_price),
                "entry": entry_price,
                "sl": sl_price,
                "tp": tp_price,
                "tp_label": f"AMD Distribution ({tp_label})",
                "live_price": live_price,
            }

    return {"valid": False}
def send_telegram_smc_alert(bot_token: str, chat_id: str, item: Dict[str, Any], timeframe: str) -> bool:
    """
    Sends a formatted Institutional SMC alert to Telegram.
    """
    if not bot_token or not chat_id:
        return False

    tf_disp = str(item.get("timeframe", timeframe)).upper()
    side_icon = "🟢 LONG" if item.get("side") == "LONG" else "🔴 SHORT"
    msg = (
        f"📐 <b>CONFIRMED SMC SIGNAL ({tf_disp})</b>\n"
        f"Pair: <b>{item['symbol']}</b> | {side_icon}\n"
        f"Model: <b>{item.get('model', 'SMC')}</b> | Status: <b>{item['status']}</b>\n"
        f"4H Trend: <b>{item.get('trend_4h', 'N/A')}</b> | Score: <b>{item['score']}/100</b>\n\n"
        f"⏰ <b>Action:</b> {item['entry_timing']}\n\n"
        f"• Live Price: <code>{fmt_price(item['live_price'])}</code> ({item.get('dist_pct', 0):.2f}% away)\n"
        f"• Entry Price: <code>{fmt_price(item['entry'])}</code>\n"
        f"• Stop Loss (SL): <code>{fmt_price(item['sl'])}</code>\n"
        f"• Take Profit ({item.get('tp_label', 'External Liquidity')}): <code>{fmt_price(item['tp'])}</code> (R:R 1:{item['rr']})\n"
        f"• Margin (Isolated): <b>${item['margin_usd']:.2f}</b> ({item['leverage']}x) | Est. Profit: <b>+${item['reward_usd']:.2f}</b> (Risk: -${item['risk_usd']:.2f})"
    )
    tg_base = "https://" + "api.telegram.org"
    url = f"{tg_base}/bot{bot_token.strip()}/sendMessage"
    try:
        r = requests.post(
            url,
            json={"chat_id": str(chat_id).strip(), "text": msg, "parse_mode": "HTML"},
            timeout=6,
        )
        return r.status_code == 200
    except Exception:
        return False


def analyze_smc_coin(
    session: requests.Session,
    symbol: str,
    timeframe: str = "1h",
    account_balance: float = 500.0,
    risk_pct: float = 2.0,
    leverage: int = 10,
    pivot_bars: int = 2,
    use_4h_filter: bool = True,
    min_rr: float = 2.0,
    htf_cache: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    base_empty = {
        "symbol": symbol,
        "timeframe": timeframe,
        "model": "-",
        "status": "NO DATA",
        "side": "-",
        "trend_4h": "-",
        "entry_timing": "Exchange data unavailable.",
        "score": 0,
        "live_price": 0.0,
        "entry": 0.0,
        "sl": 0.0,
        "tp": 0.0,
        "tp_label": "-",
        "rr": 0.0,
        "dist_pct": 999.0,
        "margin_usd": 0.0,
        "position_usd": 0.0,
        "risk_usd": 0.0,
        "reward_usd": 0.0,
        "leverage": leverage,
        "fvg_status": "-",
        "df": pd.DataFrame(),
        "smc": {},
    }
    try:
        df = fetch_klines(session, symbol, interval=timeframe, limit=210)
        if df.empty or len(df) < 70:
            return base_empty

        live_price = float(df.iloc[-1]["close"])
        if htf_cache is not None and symbol in htf_cache:
            htf_ctx = htf_cache[symbol]
        else:
            df_4h_pre = df if timeframe == "4h" else None
            htf_ctx = get_4h_context(session, symbol, df_4h_override=df_4h_pre)
            if htf_cache is not None:
                htf_cache[symbol] = htf_ctx

        trend_4h = htf_ctx.get("bias", "NEUTRAL")

        # Try Model 1 (BOS + Inducement + Fib + FVG/OB/PoC), then Model 2 (AMD + IFVG + PoC)
        smc = detect_smc_choch_bos_fib(df, pivot_bars=pivot_bars, htf_ctx=htf_ctx, min_rr=min_rr)
        if not smc.get("valid"):
            smc = detect_amd_ifvg_poc_setup(df, htf_ctx=htf_ctx, min_rr=min_rr)

        if not smc.get("valid"):
            out = dict(base_empty)
            out["status"] = "NO STRUCTURE"
            out["trend_4h"] = trend_4h
            out["entry_timing"] = "No fresh BOS+FVG or AMD+IFVG setup on chart."
            out["live_price"] = live_price
            out["df"] = df
            return out

        direction = smc["direction"]
        model_name = smc.get("model", "SMC")
        entry = float(smc["entry"])
        sl = float(smc["sl"])
        tp = float(smc["tp"])
        tp_label = smc.get("tp_label", "External Liquidity")
        zone_top = float(smc["zone_top"])
        zone_bot = float(smc["zone_bot"])

        sl_dist_pct = abs(entry - sl) / max(entry, 1e-12)
        tp_dist_pct = abs(tp - entry) / max(entry, 1e-12)
        rr = round(tp_dist_pct / max(sl_dist_pct, 1e-6), 2)
        abs_dist_pct = round(abs((live_price - entry) / max(entry, 1e-12)) * 100.0, 2)

        if rr < min_rr:
            out = dict(base_empty)
            out["status"] = f"FILTERED (R:R 1:{rr} < {min_rr})"
            out["model"] = model_name
            out["side"] = direction
            out["trend_4h"] = trend_4h
            out["live_price"] = live_price
            out["entry"] = entry
            out["sl"] = sl
            out["tp"] = tp
            out["tp_label"] = tp_label
            out["rr"] = rr
            out["dist_pct"] = abs_dist_pct
            out["df"] = df
            return out

        if use_4h_filter:
            if (direction == "LONG" and trend_4h != "BULLISH") or (direction == "SHORT" and trend_4h != "BEARISH"):
                out = dict(base_empty)
                out["status"] = f"FILTERED (4H {trend_4h})"
                out["model"] = model_name
                out["side"] = direction
                out["trend_4h"] = trend_4h
                out["live_price"] = live_price
                out["entry"] = entry
                out["sl"] = sl
                out["tp"] = tp
                out["tp_label"] = tp_label
                out["rr"] = rr
                out["dist_pct"] = abs_dist_pct
                out["df"] = df
                return out

        risk_usd = round(account_balance * (risk_pct / 100.0), 2)
        raw_position_usd = risk_usd / max(sl_dist_pct, 0.002)
        max_position_usd = account_balance * leverage * 0.90
        position_usd = round(min(raw_position_usd, max_position_usd), 2)
        margin_usd = round(position_usd / max(leverage, 1), 2)
        actual_risk_usd = round(position_usd * sl_dist_pct, 2)
        reward_usd = round(position_usd * tp_dist_pct, 2)

        in_zone = (zone_bot * 0.9985) <= live_price <= (zone_top * 1.0015)

        last_closed = df.iloc[-2]
        live_candle = df.iloc[-1]
        if direction == "LONG":
            has_rejection = (
                float(live_candle["close"]) > float(live_candle["open"])
                or float(last_closed["close"]) > float(last_closed["open"])
            )
        else:
            has_rejection = (
                float(live_candle["close"]) < float(live_candle["open"])
                or float(last_closed["close"]) < float(last_closed["open"])
            )

        if in_zone and has_rejection:
            status = "ENTER NOW (IN ZONE)"
            entry_timing = (
                f"CONFIRMED BOUNCE ({abs_dist_pct:.2f}% from entry): Price ({fmt_price(live_price)}) is rejecting the {model_name} zone. "
                f"Enter {direction} around {fmt_price(entry)} targeting {tp_label} ({fmt_price(tp)})."
            )
        elif in_zone and not has_rejection:
            status = "WAIT FOR REJECTION"
            entry_timing = (
                f"IN ZONE — WAIT FOR CANDLE BOUNCE: Price ({fmt_price(live_price)}) reached the zone, "
                f"but no {direction} rejection candle has closed yet."
            )
        elif direction == "LONG" and live_price > zone_top:
            status = "LIMIT ORDER READY"
            entry_timing = (
                f"NEAR ENTRY ({abs_dist_pct:.2f}% pullback needed): Place Buy Limit at {fmt_price(entry)} "
                f"({model_name}) targeting {tp_label} ({fmt_price(tp)})."
            )
        elif direction == "SHORT" and live_price < zone_bot:
            status = "LIMIT ORDER READY"
            entry_timing = (
                f"NEAR ENTRY ({abs_dist_pct:.2f}% rally needed): Place Sell Limit at {fmt_price(entry)} "
                f"({model_name}) targeting {tp_label} ({fmt_price(tp)})."
            )
        else:
            status = "DEEP RETRACEMENT"
            entry_timing = (
                f"DEEP ZONE ({abs_dist_pct:.2f}% from ideal entry): "
                f"Wait for {direction} rejection candle near {fmt_price(entry)} before SL {fmt_price(sl)}."
            )

        confluences: List[str] = []
        score = 58
        if smc.get("has_idm"):
            score += 10
            confluences.append("IDM Sweep")
        if smc.get("fvg") is not None:
            score += 10
            confluences.append("IFVG" if "AMD" in model_name else "FVG")
        if smc.get("ob") is not None:
            score += 7
            confluences.append("OB")
        if smc.get("poc") is not None:
            score += 8
            confluences.append("Vol PoC")
        if rr >= 3.0:
            score += 7
        elif rr >= 2.0:
            score += 4
        if in_zone and has_rejection:
            score += 8

        zone_desc = " + ".join(confluences) if confluences else "Fib 0.618 Pocket"

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "model": model_name,
            "status": status,
            "side": direction,
            "trend_4h": trend_4h,
            "entry_timing": entry_timing,
            "score": min(100, score),
            "live_price": live_price,
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "tp_label": tp_label,
            "rr": rr,
            "dist_pct": abs_dist_pct,
            "margin_usd": margin_usd,
            "position_usd": position_usd,
            "risk_usd": actual_risk_usd,
            "reward_usd": reward_usd,
            "leverage": leverage,
            "fvg_status": zone_desc,
            "df": df,
            "smc": smc,
        }
    except Exception as exc:
        out = dict(base_empty)
        out["status"] = "ERROR"
        out["entry_timing"] = f"Error: {str(exc)[:60]}"
        return out


def run_smc_scanner(
    coins: List[str],
    timeframes: List[str] | str = "1h",
    account_balance: float = 500.0,
    risk_pct: float = 2.0,
    leverage: int = 10,
    pivot_bars: int = 2,
    use_4h_filter: bool = True,
    min_rr: float = 2.0,
) -> List[Dict[str, Any]]:
    tf_list = [timeframes] if isinstance(timeframes, str) else list(timeframes)
    if not tf_list:
        tf_list = ["15m", "1h", "4h"]

    session = make_session()
    htf_cache: Dict[str, Dict[str, Any]] = {}
    results: List[Dict[str, Any]] = []

    tasks = [(sym, tf) for sym in coins for tf in tf_list]
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {
            pool.submit(
                analyze_smc_coin,
                session,
                sym,
                tf,
                account_balance,
                risk_pct,
                leverage,
                pivot_bars,
                use_4h_filter,
                min_rr,
                htf_cache,
            ): (sym, tf)
            for sym, tf in tasks
        }
        for fut in as_completed(futures):
            results.append(fut.result())

    def _rank(r: Dict[str, Any]) -> tuple:
        st_val = r.get("status", "")
        dist_val = r.get("dist_pct", 999.0)
        if st_val == "ENTER NOW (IN ZONE)":
            return (0, -r.get("score", 0), dist_val)
        if st_val == "LIMIT ORDER READY":
            return (1, dist_val, -r.get("score", 0))
        if st_val == "WAIT FOR REJECTION":
            return (2, dist_val, -r.get("score", 0))
        if st_val == "DEEP RETRACEMENT":
            return (3, dist_val, -r.get("score", 0))
        if st_val.startswith("FILTERED"):
            return (4, -r.get("rr", 0), dist_val)
        if st_val == "NO STRUCTURE":
            return (5, 999.0, 0)
        return (6, 999.0, 0)

    results.sort(key=_rank)
    return results
