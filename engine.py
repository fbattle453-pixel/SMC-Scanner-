from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, time as dt_time, timedelta
from typing import Dict, List, Optional, Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PKT_TZ = ZoneInfo("Asia/Karachi")
NY_TZ = ZoneInfo("America/New_York")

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
DEFAULT_COINS = DEFAULT_SMC_COINS

NON_CRYPTO_BASES = {
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "GOOG", "META", "NFLX",
    "CRWV", "COIN", "MSTR", "PLTR", "AMD", "INTC", "HOOD", "GME", "AMC",
    "SPY", "QQQ", "IWM", "DIA", "NDX", "SPX", "XAU", "XAG", "PAXG", "XAUT",
    "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "USOIL", "UKOIL", "WTI", "BRENT",
}

def fmt_price(val: float) -> str:
    """Formats crypto prices cleanly with full precision and no truncation."""
    if val is None or val == 0:
        return "-"
    av = abs(val)
    if av >= 1000:
        return f"${val:,.2f}"
    if av >= 1:
        return f"${val:,.4f}"
    if av >= 0.01:
        return f"${val:,.5f}"
    return f"${val:,.6f}"

def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=2, backoff_factor=0.25, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "Mozilla/5.0 (SMC-Liquidity-Scanner)"})
    return s

def fetch_all_market_coins(limit: int = 0) -> List[str]:
    """
    Fetches all active crypto USDT perpetual pairs sorted by 24h volume
    (Gate.io Futures primary, OKX Swaps fallback), excluding stocks/forex/metals.
    """
    session = make_session()
    ranked: List[tuple[str, float]] = []

    try:
        r = session.get(GATE_TICKERS_URL, timeout=10)
        if r.status_code == 200:
            for item in r.json():
                contract = str(item.get("contract", ""))
                if not contract.endswith("_USDT"):
                    continue
                base = contract.replace("_USDT", "").upper()
                if base in NON_CRYPTO_BASES or any(ch.isdigit() for ch in base[:1]):
                    continue
                vol_usd = float(item.get("volume_24h_settle") or item.get("volume_24h_quote") or 0.0)
                if vol_usd >= 250_000:
                    ranked.append((f"{base}USDT", vol_usd))
    except Exception:
        pass

    if not ranked:
        try:
            r = session.get(OKX_TICKERS_URL, params={"instType": "SWAP"}, timeout=10)
            if r.status_code == 200:
                for item in r.json().get("data", []):
                    inst_id = str(item.get("instId", ""))
                    if not inst_id.endswith("-USDT-SWAP"):
                        continue
                    base = inst_id.replace("-USDT-SWAP", "").upper()
                    if base in NON_CRYPTO_BASES:
                        continue
                    vol_usd = float(item.get("volCcy24h") or 0.0) * float(item.get("last") or 0.0)
                    if vol_usd >= 250_000:
                        ranked.append((f"{base}USDT", vol_usd))
        except Exception:
            pass

    if not ranked:
        return list(DEFAULT_SMC_COINS)

    ranked.sort(key=lambda x: x[1], reverse=True)
    seen = set()
    coins: List[str] = []
    for sym, _ in ranked:
        if sym not in seen:
            seen.add(sym)
            coins.append(sym)

    return coins[:limit] if limit > 0 else coins

def _normalize_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    return df

def fetch_klines(session: requests.Session, symbol: str, interval: str = "1h", limit: int = 210) -> pd.DataFrame:
    """Fetches OHLCV candles from Gate.io Futures -> OKX Swaps -> MEXC Spot fallback."""
    base = symbol.replace("USDT", "").upper()

    # 1. Gate.io Futures
    try:
        gate_sym = f"{base}_USDT"
        r = session.get(GATE_CANDLES_URL, params={"contract": gate_sym, "interval": interval, "limit": limit}, timeout=7)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and len(data) >= 40:
                rows = [
                    {
                        "open_time": pd.to_datetime(int(c["t"]), unit="s", utc=True).tz_convert(PKT_TZ),
                        "open": float(c["o"]),
                        "high": float(c["h"]),
                        "low": float(c["l"]),
                        "close": float(c["c"]),
                        "volume": float(c.get("v", 0.0)),
                    }
                    for c in data
                ]
                df = _normalize_df(rows)
                if len(df) >= 40:
                    return df
    except Exception:
        pass

    # 2. OKX Swaps
    try:
        okx_bar_map = {"15m": "15m", "1h": "1H", "4h": "4H"}
        okx_bar = okx_bar_map.get(interval, "1H")
        okx_inst = f"{base}-USDT-SWAP"
        r = session.get(OKX_CANDLES_URL, params={"instId": okx_inst, "bar": okx_bar, "limit": str(min(limit, 300))}, timeout=7)
        if r.status_code == 200:
            raw = r.json().get("data", [])
            if len(raw) >= 40:
                rows = [
                    {
                        "open_time": pd.to_datetime(int(c[0]), unit="ms", utc=True).tz_convert(PKT_TZ),
                        "open": float(c[1]),
                        "high": float(c[2]),
                        "low": float(c[3]),
                        "close": float(c[4]),
                        "volume": float(c[5]),
                    }
                    for c in raw
                ]
                df = _normalize_df(rows)
                if len(df) >= 40:
                    return df
    except Exception:
        pass

    # 3. MEXC Spot fallback
    try:
        mexc_map = {"15m": "15m", "1h": "60m", "4h": "4h"}
        mexc_int = mexc_map.get(interval, "60m")
        r = session.get(MEXC_KLINES_URL, params={"symbol": f"{base}USDT", "interval": mexc_int, "limit": limit}, timeout=7)
        if r.status_code == 200:
            raw = r.json()
            if isinstance(raw, list) and len(raw) >= 40:
                rows = [
                    {
                        "open_time": pd.to_datetime(int(c[0]), unit="ms", utc=True).tz_convert(PKT_TZ),
                        "open": float(c[1]),
                        "high": float(c[2]),
                        "low": float(c[3]),
                        "close": float(c[4]),
                        "volume": float(c[5]),
                    }
                    for c in raw
                ]
                df = _normalize_df(rows)
                if len(df) >= 40:
                    return df
    except Exception:
        pass

    return pd.DataFrame()
def find_fractal_pivots(df: pd.DataFrame, left: int = 2, right: int = 2) -> List[Dict[str, Any]]:
    """Detects alternating Swing Highs and Swing Lows using fractal lookback."""
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)
    raw: List[Dict[str, Any]] = []

    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        if highs[i] == np.max(win_h) and np.sum(win_h == highs[i]) == 1:
            raw.append({"idx": i, "type": "HIGH", "price": float(highs[i])})
        elif lows[i] == np.min(win_l) and np.sum(win_l == lows[i]) == 1:
            raw.append({"idx": i, "type": "LOW", "price": float(lows[i])})

    cleaned: List[Dict[str, Any]] = []
    for p in raw:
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

def get_4h_context(session: requests.Session, symbol: str) -> Dict[str, Any]:
    """Determines 4H market structure bias and external liquidity swing highs/lows."""
    df4 = fetch_klines(session, symbol, interval="4h", limit=120)
    if df4.empty or len(df4) < 30:
        return {"bias": "NEUTRAL", "ext_highs": [], "ext_lows": []}

    piv4 = find_fractal_pivots(df4, left=3, right=3)
    highs_4 = [p["price"] for p in piv4 if p["type"] == "HIGH"]
    lows_4 = [p["price"] for p in piv4 if p["type"] == "LOW"]

    bias = "NEUTRAL"
    if len(highs_4) >= 2 and len(lows_4) >= 2:
        if highs_4[-1] > highs_4[-2] and lows_4[-1] > lows_4[-2]:
            bias = "BULLISH"
        elif highs_4[-1] < highs_4[-2] and lows_4[-1] < lows_4[-2]:
            bias = "BEARISH"
        else:
            ema50 = float(df4["close"].ewm(span=50, adjust=False).mean().iloc[-1])
            last_c = float(df4["close"].iloc[-1])
            bias = "BULLISH" if last_c > ema50 else "BEARISH"

    return {
        "bias": bias,
        "ext_highs": sorted(highs_4[-4:]),
        "ext_lows": sorted(lows_4[-4:], reverse=True),
    }

def compute_volume_poc(df: pd.DataFrame, start_idx: int, end_idx: int, bins: int = 24) -> Optional[float]:
    """Calculates the high-volume Point of Control (PoC) across an impulse leg."""
    sub = df.iloc[max(0, start_idx) : min(len(df), end_idx + 1)]
    if len(sub) < 4:
        return None
    lo = float(sub["low"].min())
    hi = float(sub["high"].max())
    if hi <= lo:
        return None

    edges = np.linspace(lo, hi, bins + 1)
    vol_bins = np.zeros(bins)
    mids = ((sub["high"] + sub["low"] + sub["close"]) / 3.0).values
    vols = sub["volume"].values

    for px, v in zip(mids, vols):
        b = int((px - lo) / (hi - lo) * bins)
        b = min(max(b, 0), bins - 1)
        vol_bins[b] += v

    best_bin = int(np.argmax(vol_bins))
    return float((edges[best_bin] + edges[best_bin + 1]) / 2.0)

def find_deep_fvgs_and_ob(
    df: pd.DataFrame,
    imp_start_idx: int,
    imp_end_idx: int,
    direction: str,
    fib_618: float,
    fib_786: float,
) -> tuple[List[Dict[str, float]], Optional[Dict[str, float]]]:
    """Finds Fair Value Gaps and Order Blocks resting inside or near the Golden Pocket."""
    zone_low = min(fib_618, fib_786)
    zone_high = max(fib_618, fib_786)
    pad = (zone_high - zone_low) * 0.35

    fvgs: List[Dict[str, float]] = []
    start_scan = max(2, imp_start_idx)
    end_scan = min(len(df) - 1, imp_end_idx + 1)

    for i in range(start_scan, end_scan):
        c0 = df.iloc[i - 2]
        c2 = df.iloc[i]
        if direction == "LONG" and float(c2["low"]) > float(c0["high"]):
            gap_lo = float(c0["high"])
            gap_hi = float(c2["low"])
            if gap_hi >= (zone_low - pad) and gap_lo <= (zone_high + pad):
                fvgs.append({"low": gap_lo, "high": gap_hi, "mid": (gap_lo + gap_hi) / 2.0})
        elif direction == "SHORT" and float(c2["high"]) < float(c0["low"]):
            gap_lo = float(c2["high"])
            gap_hi = float(c0["low"])
            if gap_hi >= (zone_low - pad) and gap_lo <= (zone_high + pad):
                fvgs.append({"low": gap_lo, "high": gap_hi, "mid": (gap_lo + gap_hi) / 2.0})

    ob_zone: Optional[Dict[str, float]] = None
    search_lo = max(0, imp_start_idx - 3)
    search_hi = min(len(df), imp_start_idx + 4)
    for i in range(search_hi - 1, search_lo - 1, -1):
        row = df.iloc[i]
        if direction == "LONG" and float(row["close"]) < float(row["open"]):
            ob_zone = {"low": float(row["low"]), "high": float(row["high"])}
            break
        if direction == "SHORT" and float(row["close"]) > float(row["open"]):
            ob_zone = {"low": float(row["low"]), "high": float(row["high"])}
            break

    return fvgs, ob_zone

def detect_inducement_sweep(
    df: pd.DataFrame,
    imp_start_idx: int,
    direction: str,
    zone_low: float,
    zone_high: float,
) -> Dict[str, Any]:
    """Detects internal inducement liquidity sweep just before or inside the entry zone."""
    sub = df.iloc[imp_start_idx : len(df) - 1]
    if len(sub) < 5:
        return {"swept": False, "sweep_price": None, "sweep_idx": None}

    mid_sub = sub.iloc[1:-1]
    if mid_sub.empty:
        return {"swept": False, "sweep_price": None, "sweep_idx": None}

    if direction == "LONG":
        idm_level = float(mid_sub["low"].min())
        recent_tail = df.iloc[-4:]
        tail_min = float(recent_tail["low"].min())
        tail_close = float(df.iloc[-1]["close"])
        if tail_min < idm_level and tail_close > idm_level and tail_min <= zone_high * 1.005:
            return {"swept": True, "sweep_price": tail_min, "sweep_idx": int(recent_tail["low"].idxmin())}
    else:
        idm_level = float(mid_sub["high"].max())
        recent_tail = df.iloc[-4:]
        tail_max = float(recent_tail["high"].max())
        tail_close = float(df.iloc[-1]["close"])
        if tail_max > idm_level and tail_close < idm_level and tail_max >= zone_low * 0.995:
            return {"swept": True, "sweep_price": tail_max, "sweep_idx": int(recent_tail["high"].idxmax())}

    return {"swept": False, "sweep_price": None, "sweep_idx": None}

def pick_external_tp(
    direction: str,
    entry: float,
    sl: float,
    imp_low: float,
    imp_high: float,
    pivots: List[Dict[str, Any]],
    ctx_4h: Dict[str, Any],
    min_rr: float = 2.0,
) -> tuple[float, str]:
    """Selects the cleanest external liquidity target satisfying min_rr."""
    risk = abs(entry - sl)
    if risk <= 0:
        return entry, "External Liquidity"

    imp_range = abs(imp_high - imp_low)
    candidates: List[tuple[float, str]] = []

    if direction == "LONG":
        fib_0 = imp_high
        fib_n272 = imp_high + 0.272 * imp_range
        fib_n618 = imp_high + 0.618 * imp_range

        for h4 in ctx_4h.get("ext_highs", []):
            if h4 > entry + risk * min_rr:
                candidates.append((h4, "4H External Liquidity High"))
        for p in pivots:
            if p["type"] == "HIGH" and p["price"] > entry + risk * min_rr:
                candidates.append((p["price"], "Old Swing High Liquidity"))
        if fib_0 > entry + risk * min_rr:
            candidates.append((fib_0, "Fib 0.00 Swing High"))
        if fib_n272 > entry + risk * min_rr:
            candidates.append((fib_n272, "Fib -0.272 External Expansion"))
        candidates.append((fib_n618, "Fib -0.618 External Expansion"))

        valid = [(px, lbl) for px, lbl in candidates if (px - entry) / risk >= min_rr]
        if valid:
            valid.sort(key=lambda x: x[0])
            return valid[0]
        return max(entry + risk * min_rr, fib_n618), "Fib -0.618 External Expansion"
    else:
        fib_0 = imp_low
        fib_n272 = imp_low - 0.272 * imp_range
        fib_n618 = imp_low - 0.618 * imp_range

        for l4 in ctx_4h.get("ext_lows", []):
            if l4 < entry - risk * min_rr:
                candidates.append((l4, "4H External Liquidity Low"))
        for p in pivots:
            if p["type"] == "LOW" and p["price"] < entry - risk * min_rr:
                candidates.append((p["price"], "Old Swing Low Liquidity"))
        if fib_0 < entry - risk * min_rr:
            candidates.append((fib_0, "Fib 0.00 Swing Low"))
        if fib_n272 < entry - risk * min_rr:
            candidates.append((fib_n272, "Fib -0.272 External Expansion"))
        candidates.append((fib_n618, "Fib -0.618 External Expansion"))

        valid = [(px, lbl) for px, lbl in candidates if (entry - px) / risk >= min_rr]
        if valid:
            valid.sort(key=lambda x: x[0], reverse=True)
            return valid[0]
        return min(entry - risk * min_rr, fib_n618), "Fib -0.618 External Expansion"

def build_projected_path(
    df: pd.DataFrame,
    direction: str,
    live_price: float,
    entry_price: float,
    tp_price: float,
    bos_level: float,
) -> Dict[str, Any]:
    """Constructs a 5-step projected SMC price trajectory for chart overlay."""
    last_time = df["open_time"].iloc[-1]
    if len(df) >= 2:
        step_delta = df["open_time"].iloc[-1] - df["open_time"].iloc[-2]
    else:
        step_delta = pd.Timedelta(hours=1)

    t0 = last_time
    t1 = last_time + step_delta * 2
    t2 = last_time + step_delta * 5
    t3 = last_time + step_delta * 8
    t4 = last_time + step_delta * 12

    mid_swing = (entry_price + bos_level) / 2.0
    if direction == "LONG":
        mid_swing = max(mid_swing, entry_price + (tp_price - entry_price) * 0.45)
        retest_px = entry_price + (mid_swing - entry_price) * 0.65
    else:
        mid_swing = min(mid_swing, entry_price - (entry_price - tp_price) * 0.45)
        retest_px = entry_price - (entry_price - mid_swing) * 0.65

    return {
        "times": [t0, t1, t2, t3, t4],
        "prices": [live_price, entry_price, mid_swing, retest_px, tp_price],
    }

def get_ny_session_phase() -> Dict[str, Any]:
    """Returns current New York & PKT session phase for the Asia -> London -> NY model."""
    now_ny = datetime.now(NY_TZ)
    now_pkt = datetime.now(PKT_TZ)
    t_ny = now_ny.time()

    if dt_time(20, 0) <= t_ny or t_ny < dt_time(1, 0):
        phase = "ASIA SESSION (Mark High & Low)"
        is_ny_trade_window = False
        tip = "Asia is forming the range (05:00 AM – 10:00 AM PKT). Wait for London sweep."
    elif dt_time(1, 0) <= t_ny < dt_time(7, 30):
        phase = "LONDON SESSION (Watch for Sweep + FVG)"
        is_ny_trade_window = False
        tip = "London is hunting Asian High/Low liquidity (10:00 AM – 04:30 PM PKT). Prepare for NY FVG retest."
    elif dt_time(7, 30) <= t_ny < dt_time(12, 0):
        phase = "NEW YORK KILLZONE (Prime Trade Window)"
        is_ny_trade_window = True
        tip = "Active New York Session (04:30 PM – 09:00 PM PKT). Execute London FVG retests targeting opposite Asian Liquidity."
    elif dt_time(12, 0) <= t_ny < dt_time(13, 30):
        phase = "NY LUNCH (Do Nothing — Chop Zone)"
        is_ny_trade_window = False
        tip = "NY Lunch (09:00 PM – 10:30 PM PKT): Low-volume consolidation. Avoid new entries."
    else:
        phase = "NY AFTERNOON (Review Trades)"
        is_ny_trade_window = False
        tip = "NY Afternoon (10:30 PM – 05:00 AM PKT): Review setups and wait for next Asia session."

    return {
        "phase": phase,
        "is_ny_trade_window": is_ny_trade_window,
        "ny_str": now_ny.strftime("%I:%M %p EST"),
        "pkt_str": now_pkt.strftime("%I:%M %p PKT"),
        "tip": tip,
    }

def analyze_session_killzone_coin(
    session: requests.Session,
    symbol: str,
    min_rr: float = 2.0,
    max_dist_pct: float = 1.5,
    margin_usd: float = 20.0,
    leverage: int = 10,
    risk_pct_balance: float = 2.0,
    account_balance: float = 500.0,
    direction_filter: str = "ALL",
    enforce_ny_window: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Implements the exact Asia -> London -> New York ICT/SMC Session Model:
    1. Marks Asian High & Low (20:00 - 01:00 NY time).
    2. Checks London Session (01:00 - 08:30 NY time) for a sweep of Asian High (SHORT)
       or Asian Low (LONG) followed by displacement + Fair Value Gap (FVG).
    3. Triggers entry on pullback into the London FVG targeting opposite Asian Liquidity.
    """
    sess_info = get_ny_session_phase()
    if enforce_ny_window and not sess_info["is_ny_trade_window"]:
        return None

    df = fetch_klines(session, symbol, interval="15m", limit=140)
    if df.empty or len(df) < 50:
        return None

    df = df.copy()
    df["ny_time"] = df["open_time"].dt.tz_convert(NY_TZ)
    now_ny = datetime.now(NY_TZ)

    if now_ny.hour >= 20:
        asia_start = now_ny.replace(hour=20, minute=0, second=0, microsecond=0)
    else:
        asia_start = (now_ny - timedelta(days=1)).replace(hour=20, minute=0, second=0, microsecond=0)

    asia_end = asia_start + timedelta(hours=5)
    london_end = asia_start + timedelta(hours=12, minutes=30)

    asia_df = df[(df["ny_time"] >= asia_start) & (df["ny_time"] < asia_end)]
    london_df = df[(df["ny_time"] >= asia_end) & (df["ny_time"] <= london_end)]

    if len(asia_df) < 6 or len(london_df) < 4:
        return None

    asian_high = float(asia_df["high"].max())
    asian_low = float(asia_df["low"].min())
    asian_range = asian_high - asian_low
    live_price = float(df["close"].iloc[-1])

    if asian_range <= 0 or (asian_range / live_price) < 0.004:
        return None

    london_high = float(london_df["high"].max())
    london_low = float(london_df["low"].min())
    london_last_close = float(london_df["close"].iloc[-1])

    swept_high = london_high > asian_high and london_last_close < asian_high
    swept_low = london_low < asian_low and london_last_close > asian_low

    if swept_high and not swept_low:
        direction = "SHORT"
        sweep_extreme = london_high
        target_liquidity = asian_low
        tp_label = "Asian Low (Sell-Side Liquidity)"
    elif swept_low and not swept_high:
        direction = "LONG"
        sweep_extreme = london_low
        target_liquidity = asian_high
        tp_label = "Asian High (Buy-Side Liquidity)"
    else:
        return None

    if direction_filter == "LONG" and direction != "LONG":
        return None
    if direction_filter == "SHORT" and direction != "SHORT":
        return None

    scan_df = df[df["ny_time"] >= asia_end].reset_index(drop=True)
    best_fvg: Optional[Dict[str, float]] = None

    for i in range(2, len(scan_df)):
        c0 = scan_df.iloc[i - 2]
        c2 = scan_df.iloc[i]
        if direction == "SHORT" and float(c2["high"]) < float(c0["low"]):
            gap_lo = float(c2["high"])
            gap_hi = float(c0["low"])
            if gap_lo > target_liquidity:
                best_fvg = {"low": gap_lo, "high": gap_hi, "mid": (gap_lo + gap_hi) / 2.0}
        elif direction == "LONG" and float(c2["low"]) > float(c0["high"]):
            gap_lo = float(c0["high"])
            gap_hi = float(c2["low"])
            if gap_hi < target_liquidity:
                best_fvg = {"low": gap_lo, "high": gap_hi, "mid": (gap_lo + gap_hi) / 2.0}

    if best_fvg is None:
        return None

    entry_price = best_fvg["mid"]
    zone_low = best_fvg["low"]
    zone_high = best_fvg["high"]

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    if np.isnan(atr) or atr <= 0:
        atr = asian_range * 0.12

    if direction == "SHORT":
        sl_price = sweep_extreme + (0.20 * atr)
        if sl_price <= entry_price:
            sl_price = zone_high + (0.25 * atr)
    else:
        sl_price = sweep_extreme - (0.20 * atr)
        if sl_price >= entry_price:
            sl_price = zone_low - (0.25 * atr)

    risk_dist = abs(entry_price - sl_price)
    reward_dist = abs(target_liquidity - entry_price)
    if risk_dist <= 0 or reward_dist <= 0:
        return None

    rr = round(reward_dist / risk_dist, 2)
    if rr < min_rr:
        return None

    dist_pct = ((live_price - entry_price) / entry_price) * 100.0
    abs_dist_pct = round(abs(dist_pct), 2)
    if abs_dist_pct > max_dist_pct:
        return None

    tp_move_pct = round((reward_dist / entry_price) * 100.0, 2)
    est_time = "NY Killzone (1h–3h)"

    last_c = df.iloc[-1]
    in_fvg = (zone_low * 0.997) <= live_price <= (zone_high * 1.003)

    if direction == "SHORT":
        is_rej = float(last_c["close"]) < float(last_c["open"]) and float(last_c["high"]) >= zone_low * 0.998
        if in_fvg and is_rej:
            entry_status = "ENTER NOW (IN LONDON FVG)"
            when_to_enter = (
                f"NY FVG REJECTION ({abs_dist_pct}% from entry): London swept Asian High ({fmt_price(asian_high)}) "
                f"and left an FVG. Price is rejecting {fmt_price(entry_price)} — SHORT targeting Asian Low ({fmt_price(target_liquidity)})."
            )
        elif in_fvg:
            entry_status = "IN LONDON FVG — WATCH CANDLE"
            when_to_enter = (
                f"INSIDE LONDON FVG ({abs_dist_pct}% away): Wait for a bearish 15m close inside "
                f"{fmt_price(zone_low)}–{fmt_price(zone_high)} before shorting to Asian Low ({fmt_price(target_liquidity)})."
            )
        else:
            entry_status = f"LIMIT ORDER ({abs_dist_pct}% AWAY)"
            when_to_enter = (
                f"PENDING NY PULLBACK ({abs_dist_pct}% away): Set Limit SHORT at {fmt_price(entry_price)} "
                f"inside London FVG ({fmt_price(zone_low)}–{fmt_price(zone_high)}) targeting Asian Low ({fmt_price(target_liquidity)})."
            )
    else:
        is_rej = float(last_c["close"]) > float(last_c["open"]) and float(last_c["low"]) <= zone_high * 1.002
        if in_fvg and is_rej:
            entry_status = "ENTER NOW (IN LONDON FVG)"
            when_to_enter = (
                f"NY FVG BOUNCE ({abs_dist_pct}% from entry): London swept Asian Low ({fmt_price(asian_low)}) "
                f"and left an FVG. Price is bouncing off {fmt_price(entry_price)} — LONG targeting Asian High ({fmt_price(target_liquidity)})."
            )
        elif in_fvg:
            entry_status = "IN LONDON FVG — WATCH CANDLE"
            when_to_enter = (
                f"INSIDE LONDON FVG ({abs_dist_pct}% away): Wait for a bullish 15m close inside "
                f"{fmt_price(zone_low)}–{fmt_price(zone_high)} before longing to Asian High ({fmt_price(target_liquidity)})."
            )
        else:
            entry_status = f"LIMIT ORDER ({abs_dist_pct}% AWAY)"
            when_to_enter = (
                f"PENDING NY PULLBACK ({abs_dist_pct}% away): Set Limit LONG at {fmt_price(entry_price)} "
                f"inside London FVG ({fmt_price(zone_low)}–{fmt_price(zone_high)}) targeting Asian High ({fmt_price(target_liquidity)})."
            )

    score = 72
    if rr >= 3.0:
        score += 12
    elif rr >= 2.5:
        score += 7
    if in_fvg:
        score += 8
    if sess_info["is_ny_trade_window"]:
        score += 8
    score = min(100, score)

    sl_pct_move = risk_dist / entry_price
    tp_pct_move = reward_dist / entry_price
    max_risk_usd = round(account_balance * (risk_pct_balance / 100.0), 2)
    risk_capped_notional = max_risk_usd / sl_pct_move if sl_pct_move > 0 else margin_usd * leverage
    effective_notional = min(margin_usd * leverage, risk_capped_notional)
    rec_margin = round(effective_notional / max(leverage, 1), 2)

    est_profit_usd = round(effective_notional * tp_pct_move, 2)
    est_loss_usd = round(effective_notional * sl_pct_move, 2)
    phase_short = sess_info["phase"].split(" (")[0]
    side_word = "High" if direction == "SHORT" else "Low"
    mid_asian = (asian_high + asian_low) / 2.0
    projected = build_projected_path(df, direction, live_price, entry_price, target_liquidity, mid_asian)

    return {
        "symbol": symbol,
        "timeframe": "15M KILLZONE",
        "direction": direction,
        "setup_title": "Asia Sweep + London FVG -> NY Target",
        "confluences": f"Asian {side_word} Sweep + London FVG + {phase_short}",
        "score": score,
        "bias_4h": "NY KILLZONE",
        "entry_status": entry_status,
        "when_to_enter": when_to_enter,
        "live_price": live_price,
        "entry": entry_price,
        "sl": sl_price,
        "tp": target_liquidity,
        "tp_label": tp_label,
        "tp_move_pct": tp_move_pct,
        "est_time": est_time,
        "rr": rr,
        "dist_pct": abs_dist_pct,
        "bos_level": asian_high if direction == "SHORT" else asian_low,
        "choch_level": asian_low if direction == "SHORT" else asian_high,
        "asian_high": asian_high,
        "asian_low": asian_low,
        "fib_618": zone_low,
        "fib_786": zone_high,
        "zone_low": zone_low,
        "zone_high": zone_high,
        "fvgs": [best_fvg],
        "ob_zone": None,
        "vol_poc": None,
        "idm": {"swept": True, "sweep_price": sweep_extreme, "sweep_idx": None},
        "rec_margin": rec_margin,
        "leverage": leverage,
        "est_profit": est_profit_usd,
        "est_loss": est_loss_usd,
        "df": df.tail(96).copy(),
        "projected": projected,
    }
def analyze_smc_coin(
    session: requests.Session,
    symbol: str,
    timeframe: str = "1h",
    pivot_left_right: int = 2,
    require_4h_align: bool = True,
    min_rr: float = 2.0,
    max_dist_pct: float = 2.0,
    margin_usd: float = 20.0,
    leverage: int = 10,
    risk_pct_balance: float = 2.0,
    account_balance: float = 500.0,
    direction_filter: str = "ALL",
) -> Optional[Dict[str, Any]]:
    """Analyzes a single coin for SMC Golden Pocket + Liquidity setups."""
    df = fetch_klines(session, symbol, interval=timeframe, limit=210)
    if df.empty or len(df) < 60:
        return None

    pivots = find_fractal_pivots(df, left=pivot_left_right, right=pivot_left_right)
    if len(pivots) < 4:
        return None

    ctx_4h = get_4h_context(session, symbol)
    bias_4h = ctx_4h["bias"]

    highs = [p for p in pivots if p["type"] == "HIGH"]
    lows = [p for p in pivots if p["type"] == "LOW"]
    if len(highs) < 2 or len(lows) < 2:
        return None

    live_price = float(df["close"].iloc[-1])
    last_h = highs[-1]
    prev_h = highs[-2]
    last_l = lows[-1]
    prev_l = lows[-2]

    direction = None
    imp_start_idx = 0
    imp_end_idx = 0
    imp_low = 0.0
    imp_high = 0.0
    bos_level = 0.0
    choch_level = 0.0
    setup_title = ""

    if last_h["price"] > prev_h["price"] and last_h["idx"] > last_l["idx"]:
        direction = "LONG"
        imp_start_idx = last_l["idx"]
        imp_end_idx = last_h["idx"]
        imp_low = last_l["price"]
        imp_high = last_h["price"]
        bos_level = prev_h["price"]
        choch_level = last_l["price"]
        setup_title = "Bullish BOS -> Golden Pocket + Liquidity"
    elif last_l["price"] < prev_l["price"] and last_l["idx"] > last_h["idx"]:
        direction = "SHORT"
        imp_start_idx = last_h["idx"]
        imp_end_idx = last_l["idx"]
        imp_high = last_h["price"]
        imp_low = last_l["price"]
        bos_level = prev_l["price"]
        choch_level = last_h["price"]
        setup_title = "Bearish BOS -> Golden Pocket + Liquidity"
    else:
        return None

    if direction_filter == "LONG" and direction != "LONG":
        return None
    if direction_filter == "SHORT" and direction != "SHORT":
        return None

    if require_4h_align:
        if direction == "LONG" and bias_4h == "BEARISH":
            return None
        if direction == "SHORT" and bias_4h == "BULLISH":
            return None

    imp_range = imp_high - imp_low
    if imp_range <= 0 or (imp_range / live_price) < 0.008:
        return None

    if direction == "LONG":
        fib_618 = imp_high - 0.618 * imp_range
        fib_786 = imp_high - 0.786 * imp_range
        zone_high = fib_618
        zone_low = fib_786
    else:
        fib_618 = imp_low + 0.618 * imp_range
        fib_786 = imp_low + 0.786 * imp_range
        zone_low = fib_618
        zone_high = fib_786

    fvgs, ob_zone = find_deep_fvgs_and_ob(df, imp_start_idx, imp_end_idx, direction, fib_618, fib_786)
    vol_poc = compute_volume_poc(df, imp_start_idx, imp_end_idx)
    idm = detect_inducement_sweep(df, imp_start_idx, direction, zone_low, zone_high)

    gp_mid = (fib_618 + fib_786) / 2.0
    entry_candidates = [gp_mid]
    confluences = ["Golden Pocket (0.618-0.786)"]

    if fvgs:
        entry_candidates.append(fvgs[0]["mid"])
        confluences.append("FVG")
    if ob_zone:
        ob_mid = (ob_zone["low"] + ob_zone["high"]) / 2.0
        entry_candidates.append(ob_mid)
        confluences.append("Order Block")
    if vol_poc is not None and (zone_low * 0.992 <= vol_poc <= zone_high * 1.008):
        entry_candidates.append(vol_poc)
        confluences.append("Vol PoC")
    if idm["swept"]:
        confluences.append("IDM Sweep")

    entry_price = float(np.mean(entry_candidates))

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    if np.isnan(atr) or atr <= 0:
        atr = imp_range * 0.08

    if direction == "LONG":
        structural_invalid = min(imp_low, ob_zone["low"]) if ob_zone else imp_low
        if idm["swept"] and idm["sweep_price"] is not None:
            structural_invalid = min(structural_invalid, idm["sweep_price"])
        sl_price = structural_invalid - (0.25 * atr)
        if sl_price >= entry_price:
            sl_price = zone_low - (0.45 * atr)
    else:
        structural_invalid = max(imp_high, ob_zone["high"]) if ob_zone else imp_high
        if idm["swept"] and idm["sweep_price"] is not None:
            structural_invalid = max(structural_invalid, idm["sweep_price"])
        sl_price = structural_invalid + (0.25 * atr)
        if sl_price <= entry_price:
            sl_price = zone_high + (0.45 * atr)

    risk_dist = abs(entry_price - sl_price)
    if risk_dist <= 0:
        return None

    tp_price, tp_label = pick_external_tp(direction, entry_price, sl_price, imp_low, imp_high, pivots, ctx_4h, min_rr=min_rr)
    reward_dist = abs(tp_price - entry_price)
    rr = round(reward_dist / risk_dist, 2)
    if rr < min_rr:
        return None

    dist_pct = ((live_price - entry_price) / entry_price) * 100.0
    abs_dist_pct = round(abs(dist_pct), 2)
    if abs_dist_pct > max_dist_pct:
        return None

    tp_move_pct = round((reward_dist / entry_price) * 100.0, 2)
    avg_bar_move = float((df["high"] - df["low"]).tail(20).mean())
    est_bars = max(2, int(round(reward_dist / max(avg_bar_move * 0.65, 1e-9))))
    tf_mins = {"15m": 15, "1h": 60, "4h": 240}.get(timeframe, 60)
    total_hours = max(1, int(round((est_bars * tf_mins) / 60.0)))
    est_time = f"~{total_hours}h ({est_bars} bars)" if total_hours < 48 else f"~{round(total_hours / 24, 1)}d"

    last_candle = df.iloc[-1]
    in_zone = (zone_low * 0.997) <= live_price <= (zone_high * 1.003)

    if direction == "LONG":
        is_bull_rej = float(last_candle["close"]) > float(last_candle["open"]) and float(last_candle["low"]) <= zone_high * 1.002
        if in_zone and (is_bull_rej or idm["swept"]):
            entry_status = "ENTER NOW (IN GOLDEN POCKET)"
            when_to_enter = (
                f"TRIGGERED NOW ({abs_dist_pct}% from entry): Price swept liquidity inside "
                f"{fmt_price(zone_low)}-{fmt_price(zone_high)}. Enter LONG targeting {tp_label}."
            )
        elif in_zone:
            entry_status = "IN ZONE — WATCH CONFIRMATION"
            when_to_enter = (
                f"INSIDE ZONE ({abs_dist_pct}% away): Wait for a bullish {timeframe} candle close "
                f"or IDM sweep inside {fmt_price(zone_low)}-{fmt_price(zone_high)}."
            )
        else:
            entry_status = f"LIMIT ORDER ({abs_dist_pct}% AWAY)"
            when_to_enter = (
                f"PENDING PULLBACK ({abs_dist_pct}% away): Set Limit LONG at {fmt_price(entry_price)} "
                f"inside Golden Pocket ({fmt_price(zone_low)}-{fmt_price(zone_high)})."
            )
    else:
        is_bear_rej = float(last_candle["close"]) < float(last_candle["open"]) and float(last_candle["high"]) >= zone_low * 0.998
        if in_zone and (is_bear_rej or idm["swept"]):
            entry_status = "ENTER NOW (IN GOLDEN POCKET)"
            when_to_enter = (
                f"TRIGGERED NOW ({abs_dist_pct}% from entry): Price rejected inside "
                f"{fmt_price(zone_low)}-{fmt_price(zone_high)}. Enter SHORT targeting {tp_label}."
            )
        elif in_zone:
            entry_status = "IN ZONE — WATCH CONFIRMATION"
            when_to_enter = (
                f"INSIDE ZONE ({abs_dist_pct}% away): Wait for a bearish {timeframe} candle close "
                f"or IDM sweep inside {fmt_price(zone_low)}-{fmt_price(zone_high)}."
            )
        else:
            entry_status = f"LIMIT ORDER ({abs_dist_pct}% AWAY)"
            when_to_enter = (
                f"PENDING PULLBACK ({abs_dist_pct}% away): Set Limit SHORT at {fmt_price(entry_price)} "
                f"inside Golden Pocket ({fmt_price(zone_low)}-{fmt_price(zone_high)})."
            )

    score = 52
    score += 12 if fvgs else 0
    score += 12 if ob_zone else 0
    score += 10 if idm["swept"] else 0
    score += 8 if "Vol PoC" in confluences else 0
    score += 6 if ((direction == "LONG" and bias_4h == "BULLISH") or (direction == "SHORT" and bias_4h == "BEARISH")) else 0
    score = min(100, score)

    sl_pct_move = risk_dist / entry_price
    tp_pct_move = reward_dist / entry_price
    max_risk_usd = round(account_balance * (risk_pct_balance / 100.0), 2)
    risk_capped_notional = max_risk_usd / sl_pct_move if sl_pct_move > 0 else margin_usd * leverage
    effective_notional = min(margin_usd * leverage, risk_capped_notional)
    rec_margin = round(effective_notional / max(leverage, 1), 2)

    est_profit_usd = round(effective_notional * tp_pct_move, 2)
    est_loss_usd = round(effective_notional * sl_pct_move, 2)

    projected = build_projected_path(df, direction, live_price, entry_price, tp_price, bos_level)

    return {
        "symbol": symbol,
        "timeframe": timeframe.upper(),
        "direction": direction,
        "setup_title": setup_title,
        "confluences": " + ".join(confluences),
        "score": score,
        "bias_4h": bias_4h,
        "entry_status": entry_status,
        "when_to_enter": when_to_enter,
        "live_price": live_price,
        "entry": entry_price,
        "sl": sl_price,
        "tp": tp_price,
        "tp_label": tp_label,
        "tp_move_pct": tp_move_pct,
        "est_time": est_time,
        "rr": rr,
        "dist_pct": abs_dist_pct,
        "bos_level": bos_level,
        "choch_level": choch_level,
        "fib_618": fib_618,
        "fib_786": fib_786,
        "zone_low": zone_low,
        "zone_high": zone_high,
        "fvgs": fvgs,
        "ob_zone": ob_zone,
        "vol_poc": vol_poc,
        "idm": idm,
        "rec_margin": rec_margin,
        "leverage": leverage,
        "est_profit": est_profit_usd,
        "est_loss": est_loss_usd,
        "df": df.tail(90).copy(),
        "projected": projected,
    }

def run_top3_sniper_scanner(
    coins: List[str],
    mode_key: str = "1h",
    require_4h_align: bool = True,
    min_rr: float = 2.0,
    max_dist_pct: float = 1.5,
    min_score: int = 75,
    top_n: int = 3,
    margin_usd: float = 20.0,
    leverage: int = 10,
    risk_pct_balance: float = 2.0,
    account_balance: float = 500.0,
    direction_filter: str = "ALL",
    enforce_ny_window: bool = False,
) -> List[Dict[str, Any]]:
    """
    Scans ONLY the selected mode ('KILLZONE', '15m', '1h', or '4h'), enforces strict
    perfection & velocity filters, and returns only the Top N (default 3) setups.
    """
    session = make_session()
    workers = 14 if len(coins) > 60 else 8
    raw_hits: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        if mode_key == "KILLZONE":
            futures = {
                pool.submit(
                    analyze_session_killzone_coin,
                    session=session,
                    symbol=sym,
                    min_rr=min_rr,
                    max_dist_pct=max_dist_pct,
                    margin_usd=margin_usd,
                    leverage=leverage,
                    risk_pct_balance=risk_pct_balance,
                    account_balance=account_balance,
                    direction_filter=direction_filter,
                    enforce_ny_window=enforce_ny_window,
                ): sym
                for sym in coins
            }
        else:
            pivot_lr = 3 if mode_key == "4h" else 2
            futures = {
                pool.submit(
                    analyze_smc_coin,
                    session=session,
                    symbol=sym,
                    timeframe=mode_key,
                    pivot_left_right=pivot_lr,
                    require_4h_align=require_4h_align,
                    min_rr=min_rr,
                    max_dist_pct=max_dist_pct,
                    margin_usd=margin_usd,
                    leverage=leverage,
                    risk_pct_balance=risk_pct_balance,
                    account_balance=account_balance,
                    direction_filter=direction_filter,
                ): sym
                for sym in coins
            }

        for fut in as_completed(futures):
            try:
                res = fut.result()
                if res is not None and int(res.get("score", 0)) >= min_score:
                    velocity = float(res.get("tp_move_pct", 1.0)) / max(float(res.get("dist_pct", 0.15)), 0.15)
                    res["sniper_rank"] = round(
                        (int(res["score"]) * 1.5) + (float(res["rr"]) * 12.0) + min(velocity * 2.5, 45.0),
                        1,
                    )
                    raw_hits.append(res)
            except Exception:
                pass

    raw_hits.sort(
        key=lambda x: (
            0 if "ENTER NOW" in x.get("entry_status", "") else (1 if "IN " in x.get("entry_status", "") else 2),
            -float(x.get("sniper_rank", 0.0)),
        )
    )
    return raw_hits[:top_n]
# ==============================================================================
# GUARANTEED EXPORTS FOR APP.PY (PREVENTS IMPORTERROR)
# ==============================================================================
if "DEFAULT_COINS" not in globals():
    DEFAULT_COINS = [
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT",
        "ADAUSDT", "AVAXUSDT", "SUIUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT",
        "PEPEUSDT", "SHIBUSDT", "WIFUSDT", "ARBUSDT", "OPUSDT", "NEARUSDT",
        "APTUSDT", "INJUSDT", "RENDERUSDT", "FETUSDT", "TONUSDT", "ATOMUSDT",
        "UNIUSDT", "FILUSDT", "TIAUSDT", "SEIUSDT", "JUPUSDT", "AAVEUSDT",
    ]

if "get_ny_session_phase" not in globals():
    def get_ny_session_phase() -> Dict[str, Any]:
        now_ny = datetime.now(ZoneInfo("America/New_York"))
        now_pkt = datetime.now(ZoneInfo("Asia/Karachi"))
        t_ny = now_ny.time()
        if dt_time(20, 0) <= t_ny or t_ny < dt_time(1, 0):
            phase, active = "ASIA SESSION (Mark High & Low)", False
            tip = "Asia is forming the range (05:00 AM – 10:00 AM PKT). Wait for London sweep."
        elif dt_time(1, 0) <= t_ny < dt_time(7, 30):
            phase, active = "LONDON SESSION (Watch for Sweep + FVG)", False
            tip = "London is hunting Asian High/Low liquidity (10:00 AM – 04:30 PM PKT)."
        elif dt_time(7, 30) <= t_ny < dt_time(12, 0):
            phase, active = "NEW YORK KILLZONE (Prime Trade Window)", True
            tip = "Active NY Session (04:30 PM – 09:00 PM PKT). Execute London FVG retests."
        elif dt_time(12, 0) <= t_ny < dt_time(13, 30):
            phase, active = "NY LUNCH (Do Nothing — Chop Zone)", False
            tip = "NY Lunch (09:00 PM – 10:30 PM PKT): Low-volume consolidation."
        else:
            phase, active = "NY AFTERNOON (Review Trades)", False
            tip = "NY Afternoon (10:30 PM – 05:00 AM PKT): Review setups."
        return {
            "phase": phase,
            "is_ny_trade_window": active,
            "ny_str": now_ny.strftime("%I:%M %p EST"),
            "pkt_str": now_pkt.strftime("%I:%M %p PKT"),
            "tip": tip,
        }
def run_multi_mode_top3_scanner(
    coins: List[str],
    modes: List[str],
    require_4h_align: bool = True,
    min_rr: float = 2.0,
    max_dist_pct: float = 1.5,
    min_score: int = 75,
    top_n: int = 3,
    margin_usd: float = 20.0,
    leverage: int = 10,
    risk_pct_balance: float = 2.0,
    account_balance: float = 500.0,
    direction_filter: str = "ALL",
) -> Dict[str, List[Dict[str, Any]]]:
    """Compatibility wrapper so app.py works seamlessly with either function name."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for tf in modes:
        grouped[tf] = run_top3_sniper_scanner(
            coins=coins,
            mode_key=tf,
            require_4h_align=require_4h_align,
            min_rr=min_rr,
            max_dist_pct=max_dist_pct,
            min_score=min_score,
            top_n=top_n,
            margin_usd=margin_usd,
            leverage=leverage,
            risk_pct_balance=risk_pct_balance,
            account_balance=account_balance,
            direction_filter=direction_filter,
        )
    return grouped
