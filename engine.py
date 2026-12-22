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
    df_override: Optional[pd.DataFrame] = None,
    ctx_4h_override: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    df = (
        df_override
        if (df_override is not None and not df_override.empty)
        else fetch_klines(session, symbol, interval=timeframe, limit=210)
    )
    if df.empty or len(df) < 60:
        return None

    live_price = float(df["close"].iloc[-1])
    if live_price <= 0:
        return None

    pivots = find_fractal_pivots(df, left=pivot_left_right, right=pivot_left_right)
    if len(pivots) < 4:
        return None

    direction = None
    bos_level = None
    choch_level = None
    imp_start_idx = None
    imp_end_idx = None
    imp_low = None
    imp_high = None

    last_p = pivots[-1]
    prev_same = None
    prev_opp = None
    for p in reversed(pivots[:-1]):
        if p["type"] == last_p["type"] and prev_same is None:
            prev_same = p
        elif p["type"] != last_p["type"] and prev_opp is None:
            prev_opp = p
        if prev_same and prev_opp:
            break

    if not prev_same or not prev_opp:
        return None

    if last_p["type"] == "HIGH" and last_p["price"] > prev_same["price"]:
        direction = "LONG"
        bos_level = prev_same["price"]
        choch_level = prev_opp["price"]
        imp_start_idx = prev_opp["idx"]
        imp_end_idx = last_p["idx"]
        imp_low = prev_opp["price"]
        imp_high = last_p["price"]
    elif last_p["type"] == "LOW" and last_p["price"] < prev_same["price"]:
        direction = "SHORT"
        bos_level = prev_same["price"]
        choch_level = prev_opp["price"]
        imp_start_idx = prev_opp["idx"]
        imp_end_idx = last_p["idx"]
        imp_low = last_p["price"]
        imp_high = prev_opp["price"]
    else:
        return None

    if direction_filter == "LONG" and direction != "LONG":
        return None
    if direction_filter == "SHORT" and direction != "SHORT":
        return None

    ctx_4h = ctx_4h_override if ctx_4h_override is not None else get_4h_context(session, symbol)
    bias_4h = ctx_4h["bias"]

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
    vol_poc = compute_volume_poc(df, imp_start_idx, len(df) - 1)
    idm = detect_inducement_sweep(df, imp_start_idx, direction, zone_low, zone_high)

    entry_price = (fib_618 + fib_786) / 2.0
    confluences = ["BOS", "Fib 0.618–0.786"]

    if fvgs:
        best_fvg = fvgs[-1]
        entry_price = (entry_price + best_fvg["mid"]) / 2.0
        confluences.append("FVG")

    if ob_zone:
        ob_mid = (ob_zone["low"] + ob_zone["high"]) / 2.0
        entry_price = (entry_price * 0.65) + (ob_mid * 0.35)
        confluences.append("OB")

    if vol_poc is not None and (zone_low * 0.992 <= vol_poc <= zone_high * 1.008):
        entry_price = (entry_price * 0.75) + (vol_poc * 0.25)
        confluences.append("Vol PoC")

    if idm["swept"]:
        confluences.insert(0, "IDM Sweep")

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
        atr = imp_range * 0.12

    if direction == "LONG":
        struct_low = imp_low
        if ob_zone:
            struct_low = min(struct_low, ob_zone["low"])
        if idm["swept"] and idm["sweep_price"] is not None:
            struct_low = min(struct_low, idm["sweep_price"])
        sl_price = struct_low - (0.35 * atr)
        if sl_price >= entry_price:
            sl_price = entry_price - max(atr, entry_price * 0.008)
    else:
        struct_high = imp_high
        if ob_zone:
            struct_high = max(struct_high, ob_zone["high"])
        if idm["swept"] and idm["sweep_price"] is not None:
            struct_high = max(struct_high, idm["sweep_price"])
        sl_price = struct_high + (0.35 * atr)
        if sl_price <= entry_price:
            sl_price = entry_price + max(atr, entry_price * 0.008)

    tp_price, tp_label = pick_external_tp(
        direction=direction,
        entry=entry_price,
        sl=sl_price,
        imp_low=imp_low,
        imp_high=imp_high,
        pivots=pivots,
        ctx_4h=ctx_4h,
        min_rr=min_rr,
    )

    risk_dist = abs(entry_price - sl_price)
    reward_dist = abs(tp_price - entry_price)
    if risk_dist <= 0:
        return None
    rr = round(reward_dist / risk_dist, 2)
    if rr < min_rr:
        return None

    dist_pct = ((live_price - entry_price) / entry_price) * 100.0
    abs_dist_pct = round(abs(dist_pct), 2)
    if abs_dist_pct > max_dist_pct:
        return None

    tp_move_pct = round((reward_dist / entry_price) * 100.0, 2)
    if timeframe == "15m":
        if tp_move_pct <= 2.5:
            est_time = "Est. 30m–2h (Scalp)"
        elif tp_move_pct <= 5.5:
            est_time = "Est. 2h–6h (Intraday)"
        else:
            est_time = "Est. 6h–18h (Extended)"
    elif timeframe == "1h":
        if tp_move_pct <= 4.5:
            est_time = "Est. 3h–10h (Intraday)"
        elif tp_move_pct <= 10.0:
            est_time = "Est. 10h–24h (Short Swing)"
        else:
            est_time = "Est. 1–3 Days (Swing)"
    else:
        if tp_move_pct <= 8.0:
            est_time = "Est. 1–2 Days (Swing)"
        else:
            est_time = "Est. 2–5 Days (Macro Swing)"

    last_c = df.iloc[-1]
    prev_c = df.iloc[-2]
    is_bull_rej = float(last_c["close"]) > float(last_c["open"]) and float(last_c["low"]) <= zone_high * 1.003
    is_bear_rej = float(last_c["close"]) < float(last_c["open"]) and float(last_c["high"]) >= zone_low * 0.997

    in_zone = (zone_low * 0.996) <= live_price <= (zone_high * 1.004)
    if direction == "LONG":
        if in_zone and (is_bull_rej or float(last_c["close"]) > float(prev_c["close"])):
            entry_status = "ENTER NOW (IN ZONE)"
            when_to_enter = (
                f"CONFIRMED BOUNCE ({abs_dist_pct}% from entry): Price ({fmt_price(live_price)}) is rejecting the "
                f"{' + '.join(confluences[:3])} zone. Enter LONG around {fmt_price(entry_price)} targeting {tp_label} ({fmt_price(tp_price)})."
            )
        elif in_zone:
            entry_status = "IN ZONE — WATCH CANDLE"
            when_to_enter = (
                f"AT ZONE ({abs_dist_pct}% away): Wait for a bullish rejection candle above {fmt_price(zone_low)} "
                f"before entering LONG at {fmt_price(entry_price)}."
            )
        else:
            entry_status = f"LIMIT ORDER ({abs_dist_pct}% AWAY)"
            when_to_enter = (
                f"PENDING PULLBACK ({abs_dist_pct}% away): Set a Limit LONG at {fmt_price(entry_price)} inside the "
                f"Golden Pocket ({fmt_price(zone_low)}–{fmt_price(zone_high)}). Do not chase at {fmt_price(live_price)}."
            )
    else:
        if in_zone and (is_bear_rej or float(last_c["close"]) < float(prev_c["close"])):
            entry_status = "ENTER NOW (IN ZONE)"
            when_to_enter = (
                f"CONFIRMED REJECTION ({abs_dist_pct}% from entry): Price ({fmt_price(live_price)}) is rejecting the "
                f"{' + '.join(confluences[:3])} zone. Enter SHORT around {fmt_price(entry_price)} targeting {tp_label} ({fmt_price(tp_price)})."
            )
        elif in_zone:
            entry_status = "IN ZONE — WATCH CANDLE"
            when_to_enter = (
                f"AT ZONE ({abs_dist_pct}% away): Wait for a bearish rejection candle below {fmt_price(zone_high)} "
                f"before entering SHORT at {fmt_price(entry_price)}."
            )
        else:
            entry_status = f"LIMIT ORDER ({abs_dist_pct}% AWAY)"
            when_to_enter = (
                f"PENDING RALLY ({abs_dist_pct}% away): Set a Limit SHORT at {fmt_price(entry_price)} inside the "
                f"Golden Pocket ({fmt_price(zone_low)}–{fmt_price(zone_high)}). Do not chase at {fmt_price(live_price)}."
            )

    score = 55
    if idm["swept"]:
        score += 15
    if fvgs:
        score += 10
    if ob_zone:
        score += 8
    if vol_poc is not None and (zone_low * 0.992 <= vol_poc <= zone_high * 1.008):
        score += 7
    if (direction == "LONG" and bias_4h == "BULLISH") or (direction == "SHORT" and bias_4h == "BEARISH"):
        score += 5
    if abs_dist_pct <= 0.6:
        score += 5
    score = min(100, score)

    sl_pct_move = risk_dist / entry_price
    tp_pct_move = reward_dist / entry_price

    max_risk_usd = round(account_balance * (risk_pct_balance / 100.0), 2)
    risk_capped_notional = max_risk_usd / sl_pct_move if sl_pct_move > 0 else margin_usd * leverage
    user_notional = margin_usd * leverage
    effective_notional = min(user_notional, risk_capped_notional)
    rec_margin = round(effective_notional / max(leverage, 1), 2)

    est_profit_usd = round(effective_notional * tp_pct_move, 2)
    est_loss_usd = round(effective_notional * sl_pct_move, 2)

    projected = build_projected_path(df, direction, live_price, entry_price, tp_price, bos_level)

    return {
        "symbol": symbol,
        "timeframe": timeframe.upper(),
        "direction": direction,
        "setup_title": f"{' + '.join(confluences[:3])}",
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
        "df": df.tail(110).copy(),
        "projected": projected,
    }


def run_smc_scanner(
    coins: List[str],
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
) -> List[Dict[str, Any]]:
    session = make_session()
    results: List[Dict[str, Any]] = []
    workers = 14 if len(coins) > 60 else 8

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                analyze_smc_coin,
                session=session,
                symbol=sym,
                timeframe=timeframe,
                pivot_left_right=pivot_left_right,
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
                if res is not None:
                    results.append(res)
            except Exception:
                pass

    results.sort(
        key=lambda x: (
            0 if "ENTER NOW" in x.get("entry_status", "") else 1,
            -int(x.get("score", 0)),
            float(x.get("dist_pct", 99.0)),
        )
    )
    return results
