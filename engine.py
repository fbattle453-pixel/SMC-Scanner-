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
    session.headers.update({"User-Agent": "Mozilla/5.0 SMC-Institutional-Bot/8.0"})
    return session

def fetch_top_liquid_usdt_pairs(limit: int = 120) -> List[str]:
    """
    Fetches the top N highest-volume 24/7 native crypto USDT perpetual pairs from OKX
    (or Gate.io fallback), excluding tokenized stock/forex/commodity perpetuals.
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
                    if not base.isalnum() or base in NON_CRYPTO_BASES:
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
                        base = c.replace("_USDT", "")
                        if not base.isalnum() or base in NON_CRYPTO_BASES:
                            continue
                        try:
                            vol = float(item.get("volume_24h_quote", 0))
                        except Exception:
                            vol = 0.0
                        gate_rows.append((f"{base}USDT", vol))
                gate_rows.sort(key=lambda x: x[1], reverse=True)
                if len(gate_rows) >= 40:
                    return [sym for sym, _ in gate_rows[:limit]]
    except Exception:
        pass

    return DEFAULT_SMC_COINS

def fetch_klines(session: requests.Session, symbol: str, interval: str = "1h", limit: int = 210) -> pd.DataFrame:
    base_coin = symbol[:-4] if symbol.endswith("USDT") else symbol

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
def detect_inducement_sweep(
    df: pd.DataFrame,
    imp_start_idx: int,
    direction: str,
    zone_low: float,
    zone_high: float,
) -> Dict[str, Any]:
    """
    Checks whether price recently swept an internal inducement high/low just before
    or inside the Golden Pocket + FVG/OB entry zone.
    """
    sub = df.iloc[imp_start_idx : len(df) - 1]
    if len(sub) < 5:
        return {"swept": False, "sweep_price": None, "sweep_idx": None}

    if direction == "LONG":
        mid_sub = sub.iloc[1:-1]
        if mid_sub.empty:
            return {"swept": False, "sweep_price": None, "sweep_idx": None}
        idm_level = float(mid_sub["low"].min())
        recent_tail = df.iloc[-4:]
        tail_min = float(recent_tail["low"].min())
        tail_close = float(df.iloc[-1]["close"])
        if tail_min < idm_level and tail_close > idm_level and tail_min <= zone_high * 1.005:
            sweep_idx = int(recent_tail["low"].idxmin())
            return {"swept": True, "sweep_price": tail_min, "sweep_idx": sweep_idx}
    else:
        mid_sub = sub.iloc[1:-1]
        if mid_sub.empty:
            return {"swept": False, "sweep_price": None, "sweep_idx": None}
        idm_level = float(mid_sub["high"].max())
        recent_tail = df.iloc[-4:]
        tail_max = float(recent_tail["high"].max())
        tail_close = float(df.iloc[-1]["close"])
        if tail_max > idm_level and tail_close < idm_level and tail_max >= zone_low * 0.995:
            sweep_idx = int(recent_tail["high"].idxmax())
            return {"swept": True, "sweep_price": tail_max, "sweep_idx": sweep_idx}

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
    """
    Selects the cleanest external liquidity target (4H swing, 1H/15m old high/low,
    or Fib -0.272 / -0.618 External Expansion) that satisfies min_rr.
    """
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
    """
    Constructs a realistic 5-step projected SMC price trajectory (pullback into
    entry zone -> bounce -> BOS retest -> expansion to TP) for chart overlay.
    """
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
    df_override: Optional[pd.DataFrame] = None,
    ctx_4h_override: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    df = df_override if (df_override is not None and not df_override.empty) else fetch_klines(session, symbol, interval=timeframe, limit=210)
    if df.empty or len(df) < 60:
        return None

    live_price = float(df["close"].iloc[-1])
    if live_price <= 0:
        return None

    ctx_4h = ctx_4h_override if ctx_4h_override is not None else get_4h_context(session, symbol)
    bias_4h = ctx_4h["bias"]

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

    if vol_poc is not None:
        if zone_low * 0.992 <= vol_poc <= zone_high * 1.008:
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
                f"AT ZONE ({abs_dist_pct}% away): Wait for a bullish 15m/1H rejection candle above {fmt_price(zone_low)} "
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
                f"AT ZONE ({abs_dist_pct}% away): Wait for a bearish 15m/1H rejection candle below {fmt_price(zone_high)} "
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
) -> List[Dict[str, Any]]:
    session = make_session()
    results: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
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
