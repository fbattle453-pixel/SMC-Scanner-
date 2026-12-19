from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BINANCE_FAPI_BASE = "https://binance.com"
BYBIT_API_BASE = "https://bybit.com"
MEXC_CONTRACT_BASE = "https://mexc.com"
PKT_TZ = ZoneInfo("Asia/Karachi")

DEFAULT_SWING_COINS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT",
    "ADAUSDT", "AVAXUSDT", "SUIUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT",
]

FAVORABLE_PKT_WINDOWS = [
    (14, 5, 15, 15, "Afternoon Window (02:05 PM – 03:15 PM PKT | Post-London Open)"),
    (20, 5, 21, 30, "Primary US Window (08:05 PM – 09:30 PM PKT | Post-US Open)"),
]

def get_pkt_window_status(now_pkt: Optional[datetime] = None) -> Dict[str, Any]:
    dt = now_pkt or datetime.now(PKT_TZ)
    minute = dt.minute
    mins_since_midnight = dt.hour * 60 + minute

    if minute >= 58 or minute <= 4:
        wait_mins = (60 - minute + 5) if minute >= 58 else (5 - minute)
        return {
            "is_favorable": False,
            "is_rollover": True,
            "status_label": "CANDLE ROLLOVER PAUSE (:58–:04)",
            "message": f"1H/4H candle closing & OI/Volume settling. Resumes at :05 (~{wait_mins}m).",
            "windows_text": "02:05 PM – 03:15 PM PKT  |  08:05 PM – 09:30 PM PKT (Pauses :58–:04 hourly)",
        }

    for sh, sm, eh, em, label in FAVORABLE_PKT_WINDOWS:
        start_m = sh * 60 + sm
        end_m = eh * 60 + em
        if start_m <= mins_since_midnight <= end_m:
            mins_left = end_m - mins_since_midnight
            return {
                "is_favorable": True,
                "is_rollover": False,
                "status_label": "HIGH-TRUST WINDOW ACTIVE",
                "message": f"{label} — {mins_left}m remaining in optimal low-slippage window.",
                "windows_text": "02:05 PM – 03:15 PM PKT  |  08:05 PM – 09:30 PM PKT (Pauses :58–:04 hourly)",
            }

    upcoming = []
    for sh, sm, eh, em, label in FAVORABLE_PKT_WINDOWS:
        start_m = sh * 60 + sm
        diff = start_m - mins_since_midnight
        if diff < 0:
            diff += 24 * 60
        upcoming.append((diff, f"{sh % 12 or 12:02d}:{sm:02d} {'PM' if sh >= 12 else 'AM'} PKT"))
    upcoming.sort(key=lambda x: x[0])
    next_diff, next_str = upcoming[0]
    hrs, rem_m = divmod(next_diff, 60)

    return {
        "is_favorable": False,
        "is_rollover": False,
        "status_label": "AVOIDANCE / LOW-TRUST ZONE",
        "message": f"Outside high-trust PKT windows (skips fakeouts & thin liquidity). Next window: {next_str} (in {hrs}h {rem_m}m).",
        "windows_text": "02:05 PM – 03:15 PM PKT  |  08:05 PM – 09:30 PM PKT (Pauses :58–:04 hourly)",
    }

def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=1,
        backoff_factor=0.2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 SwingScanner/2.2"})
    return session
BINANCE_FAPI_BASE = "https://fapi." + "binance.com"
BYBIT_API_BASE = "https://api." + "bybit.com"
MEXC_CONTRACT_BASE = "https://contract." + "mexc.com"

def _to_mexc_symbol(symbol: str) -> str:
    return symbol[:-4] + "_USDT" if symbol.endswith("USDT") else symbol

def fetch_klines(session: requests.Session, symbol: str, interval: str, limit: int = 220) -> pd.DataFrame:
    # 1. Try Binance Futures
    try:
        r = session.get(
            f"{BINANCE_FAPI_BASE}/fapi/v1/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
            timeout=5,
        )
        if r.status_code == 200:
            raw = r.json()
            if isinstance(raw, list) and len(raw) >= 50:
                cols = [
                    "open_time", "open", "high", "low", "close", "volume",
                    "close_time", "quote_vol", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
                ]
                df = pd.DataFrame(raw, columns=cols)
                for c in ["open", "high", "low", "close", "volume", "quote_vol"]:
                    df[c] = df[c].astype(float)
                df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
                return df
    except Exception:
        pass

    # 2. Fallback to Bybit V5 Linear Perpetual
    bybit_map = {"1h": "60", "4h": "240", "1d": "D"}
    try:
        r = session.get(
            f"{BYBIT_API_BASE}/v5/market/kline",
            params={"category": "linear", "symbol": symbol, "interval": bybit_map[interval], "limit": limit},
            timeout=6,
        )
        if r.status_code == 200:
            rows = r.json().get("result", {}).get("list", [])
            if len(rows) >= 50:
                rows = list(reversed(rows))
                df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "quote_vol"])
                for c in ["open", "high", "low", "close", "volume", "quote_vol"]:
                    df[c] = df[c].astype(float)
                df["open_time"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms", utc=True)
                return df
    except Exception:
        pass

    # 3. Fallback to MEXC USDT Futures
    mexc_map = {"1h": "Hour1", "4h": "Hour4", "1d": "Day1"}
    mexc_sym = _to_mexc_symbol(symbol)
    r = session.get(
        f"{MEXC_CONTRACT_BASE}/api/v1/contract/kline/{mexc_sym}",
        params={"interval": mexc_map[interval]},
        timeout=7,
    )
    r.raise_for_status()
    data = r.json().get("data", {})
    times = data.get("time", [])
    if not times:
        return pd.DataFrame()
    df = pd.DataFrame({
        "open_time": pd.to_datetime(times[-limit:], unit="s", utc=True),
        "open": [float(x) for x in data["open"][-limit:]],
        "high": [float(x) for x in data["high"][-limit:]],
        "low": [float(x) for x in data["low"][-limit:]],
        "close": [float(x) for x in data["close"][-limit:]],
        "volume": [float(x) for x in data["vol"][-limit:]],
        "quote_vol": [float(x) for x in data.get("amount", data["vol"])[-limit:]],
    })
    return df

def fetch_mark_and_funding(session: requests.Session, symbol: str) -> Dict[str, float]:
    # 1. Binance
    try:
        r = session.get(f"{BINANCE_FAPI_BASE}/fapi/v1/premiumIndex", params={"symbol": symbol}, timeout=4)
        if r.status_code == 200:
            d = r.json()
            return {"mark_price": float(d.get("markPrice", 0.0)), "funding_rate": float(d.get("lastFundingRate", 0.0))}
    except Exception:
        pass

    # 2. Bybit
    try:
        r = session.get(
            f"{BYBIT_API_BASE}/v5/market/tickers",
            params={"category": "linear", "symbol": symbol},
            timeout=5,
        )
        if r.status_code == 200:
            items = r.json().get("result", {}).get("list", [])
            if items:
                return {
                    "mark_price": float(items[0].get("markPrice", 0.0)),
                    "funding_rate": float(items[0].get("fundingRate", 0.0)),
                }
    except Exception:
        pass

    # 3. MEXC
    try:
        mexc_sym = _to_mexc_symbol(symbol)
        r = session.get(f"{MEXC_CONTRACT_BASE}/api/v1/contract/ticker", params={"symbol": mexc_sym}, timeout=5)
        if r.status_code == 200:
            d = r.json().get("data", {})
            return {
                "mark_price": float(d.get("fairPrice", d.get("lastPrice", 0.0))),
                "funding_rate": float(d.get("fundingRate", 0.0)),
            }
    except Exception:
        pass
    return {"mark_price": 0.0, "funding_rate": 0.0}

def fetch_oi_change_1h(session: requests.Session, symbol: str) -> float:
    # 1. Binance
    try:
        r = session.get(
            f"{BINANCE_FAPI_BASE}/futures/data/openInterestHist",
            params={"symbol": symbol, "period": "15m", "limit": 6},
            timeout=4,
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and len(data) >= 5:
                oi_now = float(data[-1]["sumOpenInterestValue"])
                oi_1h = float(data[-5]["sumOpenInterestValue"])
                if oi_1h > 0:
                    return (oi_now - oi_1h) / oi_1h
    except Exception:
        pass

    # 2. Bybit
    try:
        r = session.get(
            f"{BYBIT_API_BASE}/v5/market/open-interest",
            params={"category": "linear", "symbol": symbol, "intervalTime": "15min", "limit": 6},
            timeout=5,
        )
        if r.status_code == 200:
            items = r.json().get("result", {}).get("list", [])
            if len(items) >= 5:
                oi_now = float(items[0]["openInterest"])
                oi_1h = float(items[4]["openInterest"])
                if oi_1h > 0:
                    return (oi_now - oi_1h) / oi_1h
    except Exception:
        pass
    return 0.0

def fetch_taker_buy_ratio_1h(session: requests.Session, symbol: str) -> float:
    # 1. Binance
    try:
        r = session.get(
            f"{BINANCE_FAPI_BASE}/futures/data/takerlongshortRatio",
            params={"symbol": symbol, "period": "15m", "limit": 4},
            timeout=4,
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data:
                avg_bs = float(np.mean([float(x["buySellRatio"]) for x in data]))
                return avg_bs / (1.0 + avg_bs)
    except Exception:
        pass

    # 2. Bybit Account Long/Short Ratio fallback
    try:
        r = session.get(
            f"{BYBIT_API_BASE}/v5/market/account-ratio",
            params={"category": "linear", "symbol": symbol, "period": "15min", "limit": 4},
            timeout=5,
        )
        if r.status_code == 200:
            items = r.json().get("result", {}).get("list", [])
            if items:
                return float(np.mean([float(x["buyRatio"]) for x in items]))
    except Exception:
        pass
    return 0.5

def fetch_orderbook_imbalance(session: requests.Session, symbol: str) -> float:
    # 1. Binance
    try:
        r = session.get(f"{BINANCE_FAPI_BASE}/fapi/v1/depth", params={"symbol": symbol, "limit": 20}, timeout=4)
        if r.status_code == 200:
            d = r.json()
            bid_vol = sum(float(p) * float(q) for p, q in d.get("bids", []))
            ask_vol = sum(float(p) * float(q) for p, q in d.get("asks", []))
            if bid_vol + ask_vol > 0:
                return (bid_vol - ask_vol) / (bid_vol + ask_vol)
    except Exception:
        pass

    # 2. Bybit
    try:
        r = session.get(
            f"{BYBIT_API_BASE}/v5/market/orderbook",
            params={"category": "linear", "symbol": symbol, "limit": 25},
            timeout=5,
        )
        if r.status_code == 200:
            d = r.json().get("result", {})
            bid_vol = sum(float(p) * float(q) for p, q in d.get("b", []))
            ask_vol = sum(float(p) * float(q) for p, q in d.get("a", []))
            if bid_vol + ask_vol > 0:
                return (bid_vol - ask_vol) / (bid_vol + ask_vol)
    except Exception:
        pass

    # 3. MEXC
    try:
        mexc_sym = _to_mexc_symbol(symbol)
        r = session.get(f"{MEXC_CONTRACT_BASE}/api/v1/contract/depth/{mexc_sym}", params={"limit": 20}, timeout=5)
        if r.status_code == 200:
            d = r.json().get("data", {})
            bid_vol = sum(float(x[0]) * float(x[1]) for x in d.get("bids", []))
            ask_vol = sum(float(x[0]) * float(x[1]) for x in d.get("asks", []))
            if bid_vol + ask_vol > 0:
                return (bid_vol - ask_vol) / (bid_vol + ask_vol)
    except Exception:
        pass
    return 0.0
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]

    df["ema9"] = close.ewm(span=9, adjust=False).mean()
    df["ema21"] = close.ewm(span=21, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()
    df["ema200"] = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df["atr_pct"] = df["atr"] / close

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr"].replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr"].replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df["bb_upper"] = bb_mid + 2 * bb_std
    df["bb_lower"] = bb_mid - 2 * bb_std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / bb_mid.replace(0, np.nan)

    df["rvol"] = vol / vol.rolling(20).mean().replace(0, np.nan)
    tp = (high + low + close) / 3.0
    df["vwap"] = (tp * vol).rolling(24).sum() / vol.rolling(24).sum().replace(0, np.nan)
    return df

def trend_state(df: pd.DataFrame, idx: int = -2) -> Dict[str, Any]:
    if len(df) < 55:
        return {"trend": "NEUTRAL", "adx": 0.0, "close": 0.0}
    row = df.iloc[idx]
    c = float(row["close"])
    e21 = float(row["ema21"])
    e50 = float(row["ema50"])
    adx = float(row["adx"]) if not np.isnan(row["adx"]) else 0.0
    if c > e21 > e50:
        tr = "BULL"
    elif c < e21 < e50:
        tr = "BEAR"
    else:
        tr = "NEUTRAL"
    return {"trend": tr, "adx": adx, "close": c}

def swing_levels(df: pd.DataFrame, lookback: int = 24) -> Tuple[float, float]:
    sub = df.iloc[-lookback:]
    return float(sub["high"].max()), float(sub["low"].min())

def _scan_tf_patterns(df: pd.DataFrame, tf_label: str) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    if len(df) < 20:
        return found

    c1, c2, c3 = df.iloc[-2], df.iloc[-3], df.iloc[-4]
    o1, h1, l1, cl1 = float(c1["open"]), float(c1["high"]), float(c1["low"]), float(c1["close"])
    o2, h2, l2, cl2 = float(c2["open"]), float(c2["high"]), float(c2["low"]), float(c2["close"])
    o3, h3, l3, cl3 = float(c3["open"]), float(c3["high"]), float(c3["low"]), float(c3["close"])

    rng1, body1 = max(h1 - l1, 1e-12), abs(cl1 - o1)
    upper1, lower1 = h1 - max(o1, cl1), min(o1, cl1) - l1
    rng2, body2 = max(h2 - l2, 1e-12), abs(cl2 - o2)
    rng3, body3 = max(h3 - l3, 1e-12), abs(cl3 - o3)

    is_4h = tf_label == "4H"
    w_single = 6 if is_4h else 4
    w_star = 8 if is_4h else 5
    w_flag = 9 if is_4h else 6

    prior_close = float(df.iloc[-7]["close"])
    recent_drop = cl2 < prior_close * 0.994
    recent_rise = cl2 > prior_close * 1.006

    if lower1 >= body1 * 2.0 and upper1 <= rng1 * 0.18 and (body1 / rng1) <= 0.35 and recent_drop:
        found.append({"tag": f"{tf_label}-Hammer", "direction": "LONG", "bonus": w_single})
    if upper1 >= body1 * 2.0 and lower1 <= rng1 * 0.18 and (body1 / rng1) <= 0.35 and recent_rise:
        found.append({"tag": f"{tf_label}-ShootStar", "direction": "SHORT", "bonus": w_single})

    if cl2 < o2 and cl1 > o1 and o1 <= cl2 * 1.001 and cl1 >= o2 and body1 > body2 * 1.05:
        found.append({"tag": f"{tf_label}-BullEngulf", "direction": "LONG", "bonus": w_single})
    if cl2 > o2 and cl1 < o1 and o1 >= cl2 * 0.999 and cl1 <= o2 and body1 > body2 * 1.05:
        found.append({"tag": f"{tf_label}-BearEngulf", "direction": "SHORT", "bonus": w_single})

    mid3 = (o3 + cl3) / 2.0
    if cl3 < o3 and (body3 / rng3) >= 0.45 and (body2 / rng2) <= 0.35 and cl1 > o1 and (body1 / rng1) >= 0.45 and cl1 > mid3:
        found.append({"tag": f"{tf_label}-MorningStar", "direction": "LONG", "bonus": w_star})
    if cl3 > o3 and (body3 / rng3) >= 0.45 and (body2 / rng2) <= 0.35 and cl1 < o1 and (body1 / rng1) >= 0.45 and cl1 < mid3:
        found.append({"tag": f"{tf_label}-EveningStar", "direction": "SHORT", "bonus": w_star})

    pole_start, pole_mid = float(df.iloc[-12]["close"]), float(df.iloc[-6]["close"])
    flag_df = df.iloc[-6:-2]
    flag_high, flag_low = float(flag_df["high"].max()), float(flag_df["low"].min())
    flag_span_pct = (flag_high - flag_low) / max(pole_mid, 1e-12)
    rvol1 = float(c1["rvol"]) if not np.isnan(c1["rvol"]) else 1.0

    if (pole_mid - pole_start) / max(pole_start, 1e-12) >= 0.022 and flag_span_pct <= 0.025 and flag_low > pole_start + (pole_mid - pole_start) * 0.45 and cl1 > o1 and cl1 > flag_high and rvol1 >= 1.15:
        found.append({"tag": f"{tf_label}-BullFlag", "direction": "LONG", "bonus": w_flag})
    if (pole_start - pole_mid) / max(pole_start, 1e-12) >= 0.022 and flag_span_pct <= 0.025 and flag_high < pole_start - (pole_start - pole_mid) * 0.45 and cl1 < o1 and cl1 < flag_low and rvol1 >= 1.15:
        found.append({"tag": f"{tf_label}-BearFlag", "direction": "SHORT", "bonus": w_flag})

    return found

def detect_candlestick_patterns(df_1h: pd.DataFrame, df_4h: pd.DataFrame) -> List[Dict[str, Any]]:
    return _scan_tf_patterns(df_1h, "1H") + _scan_tf_patterns(df_4h, "4H")
def detect_big_move_setup(df_1h: pd.DataFrame, df_4h: pd.DataFrame, df_1d: pd.DataFrame) -> Dict[str, Any]:
    if len(df_1h) < 60 or len(df_4h) < 60:
        return {"valid": False}

    c1, c2, live = df_1h.iloc[-2], df_1h.iloc[-3], df_1h.iloc[-1]
    close, open_, high, low = float(c1["close"]), float(c1["open"]), float(c1["high"]), float(c1["low"])
    live_close, live_open = float(live["close"]), float(live["open"])

    ema9, ema21, ema50, ema200 = float(c1["ema9"]), float(c1["ema21"]), float(c1["ema50"]), float(c1["ema200"])
    vwap, rsi, adx = float(c1["vwap"]), float(c1["rsi"]), float(c1["adx"])
    rvol = float(c1["rvol"]) if not np.isnan(c1["rvol"]) else 1.0
    atr_pct = float(c1["atr_pct"]) if not np.isnan(c1["atr_pct"]) else 0.01
    bb_width = float(c1["bb_width"]) if not np.isnan(c1["bb_width"]) else 0.05
    bb_upper, bb_lower = float(c1["bb_upper"]), float(c1["bb_lower"])

    recent_bb = df_1h["bb_width"].iloc[-50:-1].dropna()
    bb_squeeze = len(recent_bb) >= 20 and bb_width <= float(np.percentile(recent_bb, 30))

    s4h = trend_state(df_4h, -2)
    s1d = trend_state(df_1d, -2) if len(df_1d) >= 55 else {"trend": "NEUTRAL", "adx": 0.0, "close": close}

    c4h, c4h_live = df_4h.iloc[-2], df_4h.iloc[-1]
    golden_cross_4h = float(c4h["ema9"]) > float(c4h["ema21"]) > float(c4h["ema50"]) and float(c4h_live["close"]) > float(c4h_live["open"])
    death_cross_4h = float(c4h["ema9"]) < float(c4h["ema21"]) < float(c4h["ema50"]) and float(c4h_live["close"]) < float(c4h_live["open"])

    sh4, sl4 = swing_levels(df_4h.iloc[:-2], lookback=24)
    sh1_12, sl1_12 = swing_levels(df_1h.iloc[:-1], lookback=12)
    rng = max(high - low, 1e-12)
    upper_wick, lower_wick = high - max(open_, close), min(open_, close) - low
    is_bull_bar, is_bear_bar = close > open_, close < open_

    patterns = detect_candlestick_patterns(df_1h, df_4h)
    candidates: List[Dict[str, Any]] = []

    if is_bull_bar and close > ema9 > ema21 and close > vwap and rvol >= 1.35 and 52 <= rsi <= 74:
        if bb_squeeze or (not np.isnan(sh4) and close > sh4 * 0.998):
            candidates.append({"direction": "LONG", "setup": "BREAKOUT", "reason": "1H Squeeze Breakout + RVOL Surge" if bb_squeeze else "1H Breakout Above 4H High"})

    if is_bear_bar and close < ema9 < ema21 and close < vwap and rvol >= 1.35 and 26 <= rsi <= 48:
        if bb_squeeze or (not np.isnan(sl4) and close < sl4 * 1.002):
            candidates.append({"direction": "SHORT", "setup": "BREAKOUT", "reason": "1H Squeeze Breakdown + RVOL Surge" if bb_squeeze else "1H Breakdown Below 4H Low"})

    if s4h["trend"] == "BULL" and close > ema50 and ema21 > ema50:
        if (low <= ema21 * 1.003 or low <= vwap * 1.003) and close > ema21 and is_bull_bar and rvol >= 1.15 and 46 <= rsi <= 66:
            candidates.append({"direction": "LONG", "setup": "PULLBACK", "reason": "4H Uptrend + 1H EMA21/VWAP Bounce"})

    if s4h["trend"] == "BEAR" and close < ema50 and ema21 < ema50:
        if (high >= ema21 * 0.997 or high >= vwap * 0.997) and close < ema21 and is_bear_bar and rvol >= 1.15 and 34 <= rsi <= 54:
            candidates.append({"direction": "SHORT", "setup": "PULLBACK", "reason": "4H Downtrend + 1H EMA21/VWAP Rejection"})

    if not np.isnan(sl4) and low < sl4 * 0.997 and close > sl4 and rvol >= 1.25 and rsi <= 45.0 and live_close < live_open * 1.002 and live_close >= close * 0.999 and not death_cross_4h:
        candidates.append({"direction": "LONG", "setup": "LIQ-SWEEP", "reason": f"Liquidity Sweep Below 4H Low ({sl4:.4f})"})

    if not np.isnan(sh4) and high > sh4 * 1.003 and close < sh4 and rvol >= 1.25 and rsi >= 55.0 and live_close < live_open and live_close < close and not golden_cross_4h:
        candidates.append({"direction": "SHORT", "setup": "LIQ-SWEEP", "reason": f"Liquidity Sweep Above 4H High ({sh4:.4f})"})

    if rsi <= 32.0 and low <= bb_lower * 1.002 and (lower_wick / rng >= 0.40 or (is_bull_bar and close > float(c2["open"]))) and rvol >= 1.30 and live_close >= close * 0.999:
        candidates.append({"direction": "LONG", "setup": "REVERSAL", "reason": f"Oversold RSI ({rsi:.1f}) + BB Lower Rejection"})

    if rsi >= 68.0 and high >= bb_upper * 0.998 and (upper_wick / rng >= 0.40 or (is_bear_bar and close < float(c2["open"]))) and rvol >= 1.30 and live_close < live_open and live_close < close:
        candidates.append({"direction": "SHORT", "setup": "REVERSAL", "reason": f"Overbought RSI ({rsi:.1f}) + BB Upper Rejection"})

    if not candidates:
        return {"valid": False}

    priority = {"BREAKOUT": 4, "PULLBACK": 3, "LIQ-SWEEP": 2, "REVERSAL": 1}
    candidates.sort(key=lambda x: priority[x["setup"]], reverse=True)
    chosen = candidates[0]
    direction, setup_type = chosen["direction"], chosen["setup"]

    tech_score = 0
    if direction == "LONG":
        tech_score += 18 if s4h["trend"] == "BULL" else (8 if s4h["trend"] == "NEUTRAL" else 0)
        tech_score += 10 if s1d["trend"] == "BULL" else 0
        tech_score += 7 if close > ema200 else 0
    else:
        tech_score += 18 if s4h["trend"] == "BEAR" else (8 if s4h["trend"] == "NEUTRAL" else 0)
        tech_score += 10 if s1d["trend"] == "BEAR" else 0
        tech_score += 7 if close < ema200 else 0

    tech_score += 16 if rvol >= 2.0 else (12 if rvol >= 1.5 else (8 if rvol >= 1.2 else 0))
    tech_score += 10 if adx >= 25.0 else (5 if adx >= 18.0 else 0)
    if (direction == "LONG" and (close - low) / rng >= 0.65) or (direction == "SHORT" and (high - close) / rng >= 0.65):
        tech_score += 4

    aligned_patterns, opposing_patterns, pattern_bonus = [], [], 0
    for p in patterns:
        if p["direction"] == direction:
            aligned_patterns.append(p["tag"])
            pattern_bonus += int(p["bonus"])
        else:
            opposing_patterns.append(p["tag"])

    for opp in opposing_patterns:
        if opp.startswith("4H-") or "Flag" in opp:
            return {"valid": False}

    pattern_bonus = min(12, pattern_bonus)
    tech_score += pattern_bonus

    return {
        "valid": True,
        "direction": direction,
        "setup": setup_type,
        "reason": chosen["reason"],
        "tech_score": min(75, tech_score),
        "patterns": ", ".join(aligned_patterns) if aligned_patterns else "None",
        "patterns_list": aligned_patterns,
        "pattern_bonus": pattern_bonus,
        "atr_pct": atr_pct,
        "rvol": rvol,
        "rsi": rsi,
        "adx": adx,
        "trend_4h": s4h["trend"],
        "trend_1d": s1d["trend"],
        "sh4": sh4,
        "sl4": sl4,
        "sh1_12": sh1_12,
        "sl1_12": sl1_12,
        "ema21": ema21,
        "vwap": vwap,
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
    }

def get_btc_swing_regime(session: requests.Session) -> Dict[str, Any]:
    try:
        df_1h = add_indicators(fetch_klines(session, "BTCUSDT", "1h", limit=60))
        df_4h = add_indicators(fetch_klines(session, "BTCUSDT", "4h", limit=120))
        df_1d = add_indicators(fetch_klines(session, "BTCUSDT", "1d", limit=120))

        s4, s1d = trend_state(df_4h, -2), trend_state(df_1d, -2)
        live_1h, prev_1h = df_1h.iloc[-1], df_1h.iloc[-2]
        live_open, live_close = float(live_1h["open"]), float(live_1h["close"])
        live_chg = (live_close - live_open) / max(live_open, 1e-9)
        prev_chg = (float(prev_1h["close"]) - float(prev_1h["open"])) / max(float(prev_1h["open"]), 1e-9)
        btc_rvol = float(live_1h["rvol"]) if not np.isnan(live_1h["rvol"]) else 1.0

        live_surge = "NONE"
        if live_chg >= 0.0075 or (live_chg + prev_chg >= 0.012 and live_close > float(live_1h["ema21"])) or (btc_rvol >= 1.5 and live_chg >= 0.005):
            live_surge = "PUMP"
        elif live_chg <= -0.0075 or (live_chg + prev_chg <= -0.012 and live_close < float(live_1h["ema21"])) or (btc_rvol >= 1.5 and live_chg <= -0.005):
            live_surge = "DUMP"

        bias = "BULL" if (s4["trend"] == "BULL" and s1d["trend"] != "BEAR") else ("BEAR" if (s4["trend"] == "BEAR" and s1d["trend"] != "BULL") else "NEUTRAL")
        surge_txt = f" | 🚨 LIVE {live_surge} ({live_chg*100:+.2f}%)" if live_surge != "NONE" else f" | 1H {live_chg*100:+.2f}%"
        return {
            "bias": bias,
            "live_surge": live_surge,
            "summary": f"BTC ${live_close:,.1f} ({bias}{surge_txt})",
        }
    except Exception:
        return {"bias": "NEUTRAL", "live_surge": "NONE", "summary": "BTC Neutral"}
def compute_dynamic_targets_and_forecast(
    direction: str,
    setup: str,
    price: float,
    details: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Computes setup-specific, data-driven SL, TP, and next-move price forecast
    based on 1H ATR, 4H swing structure, EMA21, ADX, RVOL, and candlestick patterns.
    """
    atr_pct = max(float(details.get("atr_pct", 0.01)), 0.004)
    adx = float(details.get("adx", 20.0))
    rvol = float(details.get("rvol", 1.0))
    patterns_list = details.get("patterns_list", [])
    sh4 = float(details.get("sh4", np.nan))
    sl4 = float(details.get("sl4", np.nan))
    ema21 = float(details.get("ema21", price))
    bb_upper = float(details.get("bb_upper", price * 1.02))
    bb_lower = float(details.get("bb_lower", price * 0.98))

    if setup == "BREAKOUT":
        raw_sl = atr_pct * 1.35
    elif setup == "PULLBACK":
        ema_dist = abs(price - ema21) / max(price, 1e-12)
        raw_sl = max(atr_pct * 1.25, ema_dist + atr_pct * 0.65)
    elif setup == "LIQ-SWEEP":
        sweep_ref = sl4 if direction == "LONG" else sh4
        if not np.isnan(sweep_ref) and sweep_ref > 0:
            sweep_dist = abs(price - sweep_ref) / max(price, 1e-12)
            raw_sl = max(atr_pct * 1.15, sweep_dist + atr_pct * 0.45)
        else:
            raw_sl = atr_pct * 1.30
    else:
        raw_sl = atr_pct * 1.20

    sl_pct = min(max(raw_sl, 0.0090), 0.0320)

    base_rr = {
        "BREAKOUT": 2.15,
        "PULLBACK": 1.95,
        "LIQ-SWEEP": 1.80,
        "REVERSAL": 1.70,
    }.get(setup, 1.85)

    if adx >= 30.0:
        base_rr += 0.30
    elif adx >= 23.0:
        base_rr += 0.15
    elif adx < 18.0:
        base_rr -= 0.15

    if rvol >= 2.0:
        base_rr += 0.25
    elif rvol >= 1.5:
        base_rr += 0.12

    has_flag = any("Flag" in p for p in patterns_list)
    has_4h = any(p.startswith("4H-") for p in patterns_list)
    if has_flag:
        base_rr += 0.30
    elif has_4h:
        base_rr += 0.20
    elif patterns_list:
        base_rr += 0.10

    tp_pct = sl_pct * base_rr

    struct_note = ""
    if direction == "LONG" and not np.isnan(sh4) and sh4 > price * 1.008:
        dist_sh4 = (sh4 - price) / price
        if setup in ("PULLBACK", "LIQ-SWEEP", "REVERSAL") and 0.011 <= dist_sh4 <= sl_pct * 3.2:
            tp_pct = (tp_pct * 0.55) + (dist_sh4 * 0.45)
            struct_note = f"targeting 4H resistance ({sh4:.4f})"
        elif setup == "BREAKOUT":
            tp_pct = max(tp_pct, dist_sh4 + atr_pct * 1.1)
            struct_note = f"expanding above 4H high ({sh4:.4f})"
    elif direction == "SHORT" and not np.isnan(sl4) and sl4 < price * 0.992:
        dist_sl4 = (price - sl4) / price
        if setup in ("PULLBACK", "LIQ-SWEEP", "REVERSAL") and 0.011 <= dist_sl4 <= sl_pct * 3.2:
            tp_pct = (tp_pct * 0.55) + (dist_sl4 * 0.45)
            struct_note = f"targeting 4H support ({sl4:.4f})"
        elif setup == "BREAKOUT":
            tp_pct = max(tp_pct, dist_sl4 + atr_pct * 1.1)
            struct_note = f"expanding below 4H low ({sl4:.4f})"

    tp_pct = min(max(tp_pct, sl_pct * 1.45), 0.0750)
    actual_rr = round(tp_pct / sl_pct, 2)

    if direction == "LONG":
        sl_price = price * (1.0 - sl_pct)
        tp_price = price * (1.0 + tp_pct)
        move_sign = "+"
    else:
        sl_price = price * (1.0 + sl_pct)
        tp_price = price * (1.0 - tp_pct)
        move_sign = "-"

    candles_needed = max(2, min(14, int(round(tp_pct / max(atr_pct * 0.65, 0.002)))))
    est_time = f"~{candles_needed}–{candles_needed + 3}h"

    pat_str = f" backed by {' & '.join(patterns_list[:2])}" if patterns_list else ""
    if not struct_note:
        if direction == "LONG":
            struct_note = f"pushing toward upper band ({bb_upper:.4f})"
        else:
            struct_note = f"sliding toward lower band ({bb_lower:.4f})"

    forecast = (
        f"Projected {move_sign}{tp_pct * 100:.2f}% ({direction}) move{pat_str}, "
        f"{struct_note} (ADX {adx:.0f}, RVOL {rvol:.1f}x, {actual_rr}x R:R)."
    )

    return {
        "sl": sl_price,
        "tp": tp_price,
        "sl_pct": round(sl_pct * 100, 2),
        "tp_pct": round(tp_pct * 100, 2),
        "rr": actual_rr,
        "est_time": est_time,
        "forecast": forecast,
    }
def analyze_single_coin(
    session: requests.Session,
    symbol: str,
    btc_info: Dict[str, Any],
    leverage: int = 8,
    margin_usd: float = 100.0,
    min_score: int = 68,
) -> Dict[str, Any]:
    try:
        df_1h = add_indicators(fetch_klines(session, symbol, "1h", limit=220))
        df_4h = add_indicators(fetch_klines(session, symbol, "4h", limit=140))
        df_1d = add_indicators(fetch_klines(session, symbol, "1d", limit=120))

        if df_1h.empty or len(df_1h) < 60:
            return {"symbol": symbol, "status": "NO DATA", "score": 0}

        live_price = float(df_1h.iloc[-1]["close"])
        setup_res = detect_big_move_setup(df_1h, df_4h, df_1d)

        if not setup_res.get("valid"):
            c1 = df_1h.iloc[-2]
            pats = detect_candlestick_patterns(df_1h, df_4h)
            pat_txt = ", ".join(p["tag"] for p in pats) if pats else "None"
            return {
                "symbol": symbol,
                "status": "NO SETUP",
                "side": "-",
                "setup": "-",
                "patterns": pat_txt,
                "score": 0,
                "price": live_price,
                "sl": 0.0,
                "tp": 0.0,
                "sl_pct": 0.0,
                "tp_pct": 0.0,
                "rr": 0.0,
                "est_profit": 0.0,
                "est_loss": 0.0,
                "est_time": "-",
                "forecast": "Waiting for closed 1H/4H structure & volume alignment.",
                "rvol": round(float(c1["rvol"]) if not np.isnan(c1["rvol"]) else 1.0, 2),
                "rsi": round(float(c1["rsi"]) if not np.isnan(c1["rsi"]) else 50.0, 1),
                "adx": round(float(c1["adx"]) if not np.isnan(c1["adx"]) else 0.0, 1),
                "note": "No clean 1H/4H setup on closed candle.",
            }

        direction = setup_res["direction"]
        btc_bias = btc_info.get("bias", "NEUTRAL")
        btc_surge = btc_info.get("live_surge", "NONE")

        if (direction == "LONG" and btc_surge == "DUMP") or (direction == "SHORT" and btc_surge == "PUMP"):
            return {
                "symbol": symbol,
                "status": "FILTERED (BTC SURGE)",
                "side": direction,
                "setup": setup_res["setup"],
                "patterns": setup_res["patterns"],
                "score": setup_res["tech_score"],
                "price": live_price,
                "sl": 0.0,
                "tp": 0.0,
                "sl_pct": 0.0,
                "tp_pct": 0.0,
                "rr": 0.0,
                "est_profit": 0.0,
                "est_loss": 0.0,
                "est_time": "-",
                "forecast": f"Blocked: {direction} conflicts with active BTC {btc_surge}.",
                "rvol": round(setup_res["rvol"], 2),
                "rsi": round(setup_res["rsi"], 1),
                "adx": round(setup_res["adx"], 1),
                "note": f"Blocked by BTC live {btc_surge} guard.",
            }

        prem = fetch_mark_and_funding(session, symbol)
        oi_chg = fetch_oi_change_1h(session, symbol)
        taker_buy = fetch_taker_buy_ratio_1h(session, symbol)
        ob_imb = fetch_orderbook_imbalance(session, symbol)
        funding = prem["funding_rate"]

        deriv_score = 0
        if direction == "LONG":
            deriv_score += 8 if oi_chg >= 0.01 else (4 if oi_chg > 0 else 0)
            deriv_score += 8 if taker_buy >= 0.53 else (4 if taker_buy >= 0.505 else 0)
            deriv_score += 5 if ob_imb >= 0.08 else (2 if ob_imb > 0 else 0)
            deriv_score += 4 if -0.0005 <= funding <= 0.0004 else 0
            if btc_bias == "BULL":
                deriv_score += 4
            elif btc_bias == "BEAR":
                deriv_score -= 6
        else:
            deriv_score += 8 if oi_chg >= 0.01 else (4 if oi_chg > 0 else 0)
            deriv_score += 8 if taker_buy <= 0.47 else (4 if taker_buy <= 0.495 else 0)
            deriv_score += 5 if ob_imb <= -0.08 else (2 if ob_imb < 0 else 0)
            deriv_score += 4 if -0.0004 <= funding <= 0.0008 else 0
            if btc_bias == "BEAR":
                deriv_score += 4
            elif btc_bias == "BULL":
                deriv_score -= 6

        total_score = int(max(0, min(100, setup_res["tech_score"] + deriv_score)))

        dyn = compute_dynamic_targets_and_forecast(
            direction=direction,
            setup=setup_res["setup"],
            price=live_price,
            details=setup_res,
        )

        notional = margin_usd * leverage
        est_profit = round(notional * (dyn["tp_pct"] / 100.0), 2)
        est_loss = round(notional * (dyn["sl_pct"] / 100.0), 2)

        status = "ACTIVE SIGNAL" if total_score >= min_score else "WATCHLIST"
        note = (
            f"{setup_res['reason']} | 4H:{setup_res['trend_4h']} 1D:{setup_res['trend_1d']} | "
            f"OI:{oi_chg*100:+.1f}% TakerBuy:{taker_buy*100:.0f}%"
        )

        return {
            "symbol": symbol,
            "status": status,
            "side": direction,
            "setup": setup_res["setup"],
            "patterns": setup_res["patterns"],
            "score": total_score,
            "price": live_price,
            "sl": dyn["sl"],
            "tp": dyn["tp"],
            "sl_pct": dyn["sl_pct"],
            "tp_pct": dyn["tp_pct"],
            "rr": dyn["rr"],
            "est_profit": est_profit,
            "est_loss": est_loss,
            "est_time": dyn["est_time"],
            "forecast": dyn["forecast"],
            "rvol": round(setup_res["rvol"], 2),
            "rsi": round(setup_res["rsi"], 1),
            "adx": round(setup_res["adx"], 1),
            "note": note,
        }
    except Exception as exc:
        return {
            "symbol": symbol,
            "status": "ERROR",
            "side": "-",
            "setup": "-",
            "patterns": "None",
            "score": 0,
            "price": 0.0,
            "sl": 0.0,
            "tp": 0.0,
            "sl_pct": 0.0,
            "tp_pct": 0.0,
            "rr": 0.0,
            "est_profit": 0.0,
            "est_loss": 0.0,
            "est_time": "-",
            "forecast": "-",
            "rvol": 0.0,
            "rsi": 0.0,
            "adx": 0.0,
            "note": f"Fetch error: {str(exc)[:60]}",
        }

def run_swing_scanner(
    coins: List[str],
    leverage: int = 8,
    margin_usd: float = 100.0,
    min_score: int = 68,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    session = make_session()
    btc_info = get_btc_swing_regime(session)
    results: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(analyze_single_coin, session, sym, btc_info, leverage, margin_usd, min_score): sym
            for sym in coins
        }
        for fut in as_completed(futures):
            results.append(fut.result())

    df = pd.DataFrame(results)
    if not df.empty:
        status_rank = {"ACTIVE SIGNAL": 0, "WATCHLIST": 1, "FILTERED (BTC SURGE)": 2, "NO SETUP": 3, "ERROR": 4}
        df["_rank"] = df["status"].map(status_rank).fillna(5)
        df = df.sort_values(by=["_rank", "score", "rvol"], ascending=[True, False, False]).drop(columns=["_rank"]).reset_index(drop=True)

    return df, btc_info
