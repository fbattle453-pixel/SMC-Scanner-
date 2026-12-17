import time
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BINANCE_FAPI_BASE = "https://binance.com"
PKT_TZ = timezone(timedelta(hours=5))

# Stablecoins & non-standard / illiquid pairs to exclude
EXCLUDED_SYMBOLS = {
    "USDCUSDT", "USDPUSDT", "TUSDUSDT", "BUSDUSDT", "FDUSDUSDT", "DAIUSDT",
    "EURUSDT", "GBPUSDT", "AUDUSDT", "BTCDOMUSDT", "DEFIUSDT",
}


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.3,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 BinanceFutures1HScanner/1.0"})
    return session


def now_pkt_str() -> str:
    return datetime.now(PKT_TZ).strftime("%I:%M %p PKT")


def fmt_price(price: float) -> str:
    if price >= 1000:
        return f"{price:,.2f}"
    if price >= 10:
        return f"{price:,.3f}"
    if price >= 1:
        return f"{price:,.4f}"
    if price >= 0.01:
        return f"{price:,.5f}"
    return f"{price:,.6f}"
# =========================
# 2) BINANCE DATA FETCHERS
# =========================
def get_top_liquid_symbols(
    session: requests.Session, top_n: int = 45, min_vol_usdt: float = 35_000_000.0
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    """Fetch active USDT-M perpetual contracts sorted by 24h USDT quote volume."""
    info_resp = session.get(f"{BINANCE_FAPI_BASE}/fapi/v1/exchangeInfo", timeout=10)
    info_resp.raise_for_status()
    valid_perp = set()
    for s in info_resp.json().get("symbols", []):
        if (
            s.get("contractType") == "PERPETUAL"
            and s.get("quoteAsset") == "USDT"
            and s.get("status") == "TRADING"
            and s.get("symbol") not in EXCLUDED_SYMBOLS
        ):
            valid_perp.add(s["symbol"])

    tick_resp = session.get(f"{BINANCE_FAPI_BASE}/fapi/v1/ticker/24hr", timeout=10)
    tick_resp.raise_for_status()
    tickers = tick_resp.json()

    filtered = []
    ticker_map: Dict[str, Dict[str, Any]] = {}
    for t in tickers:
        sym = t.get("symbol", "")
        if sym not in valid_perp:
            continue
        qvol = float(t.get("quoteVolume", 0.0))
        if qvol < min_vol_usdt:
            continue
        filtered.append((sym, qvol))
        ticker_map[sym] = t

    filtered.sort(key=lambda x: x[1], reverse=True)
    top_syms = [x[0] for x in filtered[:top_n]]
    if "BTCUSDT" not in top_syms and "BTCUSDT" in ticker_map:
        top_syms.insert(0, "BTCUSDT")
    return top_syms, ticker_map


def fetch_klines(session: requests.Session, symbol: str, interval: str, limit: int = 220) -> pd.DataFrame:
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    r = session.get(f"{BINANCE_FAPI_BASE}/fapi/v1/klines", params=params, timeout=10)
    r.raise_for_status()
    raw = r.json()
    if not raw:
        return pd.DataFrame()

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=cols)
    for c in ["open", "high", "low", "close", "volume", "quote_vol", "taker_buy_base", "taker_buy_quote"]:
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df


def fetch_mark_and_funding(session: requests.Session, symbol: str) -> Dict[str, float]:
    try:
        r = session.get(f"{BINANCE_FAPI_BASE}/fapi/v1/premiumIndex", params={"symbol": symbol}, timeout=6)
        r.raise_for_status()
        d = r.json()
        return {
            "mark_price": float(d.get("markPrice", 0.0)),
            "funding_rate": float(d.get("lastFundingRate", 0.0)),
        }
    except Exception:
        return {"mark_price": 0.0, "funding_rate": 0.0}


def fetch_oi_change_1h(session: requests.Session, symbol: str) -> float:
    """Returns 1-hour percentage change in Open Interest (e.g., 0.025 = +2.5%)."""
    try:
        r = session.get(
            f"{BINANCE_FAPI_BASE}/futures/data/openInterestHist",
            params={"symbol": symbol, "period": "15m", "limit": 6},
            timeout=6,
        )
        r.raise_for_status()
        data = r.json()
        if len(data) >= 5:
            oi_now = float(data[-1]["sumOpenInterestValue"])
            oi_1h_ago = float(data[-5]["sumOpenInterestValue"])
            if oi_1h_ago > 0:
                return (oi_now - oi_1h_ago) / oi_1h_ago
    except Exception:
        pass
    return 0.0


def fetch_taker_buy_ratio_1h(session: requests.Session, symbol: str) -> float:
    """Returns taker buy/sell ratio over the last 1H ( > 0.52 = buyers aggressive, < 0.48 = sellers aggressive)."""
    try:
        r = session.get(
            f"{BINANCE_FAPI_BASE}/futures/data/takerlongshortRatio",
            params={"symbol": symbol, "period": "15m", "limit": 4},
            timeout=6,
        )
        r.raise_for_status()
        data = r.json()
        if data:
            ratios = [float(x["buySellRatio"]) for x in data]
            avg_bs = float(np.mean(ratios))
            return avg_bs / (1.0 + avg_bs)
    except Exception:
        pass
    return 0.5


def fetch_orderbook_imbalance(session: requests.Session, symbol: str) -> float:
    """Returns top-20 orderbook imbalance in [-1, +1]. Positive = bid heavy."""
    try:
        r = session.get(f"{BINANCE_FAPI_BASE}/fapi/v1/depth", params={"symbol": symbol, "limit": 20}, timeout=6)
        r.raise_for_status()
        d = r.json()
        bid_vol = sum(float(p) * float(q) for p, q in d.get("bids", []))
        ask_vol = sum(float(p) * float(q) for p, q in d.get("asks", []))
        tot = bid_vol + ask_vol
        if tot > 0:
            return (bid_vol - ask_vol) / tot
    except Exception:
        pass
    return 0.0
# =========================
# 3) TECHNICAL INDICATORS & CANDLESTICK PATTERNS
# =========================
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]

    # EMAs
    df["ema9"] = close.ewm(span=9, adjust=False).mean()
    df["ema21"] = close.ewm(span=21, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()
    df["ema200"] = close.ewm(span=200, adjust=False).mean()

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df["atr_pct"] = df["atr"] / close

    # ADX (14)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr"].replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr"].replace(0, np.nan)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # Bollinger Bands (20, 2) & Bandwidth
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df["bb_upper"] = bb_mid + 2 * bb_std
    df["bb_lower"] = bb_mid - 2 * bb_std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / bb_mid.replace(0, np.nan)

    # Relative Volume (20-bar)
    df["rvol"] = vol / vol.rolling(20).mean().replace(0, np.nan)

    # Rolling 24-bar VWAP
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
    """
    Scans closed bars (-2, -3, -4) on a given timeframe (1H or 4H) for:
      - Hammer / Shooting Star
      - Bullish / Bearish Engulfing
      - Morning Star / Evening Star
      - Bull Flag / Bear Flag Breakout
    """
    found: List[Dict[str, Any]] = []
    if len(df) < 20:
        return found

    c1 = df.iloc[-2]  # most recent closed bar
    c2 = df.iloc[-3]
    c3 = df.iloc[-4]

    o1, h1, l1, cl1 = float(c1["open"]), float(c1["high"]), float(c1["low"]), float(c1["close"])
    o2, h2, l2, cl2 = float(c2["open"]), float(c2["high"]), float(c2["low"]), float(c2["close"])
    o3, h3, l3, cl3 = float(c3["open"]), float(c3["high"]), float(c3["low"]), float(c3["close"])

    rng1 = max(h1 - l1, 1e-12)
    body1 = abs(cl1 - o1)
    upper1 = h1 - max(o1, cl1)
    lower1 = min(o1, cl1) - l1

    rng2 = max(h2 - l2, 1e-12)
    body2 = abs(cl2 - o2)

    rng3 = max(h3 - l3, 1e-12)
    body3 = abs(cl3 - o3)

    is_4h = tf_label == "4H"
    w_single = 6 if is_4h else 4
    w_star = 8 if is_4h else 5
    w_flag = 9 if is_4h else 6

    # Context: prior 5-bar move before c1
    prior_close = float(df.iloc[-7]["close"])
    recent_drop = cl2 < prior_close * 0.994
    recent_rise = cl2 > prior_close * 1.006

    # 1. Hammer (Bullish) & Shooting Star (Bearish)
    if lower1 >= body1 * 2.0 and upper1 <= rng1 * 0.18 and (body1 / rng1) <= 0.35 and recent_drop:
        found.append({"tag": f"{tf_label}-Hammer", "direction": "LONG", "bonus": w_single})
    if upper1 >= body1 * 2.0 and lower1 <= rng1 * 0.18 and (body1 / rng1) <= 0.35 and recent_rise:
        found.append({"tag": f"{tf_label}-ShootStar", "direction": "SHORT", "bonus": w_single})

    # 2. Bullish & Bearish Engulfing
    if cl2 < o2 and cl1 > o1 and o1 <= cl2 * 1.001 and cl1 >= o2 and body1 > body2 * 1.05:
        found.append({"tag": f"{tf_label}-BullEngulf", "direction": "LONG", "bonus": w_single})
    if cl2 > o2 and cl1 < o1 and o1 >= cl2 * 0.999 and cl1 <= o2 and body1 > body2 * 1.05:
        found.append({"tag": f"{tf_label}-BearEngulf", "direction": "SHORT", "bonus": w_single})

    # 3. Morning Star (Bullish) & Evening Star (Bearish)
    mid3 = (o3 + cl3) / 2.0
    if (
        cl3 < o3 and (body3 / rng3) >= 0.45
        and (body2 / rng2) <= 0.35
        and cl1 > o1 and (body1 / rng1) >= 0.45 and cl1 > mid3
    ):
        found.append({"tag": f"{tf_label}-MorningStar", "direction": "LONG", "bonus": w_star})

    if (
        cl3 > o3 and (body3 / rng3) >= 0.45
        and (body2 / rng2) <= 0.35
        and cl1 < o1 and (body1 / rng1) >= 0.45 and cl1 < mid3
    ):
        found.append({"tag": f"{tf_label}-EveningStar", "direction": "SHORT", "bonus": w_star})

    # 4. Bull Flag & Bear Flag Breakout (impulse pole + tight flag consolidation + breakout bar)
    pole_start = float(df.iloc[-12]["close"])
    pole_mid = float(df.iloc[-6]["close"])
    flag_df = df.iloc[-6:-2]
    flag_high = float(flag_df["high"].max())
    flag_low = float(flag_df["low"].min())
    flag_span_pct = (flag_high - flag_low) / max(pole_mid, 1e-12)
    rvol1 = float(c1["rvol"]) if not np.isnan(c1["rvol"]) else 1.0

    # Bull Flag: >= 2.2% pole rally, tight flag (<= 2.5% range), closed breakout above flag high
    if (
        (pole_mid - pole_start) / max(pole_start, 1e-12) >= 0.022
        and flag_span_pct <= 0.025
        and flag_low > pole_start + (pole_mid - pole_start) * 0.45
        and cl1 > o1
        and cl1 > flag_high
        and rvol1 >= 1.15
    ):
        found.append({"tag": f"{tf_label}-BullFlag", "direction": "LONG", "bonus": w_flag})

    # Bear Flag: >= 2.2% pole drop, tight flag (<= 2.5% range), closed breakdown below flag low
    if (
        (pole_start - pole_mid) / max(pole_start, 1e-12) >= 0.022
        and flag_span_pct <= 0.025
        and flag_high < pole_start - (pole_start - pole_mid) * 0.45
        and cl1 < o1
        and cl1 < flag_low
        and rvol1 >= 1.15
    ):
        found.append({"tag": f"{tf_label}-BearFlag", "direction": "SHORT", "bonus": w_flag})

    return found


def detect_candlestick_patterns(df_1h: pd.DataFrame, df_4h: pd.DataFrame) -> List[Dict[str, Any]]:
    """Combines 1H and 4H candlestick patterns into a unified list."""
    patterns = []
    patterns.extend(_scan_tf_patterns(df_1h, "1H"))
    patterns.extend(_scan_tf_patterns(df_4h, "4H"))
    return patterns
# =========================
# 4) SETUP DETECTION & SCORING
# =========================
def detect_big_move_setup(df_1h: pd.DataFrame, df_4h: pd.DataFrame, df_1d: pd.DataFrame) -> Dict[str, Any]:
    """Detects high-probability 1H big-move setups."""
    if len(df_1h) < 60 or len(df_4h) < 60:
        return {"valid": False}

    c1 = df_1h.iloc[-2]
    c2 = df_1h.iloc[-3]
    live = df_1h.iloc[-1]

    close = float(c1["close"])
    open_ = float(c1["open"])
    high = float(c1["high"])
    low = float(c1["low"])
    live_close = float(live["close"])
    live_open = float(live["open"])

    ema9 = float(c1["ema9"])
    ema21 = float(c1["ema21"])
    ema50 = float(c1["ema50"])
    ema200 = float(c1["ema200"])
    vwap = float(c1["vwap"])
    rsi = float(c1["rsi"])
    adx = float(c1["adx"])
    rvol = float(c1["rvol"]) if not np.isnan(c1["rvol"]) else 1.0
    atr_pct = float(c1["atr_pct"]) if not np.isnan(c1["atr_pct"]) else 0.01
    bb_width = float(c1["bb_width"]) if not np.isnan(c1["bb_width"]) else 0.05
    bb_upper = float(c1["bb_upper"])
    bb_lower = float(c1["bb_lower"])

    recent_bb = df_1h["bb_width"].iloc[-50:-1].dropna()
    bb_squeeze = False
    if len(recent_bb) >= 20:
        bb_squeeze = bb_width <= float(np.percentile(recent_bb, 30))

    s4h = trend_state(df_4h, -2)
    s1d = trend_state(df_1d, -2) if len(df_1d) >= 55 else {"trend": "NEUTRAL", "adx": 0.0, "close": close}

    c4h = df_4h.iloc[-2]
    c4h_live = df_4h.iloc[-1]
    golden_cross_4h = (
        float(c4h["ema9"]) > float(c4h["ema21"]) > float(c4h["ema50"])
        and float(c4h_live["close"]) > float(c4h_live["open"])
    )
    death_cross_4h = (
        float(c4h["ema9"]) < float(c4h["ema21"]) < float(c4h["ema50"])
        and float(c4h_live["close"]) < float(c4h_live["open"])
    )

    sh4, sl4 = swing_levels(df_4h.iloc[:-2], lookback=24)

    rng = max(high - low, 1e-12)
    upper_wick = high - max(open_, close)
    lower_wick = min(open_, close) - low
    is_bull_bar = close > open_
    is_bear_bar = close < open_

    patterns = detect_candlestick_patterns(df_1h, df_4h)
    candidates: List[Dict[str, Any]] = []

    # ---- A. BREAKOUT SETUP ----
    if is_bull_bar and close > ema9 > ema21 and close > vwap and rvol >= 1.35 and 52 <= rsi <= 74:
        if bb_squeeze or (not np.isnan(sh4) and close > sh4 * 0.998):
            candidates.append({
                "direction": "LONG",
                "setup": "BREAKOUT",
                "reason": "1H Squeeze Breakout + RVOL Surge" if bb_squeeze else "1H Range Breakout Above 4H High",
            })

    if is_bear_bar and close < ema9 < ema21 and close < vwap and rvol >= 1.35 and 26 <= rsi <= 48:
        if bb_squeeze or (not np.isnan(sl4) and close < sl4 * 1.002):
            candidates.append({
                "direction": "SHORT",
                "setup": "BREAKOUT",
                "reason": "1H Squeeze Breakdown + RVOL Surge" if bb_squeeze else "1H Range Breakdown Below 4H Low",
            })

    # ---- B. TREND PULLBACK SETUP ----
    if s4h["trend"] == "BULL" and close > ema50 and ema21 > ema50:
        touched_support = (low <= ema21 * 1.003 or low <= vwap * 1.003) and close > ema21 and is_bull_bar
        if touched_support and rvol >= 1.15 and 46 <= rsi <= 66:
            candidates.append({
                "direction": "LONG",
                "setup": "PULLBACK",
                "reason": "4H Uptrend + 1H EMA21/VWAP Support Bounce",
            })

    if s4h["trend"] == "BEAR" and close < ema50 and ema21 < ema50:
        touched_resist = (high >= ema21 * 0.997 or high >= vwap * 0.997) and close < ema21 and is_bear_bar
        if touched_resist and rvol >= 1.15 and 34 <= rsi <= 54:
            candidates.append({
                "direction": "SHORT",
                "setup": "PULLBACK",
                "reason": "4H Downtrend + 1H EMA21/VWAP Rejection",
            })
    # ---- C. LIQUIDITY SWEEP SETUP ----
    if (
        not np.isnan(sl4)
        and low < sl4 * 0.997
        and close > sl4
        and rvol >= 1.25
        and rsi <= 45.0
        and live_close < live_open * 1.002
        and live_close >= close * 0.999
        and not death_cross_4h
    ):
        candidates.append({
            "direction": "LONG",
            "setup": "LIQ-SWEEP",
            "reason": f"Liquidity Sweep Below 4H Low ({sl4:.4f})",
        })

    if (
        not np.isnan(sh4)
        and high > sh4 * 1.003
        and close < sh4
        and rvol >= 1.25
        and rsi >= 55.0
        and live_close < live_open
        and live_close < close
        and not golden_cross_4h
    ):
        candidates.append({
            "direction": "SHORT",
            "setup": "LIQ-SWEEP",
            "reason": f"Liquidity Sweep Above 4H High ({sh4:.4f})",
        })

    # ---- D. EXHAUSTION REVERSAL SETUP ----
    if (
        rsi <= 32.0
        and low <= bb_lower * 1.002
        and (lower_wick / rng >= 0.40 or (is_bull_bar and close > float(c2["open"])))
        and rvol >= 1.30
        and live_close >= close * 0.999
    ):
        candidates.append({
            "direction": "LONG",
            "setup": "REVERSAL",
            "reason": f"Oversold RSI ({rsi:.1f}) + BB Lower Rejection",
        })

    if (
        rsi >= 68.0
        and high >= bb_upper * 0.998
        and (upper_wick / rng >= 0.40 or (is_bear_bar and close < float(c2["open"])))
        and rvol >= 1.30
        and live_close < live_open
        and live_close < close
    ):
        candidates.append({
            "direction": "SHORT",
            "setup": "REVERSAL",
            "reason": f"Overbought RSI ({rsi:.1f}) + BB Upper Rejection",
        })

    if not candidates:
        return {"valid": False}

    priority = {"BREAKOUT": 4, "PULLBACK": 3, "LIQ-SWEEP": 2, "REVERSAL": 1}
    candidates.sort(key=lambda x: priority[x["setup"]], reverse=True)
    chosen = candidates[0]
    direction = chosen["direction"]
    setup_type = chosen["setup"]

    tech_score = 0
    if direction == "LONG":
        if s4h["trend"] == "BULL":
            tech_score += 18
        elif s4h["trend"] == "NEUTRAL":
            tech_score += 8
        if s1d["trend"] == "BULL":
            tech_score += 10
        if close > ema200:
            tech_score += 7
    else:
        if s4h["trend"] == "BEAR":
            tech_score += 18
        elif s4h["trend"] == "NEUTRAL":
            tech_score += 8
        if s1d["trend"] == "BEAR":
            tech_score += 10
        if close < ema200:
            tech_score += 7

    if rvol >= 2.0:
        tech_score += 16
    elif rvol >= 1.5:
        tech_score += 12
    elif rvol >= 1.2:
        tech_score += 8

    if adx >= 25.0:
        tech_score += 10
    elif adx >= 18.0:
        tech_score += 5

    if (direction == "LONG" and (close - low) / rng >= 0.65) or (direction == "SHORT" and (high - close) / rng >= 0.65):
        tech_score += 4

    aligned_patterns: List[str] = []
    opposing_patterns: List[str] = []
    pattern_bonus = 0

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
        "patterns": aligned_patterns,
        "pattern_bonus": pattern_bonus,
        "atr_pct": atr_pct,
        "rvol": rvol,
        "rsi": rsi,
        "adx": adx,
        "trend_4h": s4h["trend"],
        "trend_1d": s1d["trend"],
        "sh4": sh4,
        "sl4": sl4,
        "ema21": ema21,
        "vwap": vwap,
    }


def get_btc_swing_regime(session: requests.Session) -> Dict[str, Any]:
    """Determines BTC macro trend AND live 1H surge state."""
    try:
        df_1h = fetch_klines(session, "BTCUSDT", "1h", limit=60)
        df_4h = fetch_klines(session, "BTCUSDT", "4h", limit=120)
        df_1d = fetch_klines(session, "BTCUSDT", "1d", limit=120)
        if len(df_1h) < 30 or len(df_4h) < 60 or len(df_1d) < 60:
            return {"regime": "NEUTRAL", "price": 0.0, "live_1h_chg": 0.0, "live_surge": "NONE"}

        df_1h = add_indicators(df_1h)
        df_4h = add_indicators(df_4h)
        df_1d = add_indicators(df_1d)

        s4 = trend_state(df_4h, -2)
        s1d = trend_state(df_1d, -2)

        live_1h = df_1h.iloc[-1]
        prev_1h = df_1h.iloc[-2]
        live_open = float(live_1h["open"])
        live_close = float(live_1h["close"])
        live_1h_chg = (live_close - live_open) / max(live_open, 1e-9)
        prev_1h_chg = (float(prev_1h["close"]) - float(prev_1h["open"])) / max(float(prev_1h["open"]), 1e-9)
        btc_rvol = float(live_1h["rvol"]) if not np.isnan(live_1h["rvol"]) else 1.0

        live_surge = "NONE"
        if live_1h_chg >= 0.0075 or (live_1h_chg + prev_1h_chg >= 0.012 and live_close > float(live_1h["ema21"])):
            live_surge = "PUMP"
        elif live_1h_chg <= -0.0075 or (live_1h_chg + prev_1h_chg <= -0.012 and live_close < float(live_1h["ema21"])):
            live_surge = "DUMP"
        elif btc_rvol >= 1.5 and live_1h_chg >= 0.005:
            live_surge = "PUMP"
        elif btc_rvol >= 1.5 and live_1h_chg <= -0.005:
            live_surge = "DUMP"

        if s4["trend"] == "BULL" and s1d["trend"] != "BEAR":
            regime = "BULL"
        elif s4["trend"] == "BEAR" and s1d["trend"] != "BULL":
            regime = "BEAR"
        else:
            regime = "NEUTRAL"

        return {
            "regime": regime,
            "price": live_close,
            "live_1h_chg": round(live_1h_chg * 100.0, 2),
            "live_surge": live_surge,
        }
    except Exception:
        return {"regime": "NEUTRAL", "price": 0.0, "live_1h_chg": 0.0, "live_surge": "NONE"}
# =========================
# 5) FULL SYMBOL ANALYSIS, RISK ENGINE & SCANNER
# =========================
def analyze_symbol_1h(
    session: requests.Session,
    symbol: str,
    btc_ctx: Dict[str, Any],
    ticker_24h: Dict[str, Any],
    settings: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    try:
        df_1h = fetch_klines(session, symbol, "1h", limit=220)
        df_4h = fetch_klines(session, symbol, "4h", limit=120)
        df_1d = fetch_klines(session, symbol, "1d", limit=100)

        if len(df_1h) < 80 or len(df_4h) < 60:
            return None

        df_1h = add_indicators(df_1h)
        df_4h = add_indicators(df_4h)
        if len(df_1d) >= 55:
            df_1d = add_indicators(df_1d)

        setup = detect_big_move_setup(df_1h, df_4h, df_1d)
        if not setup.get("valid"):
            return None

        direction = setup["direction"]
        setup_type = setup["setup"]
        btc_regime = btc_ctx.get("regime", "NEUTRAL")
        btc_surge = btc_ctx.get("live_surge", "NONE")

        # Hard Safeguard 1: Block counter-trend altcoin trades during live BTC 1H surge
        if symbol != "BTCUSDT":
            if direction == "SHORT" and btc_surge == "PUMP":
                return None
            if direction == "LONG" and btc_surge == "DUMP":
                return None

        if symbol != "BTCUSDT" and setup_type not in ("REVERSAL", "LIQ-SWEEP"):
            if direction == "LONG" and btc_regime == "BEAR":
                return None
            if direction == "SHORT" and btc_regime == "BULL":
                return None

        mark_info = fetch_mark_and_funding(session, symbol)
        funding_rate = mark_info["funding_rate"]
        mark_price = mark_info["mark_price"]

        oi_chg = fetch_oi_change_1h(session, symbol)
        taker_ratio = fetch_taker_buy_ratio_1h(session, symbol)
        ob_imb = fetch_orderbook_imbalance(session, symbol)

        # Hard Safeguard 2: Require aggressive taker flow confirmation on LIQ-SWEEP
        if setup_type == "LIQ-SWEEP":
            if direction == "SHORT" and taker_ratio > 0.48:
                return None
            if direction == "LONG" and taker_ratio < 0.52:
                return None

        deriv_score = 0
        if direction == "LONG":
            if oi_chg >= 0.015:
                deriv_score += 10
            elif oi_chg >= 0.003:
                deriv_score += 5
            elif oi_chg <= -0.02 and setup_type in ("LIQ-SWEEP", "REVERSAL"):
                deriv_score += 8

            if taker_ratio >= 0.55:
                deriv_score += 9
            elif taker_ratio >= 0.515:
                deriv_score += 5

            if ob_imb >= 0.12:
                deriv_score += 6
            elif ob_imb >= 0.04:
                deriv_score += 3

            if funding_rate <= 0.0001:
                deriv_score += 5
            elif funding_rate >= 0.0008:
                deriv_score -= 6

            if btc_regime == "BULL":
                deriv_score += 5
        else:
            if oi_chg >= 0.015:
                deriv_score += 10
            elif oi_chg >= 0.003:
                deriv_score += 5
            elif oi_chg <= -0.02 and setup_type in ("LIQ-SWEEP", "REVERSAL"):
                deriv_score += 8

            if taker_ratio <= 0.45:
                deriv_score += 9
            elif taker_ratio <= 0.485:
                deriv_score += 5

            if ob_imb <= -0.12:
                deriv_score += 6
            elif ob_imb <= -0.04:
                deriv_score += 3

            if funding_rate >= -0.0001:
                deriv_score += 5
            elif funding_rate <= -0.0008:
                deriv_score -= 6

            if btc_regime == "BEAR":
                deriv_score += 5
        total_score = int(max(0, min(100, setup["tech_score"] + deriv_score)))
        min_score = int(settings.get("min_score", 75))
        if total_score < min_score:
            return None

        live_price = float(df_1h.iloc[-1]["close"])
        entry = live_price if live_price > 0 else mark_price
        if entry <= 0:
            return None

        atr_val = float(df_1h.iloc[-2]["atr"])
        if np.isnan(atr_val) or atr_val <= 0:
            atr_val = entry * 0.012

        sl_dist = max(entry * 0.007, min(entry * 0.035, atr_val * 1.30))
        rr_mult = float(settings.get("rr_target", 1.85))
        tp_dist = sl_dist * rr_mult

        if direction == "LONG":
            sl_price = entry - sl_dist
            tp_price = entry + tp_dist
        else:
            sl_price = entry + sl_dist
            tp_price = entry - tp_dist

        tp_pct = (tp_dist / entry) * 100.0
        sl_pct = (sl_dist / entry) * 100.0

        margin = float(settings.get("margin", 20.0))
        leverage = float(settings.get("leverage", 20.0))
        notional = margin * leverage
        expected_tp_usd = notional * (tp_pct / 100.0)
        expected_sl_usd = notional * (sl_pct / 100.0)

        atr_pct_num = max(setup["atr_pct"] * 100.0, 0.35)
        est_bars = max(1.0, min(6.0, tp_pct / atr_pct_num))
        est_mins_low = int(round(est_bars * 45))
        est_mins_high = int(round(est_bars * 65))

        high_7d = float(df_1h["high"].iloc[-168:].max())
        low_7d = float(df_1h["low"].iloc[-168:].min())
        pos_7d = ((entry - low_7d) / max(high_7d - low_7d, 1e-12)) * 100.0

        quote_vol_m = float(ticker_24h.get("quoteVolume", 0.0)) / 1e6
        chg_24h = float(ticker_24h.get("priceChangePercent", 0.0))

        return {
            "symbol": symbol,
            "direction": direction,
            "setup": setup_type,
            "reason": setup["reason"],
            "score": total_score,
            "patterns": setup.get("patterns", []),
            "pattern_bonus": setup.get("pattern_bonus", 0),
            "entry": entry,
            "tp": tp_price,
            "sl": sl_price,
            "tp_pct": round(tp_pct, 2),
            "sl_pct": round(sl_pct, 2),
            "rr": round(rr_mult, 2),
            "tp_usd": round(expected_tp_usd, 2),
            "sl_usd": round(expected_sl_usd, 2),
            "est_hold": f"~{est_mins_low}m-{est_mins_high}m",
            "atr_pct": round(atr_pct_num, 2),
            "rvol": round(setup["rvol"], 2),
            "rsi": round(setup["rsi"], 1),
            "adx": round(setup["adx"], 1),
            "oi_chg_1h": round(oi_chg * 100.0, 2),
            "taker_buy_pct": round(taker_ratio * 100.0, 1),
            "ob_imb_pct": round(ob_imb * 100.0, 1),
            "funding_pct": round(funding_rate * 100.0, 4),
            "trend_4h": setup["trend_4h"],
            "trend_1d": setup["trend_1d"],
            "btc_regime": btc_regime,
            "btc_live_1h": btc_ctx.get("live_1h_chg", 0.0),
            "pos_7d": int(round(pos_7d)),
            "vol_24h_m": round(quote_vol_m, 1),
            "chg_24h": round(chg_24h, 2),
            "timestamp": now_pkt_str(),
        }
    except Exception:
        return None


def send_telegram_alert(bot_token: str, chat_id: str, sig: Dict[str, Any], settings: Dict[str, Any]) -> Tuple[bool, str]:
    if not bot_token or not chat_id:
        return False, "Missing Telegram Bot Token or Chat ID"

    dir_emoji = "🟢" if sig["direction"] == "LONG" else "🔴"
    lev = int(settings.get("leverage", 20))
    patterns_list = sig.get("patterns", [])
    pattern_line = f"Patterns: {', '.join(patterns_list)}\n" if patterns_list else ""

    text = (
        f"🚨 *1H DATA-DRIVEN SIGNAL ({lev}x ISOLATED)*\n"
        f"Pair: *{sig['symbol']}* | {dir_emoji} *{sig['direction']}*\n"
        f"Setup: *[{sig['setup']}]* | Score: *{sig['score']}/100*\n"
        f"{pattern_line}\n"
        f"Entry: `{fmt_price(sig['entry'])}`\n"
        f"Take Profit (100%): `{fmt_price(sig['tp'])}` (+{sig['tp_pct']}% | +${sig['tp_usd']})\n"
        f"Stop Loss: `{fmt_price(sig['sl'])}` (-{sig['sl_pct']}% | -${sig['sl_usd']})\n"
        f"R:R: {sig['rr']}x | Est. Hold: {sig['est_hold']}\n\n"
        f"_{sig['reason']} | 1H ATR {sig['atr_pct']}% | 7D Pos {sig['pos_7d']}%_\n"
        f"🕒 {sig['timestamp']}"
    )

    url = f"https://telegram.org{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code == 200:
            return True, "Sent"
        return False, f"Telegram HTTP {r.status_code}: {r.text[:120]}"
    except Exception as e:
        return False, str(e)


def run_market_scan(settings: Dict[str, Any]) -> Dict[str, Any]:
    session = make_session()
    btc_ctx = get_btc_swing_regime(session)
    symbols, ticker_map = get_top_liquid_symbols(
        session,
        top_n=int(settings.get("top_n", 45)),
        min_vol_usdt=float(settings.get("min_vol_m", 35.0)) * 1e6,
    )

    signals: List[Dict[str, Any]] = []
    max_workers = int(settings.get("workers", 8))

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(analyze_symbol_1h, session, sym, btc_ctx, ticker_map.get(sym, {}), settings): sym
            for sym in symbols
        }
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                signals.append(res)

    signals.sort(key=lambda x: (x["score"], x["rvol"]), reverse=True)

    return {
        "scanned_count": len(symbols),
        "btc_regime": btc_ctx.get("regime", "NEUTRAL"),
        "btc_price": btc_ctx.get("price", 0.0),
        "btc_live_1h": btc_ctx.get("live_1h_chg", 0.0),
        "btc_surge": btc_ctx.get("live_surge", "NONE"),
        "timestamp": now_pkt_str(),
        "signals": signals,
    }
