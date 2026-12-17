from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BINANCE_FAPI_BASE = "https://binance.com"

DEFAULT_SWING_COINS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT",
    "ADAUSDT", "AVAXUSDT", "SUIUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT",
]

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
    session.headers.update({"User-Agent": "Mozilla/5.0 SwingScanner/2.0"})
    return session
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
        "atr_pct": atr_pct,
        "rvol": rvol,
        "rsi": rsi,
        "trend_4h": s4h["trend"],
        "trend_1d": s1d["trend"],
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
def _analyze_one_coin(
    session: requests.Session,
    symbol: str,
    btc_info: Dict[str, Any],
    leverage: int,
    margin_usd: float,
    min_score: int,
) -> Dict[str, Any]:
    base_row = {
        "symbol": symbol,
        "status": "SCANNING",
        "side": "-",
        "setup": "-",
        "score": 0,
        "price": 0.0,
        "tp": 0.0,
        "tp_pct": 0.0,
        "sl": 0.0,
        "sl_pct": 0.0,
        "rr": 1.85,
        "est_time": "-",
        "patterns": "None",
        "rvol": 0.0,
        "oi_delta": 0.0,
        "est_profit": 0.0,
        "est_loss": 0.0,
        "note": "Waiting for clean 1H–4H trigger",
    }
    try:
        df_1h = fetch_klines(session, symbol, "1h", limit=220)
        df_4h = fetch_klines(session, symbol, "4h", limit=120)
        df_1d = fetch_klines(session, symbol, "1d", limit=100)
        if len(df_1h) < 80 or len(df_4h) < 60:
            base_row["note"] = "Insufficient candle history"
            return base_row

        df_1h = add_indicators(df_1h)
        df_4h = add_indicators(df_4h)
        if len(df_1d) >= 55:
            df_1d = add_indicators(df_1d)

        live_price = float(df_1h.iloc[-1]["close"])
        rvol_now = float(df_1h.iloc[-2]["rvol"]) if not np.isnan(df_1h.iloc[-2]["rvol"]) else 1.0
        base_row["price"] = live_price
        base_row["rvol"] = round(rvol_now, 2)

        setup = detect_big_move_setup(df_1h, df_4h, df_1d)
        if not setup.get("valid"):
            base_row["note"] = f"4H:{trend_state(df_4h, -2)['trend']} | No setup trigger"
            return base_row

        direction, setup_type = setup["direction"], setup["setup"]
        btc_bias, btc_surge = btc_info.get("bias", "NEUTRAL"), btc_info.get("live_surge", "NONE")

        if symbol != "BTCUSDT":
            if direction == "SHORT" and btc_surge == "PUMP":
                base_row["note"] = "Blocked: Live BTC 1H Pump"
                return base_row
            if direction == "LONG" and btc_surge == "DUMP":
                base_row["note"] = "Blocked: Live BTC 1H Dump"
                return base_row
            if setup_type not in ("REVERSAL", "LIQ-SWEEP"):
                if (direction == "LONG" and btc_bias == "BEAR") or (direction == "SHORT" and btc_bias == "BULL"):
                    base_row["note"] = f"Blocked: Opposes BTC {btc_bias}"
                    return base_row

        mark_info = fetch_mark_and_funding(session, symbol)
        oi_chg = fetch_oi_change_1h(session, symbol)
        taker_ratio = fetch_taker_buy_ratio_1h(session, symbol)
        ob_imb = fetch_orderbook_imbalance(session, symbol)
        funding_rate = mark_info["funding_rate"]

        if setup_type == "LIQ-SWEEP":
            if (direction == "SHORT" and taker_ratio > 0.48) or (direction == "LONG" and taker_ratio < 0.52):
                base_row["note"] = "Blocked: Weak sweep taker flow"
                return base_row

        deriv_score = 0
        if direction == "LONG":
            deriv_score += 10 if oi_chg >= 0.015 else (5 if oi_chg >= 0.003 else (8 if oi_chg <= -0.02 and setup_type in ("LIQ-SWEEP", "REVERSAL") else 0))
            deriv_score += 9 if taker_ratio >= 0.55 else (5 if taker_ratio >= 0.515 else 0)
            deriv_score += 6 if ob_imb >= 0.12 else (3 if ob_imb >= 0.04 else 0)
            deriv_score += 5 if funding_rate <= 0.0001 else (-6 if funding_rate >= 0.0008 else 0)
            deriv_score += 5 if btc_bias == "BULL" else 0
        else:
            deriv_score += 10 if oi_chg >= 0.015 else (5 if oi_chg >= 0.003 else (8 if oi_chg <= -0.02 and setup_type in ("LIQ-SWEEP", "REVERSAL") else 0))
            deriv_score += 9 if taker_ratio <= 0.45 else (5 if taker_ratio <= 0.485 else 0)
            deriv_score += 6 if ob_imb <= -0.12 else (3 if ob_imb <= -0.04 else 0)
            deriv_score += 5 if funding_rate >= -0.0001 else (-6 if funding_rate <= -0.0008 else 0)
            deriv_score += 5 if btc_bias == "BEAR" else 0

        total_score = int(max(0, min(100, setup["tech_score"] + deriv_score)))
        entry = live_price if live_price > 0 else mark_info["mark_price"]
        atr_val = float(df_1h.iloc[-2]["atr"])
        if np.isnan(atr_val) or atr_val <= 0:
            atr_val = entry * 0.012

        sl_dist = max(entry * 0.007, min(entry * 0.035, atr_val * 1.30))
        rr_mult = 1.85
        tp_dist = sl_dist * rr_mult

        sl_price = entry - sl_dist if direction == "LONG" else entry + sl_dist
        tp_price = entry + tp_dist if direction == "LONG" else entry - tp_dist

        tp_pct = (tp_dist / entry) * 100.0
        sl_pct = (sl_dist / entry) * 100.0
        notional = float(margin_usd) * float(leverage)
        est_profit = round(notional * (tp_pct / 100.0), 2)
        est_loss = round(notional * (sl_pct / 100.0), 2)

        atr_pct_num = max(setup["atr_pct"] * 100.0, 0.35)
        est_bars = max(1.0, min(6.0, tp_pct / atr_pct_num))
        est_time = f"~{int(round(est_bars * 45))}m-{int(round(est_bars * 65))}m"

        status = "ACTIVE SIGNAL" if total_score >= int(min_score) else f"NEAR ({total_score}/{min_score})"
        return {
            "symbol": symbol,
            "status": status,
            "side": direction,
            "setup": setup_type,
            "score": total_score,
            "price": entry,
            "tp": tp_price,
            "tp_pct": round(tp_pct, 2),
            "sl": sl_price,
            "sl_pct": round(sl_pct, 2),
            "rr": rr_mult,
            "est_time": est_time,
            "patterns": setup["patterns"],
            "rvol": round(setup["rvol"], 2),
            "oi_delta": round(oi_chg * 100.0, 2),
            "est_profit": est_profit,
            "est_loss": est_loss,
            "note": f"{setup['reason']} | Taker {taker_ratio*100:.0f}%",
        }
    except Exception as exc:
        base_row["note"] = f"Error: {str(exc)[:40]}"
        return base_row

def run_swing_scanner(
    coins: List[str],
    leverage: int = 20,
    margin_usd: float = 20.0,
    min_score: int = 75,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    session = make_session()
    btc_info = get_btc_swing_regime(session)

    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {
            ex.submit(_analyze_one_coin, session, sym, btc_info, leverage, margin_usd, min_score): sym
            for sym in coins
        }
        for fut in as_completed(futures):
            rows.append(fut.result())

    df_res = pd.DataFrame(rows)
    if not df_res.empty:
        df_res["is_active"] = (df_res["status"] == "ACTIVE SIGNAL").astype(int)
        df_res = df_res.sort_values(by=["is_active", "score", "rvol"], ascending=[False, False, False]).drop(columns=["is_active"])
    return df_res, btc_info
