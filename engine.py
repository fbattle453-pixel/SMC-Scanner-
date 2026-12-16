# ==============================================================================
# ENGINE.PY — PART 1 OF 4
# DATA-DRIVEN ~1-HOUR INTRADAY SWING ENGINE (20X ISOLATED | DYNAMIC SL & TP)
# ==============================================================================

from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests

BINANCE_FAPI_BASE = "https://" + "fapi." + "binance.com"
BINANCE_VISION_BASE = "https://" + "data-api." + "binance.vision"
BYBIT_V5_BASE = "https://" + "api." + "bybit.com"


# 12 High-Liquidity, High-Beta Coins (LINKUSDT included)
DEFAULT_SWING_COINS = [
    "SOLUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "SUIUSDT",
    "LINKUSDT",
    "ZECUSDT",
    "AVAXUSDT",
    "NEARUSDT",
    "FETUSDT",
    "INJUSDT",
    "1000PEPEUSDT",
    "APTUSDT",
]

# Exchange & Leverage Guardrails Only (No Fixed SL/TP Floors — All Dynamic Per Coin)
EXCHANGE_MIN_SL_PCT = 0.45   # Minimum buffer above Binance/Bybit taker fees + spread
HARD_MAX_SL_PCT = 1.85       # Hard cap (~37% ROE at 20x) to keep safe liquidation cushion
MIN_RR_RATIO = 1.45          # Minimum Reward-to-Risk ratio after structural wall check

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 SwingScanner/3.0"})

def fetch_klines(symbol: str, interval: str = "1h", limit: int = 200) -> pd.DataFrame:
    """Fetch OHLCV klines with automatic fallback (Binance Futures -> Binance Vision -> Bybit)."""
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ]

    for base_url, endpoint in [
        (BINANCE_FAPI_BASE, "/fapi/v1/klines"),
        (BINANCE_VISION_BASE, "/api/v3/klines"),
    ]:
        try:
            resp = SESSION.get(
                f"{base_url}{endpoint}",
                params={"symbol": symbol, "interval": interval, "limit": limit},
                timeout=6,
            )
            if resp.status_code == 200:
                raw = resp.json()
                if isinstance(raw, list) and len(raw) >= 60:
                    df = pd.DataFrame(raw, columns=cols)
                    for c in ["open", "high", "low", "close", "volume", "quote_vol", "taker_buy_base"]:
                        df[c] = pd.to_numeric(df[c], errors="coerce")
                    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
                    df.dropna(subset=["open", "high", "low", "close", "volume"], inplace=True)
                    df.reset_index(drop=True, inplace=True)
                    return df
        except Exception:
            pass

    bybit_tf = {"15m": "15", "1h": "60", "4h": "240", "1d": "D"}.get(interval, "60")
    try:
        resp = SESSION.get(
            f"{BYBIT_V5_BASE}/v5/market/kline",
            params={"category": "linear", "symbol": symbol, "interval": bybit_tf, "limit": limit},
            timeout=6,
        )
        if resp.status_code == 200:
            rows = resp.json().get("result", {}).get("list", [])
            if len(rows) >= 60:
                rows = list(reversed(rows))
                df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "quote_vol"])
                for c in ["open", "high", "low", "close", "volume", "quote_vol"]:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
                bull_ratio = ((df["close"] - df["low"]) / (df["high"] - df["low"]).replace(0, np.nan)).fillna(0.5)
                df["taker_buy_base"] = df["volume"] * bull_ratio.clip(0.2, 0.8)
                df.dropna(subset=["open", "high", "low", "close", "volume"], inplace=True)
                df.reset_index(drop=True, inplace=True)
                return df
    except Exception:
        pass

    return pd.DataFrame()

def fetch_funding_and_oi(symbol: str) -> dict:
    """Fetch funding rate and 1H Open Interest delta (%) with Bybit fallback."""
    out = {"funding_rate": 0.0, "oi_delta_pct": 0.0}

    try:
        r_prem = SESSION.get(
            f"{BINANCE_FAPI_BASE}/fapi/v1/premiumIndex",
            params={"symbol": symbol},
            timeout=5,
        )
        if r_prem.status_code == 200:
            out["funding_rate"] = float(r_prem.json().get("lastFundingRate", 0.0)) * 100.0
    except Exception:
        pass

    try:
        r_oi = SESSION.get(
            f"{BINANCE_FAPI_BASE}/futures/data/openInterestHist",
            params={"symbol": symbol, "period": "1h", "limit": 4},
            timeout=5,
        )
        if r_oi.status_code == 200:
            oi_data = r_oi.json()
            if isinstance(oi_data, list) and len(oi_data) >= 2:
                prev_oi = float(oi_data[-2]["sumOpenInterestValue"])
                curr_oi = float(oi_data[-1]["sumOpenInterestValue"])
                if prev_oi > 0:
                    out["oi_delta_pct"] = ((curr_oi - prev_oi) / prev_oi) * 100.0
                    return out
    except Exception:
        pass

    try:
        r_bybit = SESSION.get(
            f"{BYBIT_V5_BASE}/v5/market/open-interest",
            params={"category": "linear", "symbol": symbol, "intervalTime": "1h", "limit": 3},
            timeout=5,
        )
        if r_bybit.status_code == 200:
            lst = r_bybit.json().get("result", {}).get("list", [])
            if len(lst) >= 2:
                curr_oi = float(lst[0]["openInterest"])
                prev_oi = float(lst[1]["openInterest"])
                if prev_oi > 0:
                    out["oi_delta_pct"] = ((curr_oi - prev_oi) / prev_oi) * 100.0
    except Exception:
        pass

    return out

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach EMA, RSI, ATR, ADX, Bollinger Bands, Keltner Channels, and RVOL."""
    if df.empty or len(df) < 60:
        return df

    close = df["close"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]

    df["ema9"] = close.ewm(span=9, adjust=False).mean()
    df["ema21"] = close.ewm(span=21, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()
    df["ema200"] = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["atr_pct"] = (df["atr"] / close) * 100.0

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr_smooth = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / tr_smooth
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / tr_smooth
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["bb_upper"] = sma20 + 2.0 * std20
    df["bb_lower"] = sma20 - 2.0 * std20

    kc_mid = close.ewm(span=20, adjust=False).mean()
    df["kc_upper"] = kc_mid + 1.5 * df["atr"]
    df["kc_lower"] = kc_mid - 1.5 * df["atr"]
    df["squeeze_on"] = (df["bb_upper"] < df["kc_upper"]) & (df["bb_lower"] > df["kc_lower"])

    vol_ma20 = vol.rolling(20).mean().replace(0, np.nan)
    df["rvol"] = (vol / vol_ma20).fillna(1.0)
    df["taker_ratio"] = (df["taker_buy_base"] / vol.replace(0, np.nan)).fillna(0.5)

    return df

def find_swing_levels(df: pd.DataFrame, lookback: int = 48, order: int = 3) -> dict:
    """Identify recent structural swing highs and swing lows on 1H/4H data."""
    if df.empty or len(df) < lookback:
        return {"swing_high": np.nan, "swing_low": np.nan, "highs": [], "lows": []}

    sub = df.iloc[-lookback:].reset_index(drop=True)
    highs, lows = [], []
    for i in range(order, len(sub) - order):
        window_h = sub["high"].iloc[i - order : i + order + 1]
        window_l = sub["low"].iloc[i - order : i + order + 1]
        if sub["high"].iloc[i] == window_h.max():
            highs.append(float(sub["high"].iloc[i]))
        if sub["low"].iloc[i] == window_l.min():
            lows.append(float(sub["low"].iloc[i]))

    return {
        "swing_high": highs[-1] if highs else float(sub["high"].max()),
        "swing_low": lows[-1] if lows else float(sub["low"].min()),
        "highs": highs[-4:],
        "lows": lows[-4:],
    }
# ==============================================================================
# ENGINE.PY — PART 2 OF 4
# 1H & 4H SWING CANDLESTICK & CHART PATTERN DETECTOR (NON-BLOCKING BOOSTERS)
# ==============================================================================

def _candle_parts(row: pd.Series) -> dict:
    """Return body, upper wick, lower wick, total range, and direction flags."""
    o = float(row["open"])
    h = float(row["high"])
    l = float(row["low"])
    c = float(row["close"])
    rng = max(h - l, 1e-9)
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    return {
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "body": body,
        "body_pct": body / rng,
        "upper_pct": upper_wick / rng,
        "lower_pct": lower_wick / rng,
        "bullish": c > o,
        "bearish": c < o,
    }

def detect_swing_patterns(df: pd.DataFrame, tf_label: str = "1H") -> dict:
    """Detect 1H / 4H candlestick and multi-bar chart patterns for score boosting."""
    result = {"long_boost": 0, "short_boost": 0, "long_tags": [], "short_tags": []}
    if df.empty or len(df) < 35:
        return result

    c_prev2 = _candle_parts(df.iloc[-4])
    c_prev1 = _candle_parts(df.iloc[-3])
    c_last = _candle_parts(df.iloc[-2])
    mult = 1.25 if tf_label == "4H" else 1.0

    # 1. Hammer / Bullish Pin Bar
    if c_last["lower_pct"] >= 0.55 and c_last["upper_pct"] <= 0.20 and c_last["body_pct"] <= 0.35:
        result["long_boost"] += int(round(5 * mult))
        result["long_tags"].append(f"{tf_label}-Hammer")

    # 2. Shooting Star / Bearish Pin Bar
    if c_last["upper_pct"] >= 0.55 and c_last["lower_pct"] <= 0.20 and c_last["body_pct"] <= 0.35:
        result["short_boost"] += int(round(5 * mult))
        result["short_tags"].append(f"{tf_label}-ShootingStar")

    # 3. Bullish Engulfing
    if (
        c_prev1["bearish"]
        and c_last["bullish"]
        and c_last["close"] >= c_prev1["open"]
        and c_last["open"] <= c_prev1["close"]
        and c_last["body"] > c_prev1["body"] * 1.15
    ):
        result["long_boost"] += int(round(6 * mult))
        result["long_tags"].append(f"{tf_label}-BullEngulf")

    # 4. Bearish Engulfing
    if (
        c_prev1["bullish"]
        and c_last["bearish"]
        and c_last["close"] <= c_prev1["open"]
        and c_last["open"] >= c_prev1["close"]
        and c_last["body"] > c_prev1["body"] * 1.15
    ):
        result["short_boost"] += int(round(6 * mult))
        result["short_tags"].append(f"{tf_label}-BearEngulf")

    # 5. Morning Star (3-bar bullish reversal)
    if (
        c_prev2["bearish"]
        and c_prev2["body_pct"] >= 0.50
        and c_prev1["body_pct"] <= 0.35
        and c_last["bullish"]
        and c_last["body_pct"] >= 0.45
        and c_last["close"] > (c_prev2["open"] + c_prev2["close"]) / 2.0
    ):
        result["long_boost"] += int(round(7 * mult))
        result["long_tags"].append(f"{tf_label}-MorningStar")

    # 6. Evening Star (3-bar bearish reversal)
    if (
        c_prev2["bullish"]
        and c_prev2["body_pct"] >= 0.50
        and c_prev1["body_pct"] <= 0.35
        and c_last["bearish"]
        and c_last["body_pct"] >= 0.45
        and c_last["close"] < (c_prev2["open"] + c_prev2["close"]) / 2.0
    ):
        result["short_boost"] += int(round(7 * mult))
        result["short_tags"].append(f"{tf_label}-EveningStar")

    # 7. Bull / Bear Flag Breakout
    pole_slice = df.iloc[-10:-6]
    flag_slice = df.iloc[-6:-2]
    if len(pole_slice) == 4 and len(flag_slice) == 4:
        pole_open = float(pole_slice["open"].iloc[0])
        pole_move = (float(pole_slice["close"].iloc[-1]) - pole_open) / max(pole_open, 1e-9)
        flag_high = float(flag_slice["high"].max())
        flag_low = float(flag_slice["low"].min())
        flag_span = (flag_high - flag_low) / max(flag_low, 1e-9)

        if pole_move >= 0.025 and flag_span <= abs(pole_move) * 0.65 and c_last["close"] > flag_high:
            result["long_boost"] += int(round(7 * mult))
            result["long_tags"].append(f"{tf_label}-BullFlag")

        if pole_move <= -0.025 and flag_span <= abs(pole_move) * 0.65 and c_last["close"] < flag_low:
            result["short_boost"] += int(round(7 * mult))
            result["short_tags"].append(f"{tf_label}-BearFlag")

    # 8. Double Bottom ("W") / Double Top ("M") Neckline Break on 1H
    if tf_label == "1H":
        win = df.iloc[-32:-1].reset_index(drop=True)
        mid = len(win) // 2
        l_low = float(win["low"].iloc[:mid].min())
        r_low = float(win["low"].iloc[mid:-2].min())
        neck_hi = float(win["high"].iloc[4:-2].max())

        if abs(l_low - r_low) / max(l_low, 1e-9) <= 0.009 and (neck_hi - l_low) / max(l_low, 1e-9) >= 0.015 and c_last["close"] > neck_hi:
            result["long_boost"] += 8
            result["long_tags"].append("1H-DoubleBottom")

        l_hi = float(win["high"].iloc[:mid].max())
        r_hi = float(win["high"].iloc[mid:-2].max())
        neck_lo = float(win["low"].iloc[4:-2].min())

        if abs(l_hi - r_hi) / max(l_hi, 1e-9) <= 0.009 and (l_hi - neck_lo) / max(neck_lo, 1e-9) >= 0.015 and c_last["close"] < neck_lo:
            result["short_boost"] += 8
            result["short_tags"].append("1H-DoubleTop")

    return result
# ==============================================================================
# ==============================================================================
# ENGINE.PY — PART 3 OF 4
# BTC 4H/1D REGIME GUARD, 7-DAY RANGE FILTER & 5 ADX/VOLUME-GATED SETUPS
# ==============================================================================

def get_btc_swing_regime() -> dict:
    """Evaluate Bitcoin on 1H, 4H, and 1D for macro trend alignment."""
    df_1h = compute_indicators(fetch_klines("BTCUSDT", "1h", 120))
    df_4h = compute_indicators(fetch_klines("BTCUSDT", "4h", 120))
    df_1d = compute_indicators(fetch_klines("BTCUSDT", "1d", 100))

    if df_1h.empty or df_4h.empty or df_1d.empty:
        return {"bias": "NEUTRAL", "adx_4h": 0.0, "allow_long": True, "allow_short": True, "summary": "BTC Fallback Active"}

    c1h, c4h, c1d = df_1h.iloc[-2], df_4h.iloc[-2], df_1d.iloc[-2]
    bull_1h = c1h["close"] > c1h["ema21"]
    bull_4h = c4h["close"] > c4h["ema21"] and c4h["ema21"] > c4h["ema50"]
    bear_4h = c4h["close"] < c4h["ema21"] and c4h["ema21"] < c4h["ema50"]
    bull_1d = c1d["close"] > c1d["ema21"]
    bear_1d = c1d["close"] < c1d["ema21"]
    adx_4h = float(c4h["adx"])

    allow_long = not (bear_4h and bear_1d and adx_4h >= 24.0)
    allow_short = not (bull_4h and bull_1d and adx_4h >= 24.0)

    if bull_4h and bull_1d:
        bias = "STRONG BULL"
    elif bear_4h and bear_1d:
        bias = "STRONG BEAR"
    elif bull_1h or bull_4h:
        bias = "MILD BULL"
    elif not bull_1h and bear_4h:
        bias = "MILD BEAR"
    else:
        bias = "RANGE / MIXED"

    return {
        "bias": bias,
        "adx_4h": round(adx_4h, 1),
        "allow_long": allow_long,
        "allow_short": allow_short,
        "summary": f"BTC {bias} | 4H ADX {adx_4h:.1f}",
    }

def check_7d_range_guard(df_1h: pd.DataFrame, side: str, setup_type: str) -> tuple[bool, str]:
    """Block chasing extreme 7-day highs/lows unless setup is BREAK-RETEST or SQUEEZE."""
    if len(df_1h) < 168:
        return True, "OK"

    wk = df_1h.iloc[-168:]
    wk_hi, wk_lo = float(wk["high"].max()), float(wk["low"].min())
    curr = float(df_1h["close"].iloc[-1])
    pos = ((curr - wk_lo) / max(wk_hi - wk_lo, 1e-9)) * 100.0

    brk = setup_type in ("BREAK-RETEST", "SQUEEZE")
    if side == "LONG" and pos > (94.0 if brk else 86.0):
        return False, f"Near 7D High ({pos:.0f}%)"
    if side == "SHORT" and pos < (6.0 if brk else 14.0):
        return False, f"Near 7D Low ({pos:.0f}%)"
    return True, f"7D Pos {pos:.0f}%"

def detect_big_move_setup(df_1h: pd.DataFrame, df_4h: pd.DataFrame, df_1d: pd.DataFrame, swings_4h: dict) -> dict | None:
    """Detect Pullback, Break-Retest, Squeeze, Liquidity Sweep, or Reversal with ADX & RVOL gates."""
    if len(df_1h) < 60 or len(df_4h) < 60 or len(df_1d) < 60:
        return None

    c1, p1, live = df_1h.iloc[-2], df_1h.iloc[-3], df_1h.iloc[-1]
    c4, cd = df_4h.iloc[-2], df_1d.iloc[-2]

    price = float(live["close"])
    e21, e50 = float(c1["ema21"]), float(c1["ema50"])
    rsi, rvol, taker = float(c1["rsi"]), float(c1["rvol"]), float(c1["taker_ratio"])
    adx_1h, adx_4h = float(c1["adx"]), float(c4["adx"])

    b1h = float(c1["close"]) > e21 and e21 > e50
    s1h = float(c1["close"]) < e21 and e21 < e50
    b4h = float(c4["close"]) > float(c4["ema21"]) and float(c4["ema21"]) > float(c4["ema50"])
    s4h = float(c4["close"]) < float(c4["ema21"]) and float(c4["ema21"]) < float(c4["ema50"])
    b1d = float(cd["close"]) > float(cd["ema21"])
    s1d = float(cd["close"]) < float(cd["ema21"])

    dist_e21 = abs(price - e21) / max(e21, 1e-9) * 100.0
    sh4, sl4 = swings_4h.get("swing_high", np.nan), swings_4h.get("swing_low", np.nan)
    cands = []

    # 1. PULLBACK (Requires ADX >= 20 trend & RVOL >= 0.95x active participation)
    if adx_1h >= 20.0 and adx_4h >= 19.0 and rvol >= 0.95:
        if b1h and b4h and b1d and (float(c1["low"]) <= e21 * 1.006 or dist_e21 <= 1.35):
            if float(c1["close"]) > e21 and 44.0 <= rsi <= 65.0 and taker >= 0.52:
                sc = 73 + (4 if rvol >= 1.25 else 0) + (4 if adx_1h >= 25.0 else 0)
                cands.append({"side": "LONG", "setup": "PULLBACK", "base_score": sc, "reason": f"1H+4H+1D Pullback (ADX {adx_1h:.0f}, {rvol:.2f}x RVOL)"})

        if s1h and s4h and s1d and (float(c1["high"]) >= e21 * 0.994 or dist_e21 <= 1.35):
            if float(c1["close"]) < e21 and 35.0 <= rsi <= 56.0 and taker <= 0.48:
                sc = 73 + (4 if rvol >= 1.25 else 0) + (4 if adx_1h >= 25.0 else 0)
                cands.append({"side": "SHORT", "setup": "PULLBACK", "base_score": sc, "reason": f"1H+4H+1D Bounce (ADX {adx_1h:.0f}, {rvol:.2f}x RVOL)"})

    # 2. BREAK & RETEST (4H Level Throwback / Retest)
    if not np.isnan(sh4) and b4h and (float(p1["close"]) > sh4 or float(df_1h["close"].iloc[-4]) > sh4):
        if abs(float(c1["low"]) - sh4) / sh4 <= 0.0080 and float(c1["close"]) > sh4 and rvol >= 1.00:
            cands.append({"side": "LONG", "setup": "BREAK-RETEST", "base_score": 76, "reason": f"4H Resistance Break & Retest at {sh4:.4f}"})

    if not np.isnan(sl4) and s4h and (float(p1["close"]) < sl4 or float(df_1h["close"].iloc[-4]) < sl4):
        if abs(float(c1["high"]) - sl4) / sl4 <= 0.0080 and float(c1["close"]) < sl4 and rvol >= 1.00:
            cands.append({"side": "SHORT", "setup": "BREAK-RETEST", "base_score": 76, "reason": f"4H Support Breakdown & Retest at {sl4:.4f}"})

    # 3. VOLATILITY SQUEEZE EXPANSION
    if bool(df_1h["squeeze_on"].iloc[-5:-2].any()) and rvol >= 1.30:
        if b4h and float(c1["close"]) > float(c1["bb_upper"]) and taker >= 0.53:
            cands.append({"side": "LONG", "setup": "SQUEEZE", "base_score": 78, "reason": f"1H Squeeze Expansion Up ({rvol:.2f}x RVOL)"})
        if s4h and float(c1["close"]) < float(c1["bb_lower"]) and taker <= 0.47:
            cands.append({"side": "SHORT", "setup": "SQUEEZE", "base_score": 78, "reason": f"1H Squeeze Expansion Down ({rvol:.2f}x RVOL)"})

    # 4. LIQUIDITY SWEEP REVERSAL
    if not np.isnan(sl4) and float(c1["low"]) < sl4 * 0.997 and float(c1["close"]) > sl4 and rvol >= 1.25 and rsi <= 45.0:
        cands.append({"side": "LONG", "setup": "LIQ-SWEEP", "base_score": 75, "reason": f"Liquidity Sweep Below 4H Low ({sl4:.4f})"})

    if not np.isnan(sh4) and float(c1["high"]) > sh4 * 1.003 and float(c1["close"]) < sh4 and rvol >= 1.25 and rsi >= 55.0:
        cands.append({"side": "SHORT", "setup": "LIQ-SWEEP", "base_score": 75, "reason": f"Liquidity Sweep Above 4H High ({sh4:.4f})"})

    # 5. TREND REVERSAL (EMA21/50 Cross + Volume Surge)
    if float(p1["ema21"]) <= float(p1["ema50"]) and e21 > e50 and float(c1["close"]) > e21 and rvol >= 1.25 and taker >= 0.53:
        cands.append({"side": "LONG", "setup": "REVERSAL", "base_score": 74, "reason": f"1H Bullish Reversal (EMA21/50 Cross + {rvol:.2f}x RVOL)"})

    if float(p1["ema21"]) >= float(p1["ema50"]) and e21 < e50 and float(c1["close"]) < e21 and rvol >= 1.25 and taker <= 0.47:
        cands.append({"side": "SHORT", "setup": "REVERSAL", "base_score": 74, "reason": f"1H Bearish Reversal (EMA21/50 Cross + {rvol:.2f}x RVOL)"})

    if not cands:
        return None
    cands.sort(key=lambda x: x["base_score"], reverse=True)
    return cands[0]
# ==============================================================================
# ==============================================================================
# ENGINE.PY — PART 4 OF 4
# DATA-DRIVEN ~1-HOUR SL/TP ENGINE, 0.95X-GATED PATTERN BOOST & SCANNER
# ==============================================================================

def calculate_swing_levels(
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    side: str,
    setup_type: str,
    leverage: int = 20,
    margin_usd: float = 20.0,
) -> dict | None:
    """Compute per-coin data-driven SL & ~1-hour TP from live 1H ATR, wicks, RVOL & walls."""
    price = float(df_1h["close"].iloc[-1])
    atr_1h = float(df_1h["atr"].iloc[-2])
    atr_1h_pct = (atr_1h / max(price, 1e-9)) * 100.0
    rvol_1h = float(df_1h["rvol"].iloc[-2])
    adx_1h = float(df_1h["adx"].iloc[-2])

    # 20x Isolated liquidation protection
    liq_dist_pct = (100.0 / max(leverage, 1)) * 0.90
    max_safe_sl = min(HARD_MAX_SL_PCT, max(0.85, liq_dist_pct - 2.20))

    # Data-driven SL bounds based on this coin's own 1H ATR
    dyn_min_sl = max(EXCHANGE_MIN_SL_PCT, 0.72 * atr_1h_pct)
    dyn_max_sl = min(max_safe_sl, max(dyn_min_sl + 0.25, 1.35 * atr_1h_pct))

    # Recent 4-hour local wick protection (4 closed 1H bars)
    local_low = float(df_1h["low"].iloc[-5:-1].min())
    local_high = float(df_1h["high"].iloc[-5:-1].max())

    # Expected ~1-hour expansion factor based on live RVOL & ADX speed
    speed_mult = 1.25 + min(0.35, max(0.0, (rvol_1h - 1.0) * 0.45)) + (0.12 if adx_1h >= 25.0 else 0.0)
    if setup_type in ("SQUEEZE", "BREAK-RETEST"):
        speed_mult += 0.15

    raw_1h_move_pct = atr_1h_pct * speed_mult

    if side == "LONG":
        wick_sl_pct = ((price - (local_low - 0.25 * atr_1h)) / price) * 100.0
        sl_pct = max(dyn_min_sl, min(dyn_max_sl, wick_sl_pct))
        sl_price = price * (1.0 - sl_pct / 100.0)

        # Clamp TP just before nearest 24H/4H overhead resistance wall so it stays realistic
        wall_high = float(df_1h["high"].iloc[-24:-1].max())
        wall_room_pct = ((wall_high - price) / price) * 100.0 * 0.92
        tp_pct = raw_1h_move_pct
        if wall_room_pct >= sl_pct * MIN_RR_RATIO:
            tp_pct = min(tp_pct, wall_room_pct)
        tp_pct = max(tp_pct, sl_pct * MIN_RR_RATIO)
        tp_price = price * (1.0 + tp_pct / 100.0)
    else:
        wick_sl_pct = (((local_high + 0.25 * atr_1h) - price) / price) * 100.0
        sl_pct = max(dyn_min_sl, min(dyn_max_sl, wick_sl_pct))
        sl_price = price * (1.0 + sl_pct / 100.0)

        # Clamp TP just above nearest 24H/4H support floor so it stays realistic
        wall_low = float(df_1h["low"].iloc[-24:-1].min())
        wall_room_pct = ((price - wall_low) / price) * 100.0 * 0.92
        tp_pct = raw_1h_move_pct
        if wall_room_pct >= sl_pct * MIN_RR_RATIO:
            tp_pct = min(tp_pct, wall_room_pct)
        tp_pct = max(tp_pct, sl_pct * MIN_RR_RATIO)
        tp_price = price * (1.0 - tp_pct / 100.0)

    rr_ratio = tp_pct / max(sl_pct, 1e-9)
    if rr_ratio < MIN_RR_RATIO:
        return None

    notional = margin_usd * leverage
    eff_hourly_rate = max(atr_1h_pct * max(0.85, min(1.35, rvol_1h * 0.85)), 0.25)
    est_mins = max(35, min(150, int(round((tp_pct / eff_hourly_rate) * 60.0))))

    return {
        "entry": price,
        "sl": sl_price,
        "tp": tp_price,
        "sl_pct": round(sl_pct, 2),
        "tp_pct": round(tp_pct, 2),
        "rr": round(rr_ratio, 2),
        "est_profit_usd": round(notional * (tp_pct / 100.0), 2),
        "est_loss_usd": round(notional * (sl_pct / 100.0), 2),
        "est_hours": f"~{est_mins}m–{est_mins + 30}m",
    }

def scan_single_coin(
    symbol: str,
    btc_regime: dict,
    leverage: int = 20,
    margin_usd: float = 20.0,
    min_score: int = 75,
) -> dict:
    """Analyze one coin across 1H, 4H, and 1D and return a data-driven signal/status dict."""
    base_row = {
        "symbol": symbol,
        "status": "NO SIGNAL",
        "side": "-",
        "setup": "-",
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
        "patterns": "None",
        "rvol": 0.0,
        "oi_delta": 0.0,
        "note": "Scanning...",
    }

    df_1h = compute_indicators(fetch_klines(symbol, "1h", 200))
    df_4h = compute_indicators(fetch_klines(symbol, "4h", 120))
    df_1d = compute_indicators(fetch_klines(symbol, "1d", 100))

    if df_1h.empty or df_4h.empty or df_1d.empty:
        base_row["note"] = "Insufficient kline data"
        return base_row

    base_row["price"] = float(df_1h["close"].iloc[-1])
    rvol_1h = float(df_1h["rvol"].iloc[-2])
    base_row["rvol"] = round(rvol_1h, 2)

    swings_4h = find_swing_levels(df_4h, lookback=48, order=3)
    setup = detect_big_move_setup(df_1h, df_4h, df_1d, swings_4h)

    if setup is None:
        base_row["note"] = f"Waiting for ADX/Vol setup (1H ADX {df_1h['adx'].iloc[-2]:.0f} | RVOL {rvol_1h:.2f}x)"
        return base_row

    side, setup_type = setup["side"], setup["setup"]

    if side == "LONG" and not btc_regime.get("allow_long", True) and setup_type not in ("REVERSAL", "LIQ-SWEEP"):
        base_row["note"] = f"Blocked by {btc_regime.get('summary', 'BTC Bear')}"
        return base_row
    if side == "SHORT" and not btc_regime.get("allow_short", True) and setup_type not in ("REVERSAL", "LIQ-SWEEP"):
        base_row["note"] = f"Blocked by {btc_regime.get('summary', 'BTC Bull')}"
        return base_row

    ok_range, range_note = check_7d_range_guard(df_1h, side, setup_type)
    if not ok_range:
        base_row["note"] = f"Blocked: {range_note}"
        return base_row

    # Pattern boost counts when volume confirms (RVOL >= 0.95x) and is capped at +10
    pat_1h = detect_swing_patterns(df_1h, "1H")
    pat_4h = detect_swing_patterns(df_4h, "4H")
    raw_pat_boost = (pat_1h["long_boost"] + pat_4h["long_boost"]) if side == "LONG" else (pat_1h["short_boost"] + pat_4h["short_boost"])
    pat_boost = min(raw_pat_boost, 10) if rvol_1h >= 0.95 else 0
    pat_tags = (pat_4h["long_tags"] + pat_1h["long_tags"]) if side == "LONG" else (pat_4h["short_tags"] + pat_1h["short_tags"])

    deriv = fetch_funding_and_oi(symbol)
    oi_delta = deriv["oi_delta_pct"]
    funding = deriv["funding_rate"]
    oi_boost = 4 if oi_delta > 0.35 else (2 if oi_delta > 0.05 else 0)
    fund_boost = 2 if (side == "LONG" and funding < 0.03) or (side == "SHORT" and funding > -0.03) else 0

    total_score = min(100, setup["base_score"] + pat_boost + oi_boost + fund_boost)
    if total_score < min_score:
        base_row["note"] = f"{setup_type} ({side}) score {total_score} < {min_score}"
        return base_row

    levels = calculate_swing_levels(df_1h, df_4h, side, setup_type, leverage, margin_usd)
    if levels is None:
        base_row["note"] = f"{setup_type} ({side}) R:R below {MIN_RR_RATIO}x"
        return base_row

    atr_pct_now = float(df_1h["atr_pct"].iloc[-2])
    return {
        "symbol": symbol,
        "status": "ACTIVE SIGNAL",
        "side": side,
        "setup": setup_type,
        "score": int(total_score),
        "price": levels["entry"],
        "sl": levels["sl"],
        "tp": levels["tp"],
        "sl_pct": levels["sl_pct"],
        "tp_pct": levels["tp_pct"],
        "rr": levels["rr"],
        "est_profit": levels["est_profit_usd"],
        "est_loss": levels["est_loss_usd"],
        "est_time": levels["est_hours"],
        "patterns": ", ".join(pat_tags) if pat_tags else "Trend/Vol Core",
        "rvol": round(rvol_1h, 2),
        "oi_delta": round(oi_delta, 2),
        "note": f"{setup['reason']} | 1H ATR {atr_pct_now:.2f}% | {range_note}",
    }

def run_swing_scanner(
    coins: list[str] | None = None,
    leverage: int = 20,
    margin_usd: float = 20.0,
    min_score: int = 75,
) -> tuple[pd.DataFrame, dict]:
    """Scan all selected coins in parallel and return sorted DataFrame + BTC regime."""
    watchlist = coins if coins else DEFAULT_SWING_COINS
    btc_regime = get_btc_swing_regime()

    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            pool.submit(scan_single_coin, sym, btc_regime, leverage, margin_usd, min_score): sym
            for sym in watchlist
        }
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as exc:
                results.append({
                    "symbol": futures[fut],
                    "status": "ERROR",
                    "side": "-",
                    "setup": "-",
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
                    "patterns": "-",
                    "rvol": 0.0,
                    "oi_delta": 0.0,
                    "note": f"Scan error: {exc}",
                })

    df_out = pd.DataFrame(results)
    if not df_out.empty:
        df_out["is_active"] = (df_out["status"] == "ACTIVE SIGNAL").astype(int)
        df_out.sort_values(by=["is_active", "score", "rvol"], ascending=[False, False, False], inplace=True)
        df_out.drop(columns=["is_active"], inplace=True)
        df_out.reset_index(drop=True, inplace=True)

    return df_out, btc_regime
