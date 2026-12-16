# ==============================================================================
# ENGINE.PY — PART 1 OF 4
# 1H-4H SWING SCANNER ENGINE (20X ISOLATED | 1.5% - 4.5% TARGETS)
# Core Config, 12-Coin Watchlist, Binance Futures Fetchers & Indicators
# ==============================================================================

import time
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests

BINANCE_FAPI_BASE = "https://binance.com"

# 12 High-Liquidity, High-Beta Binance Futures Swing Coins
DEFAULT_SWING_COINS = [
    "SOLUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "SUIUSDT",
    "BNBUSDT",
    "ZECUSDT",
    "AVAXUSDT",
    "NEARUSDT",
    "FETUSDT",
    "INJUSDT",
    "1000PEPEUSDT",
    "APTUSDT",
]

# 20x Isolated Leverage Safety & Swing Target Guardrails
MIN_SL_PCT = 1.15       # Wide enough to survive normal 1H swing wicks
MAX_SL_PCT = 2.20       # Hard cap (~44% ROE at 20x) to keep >2.3% liquidation buffer
MIN_TP_PCT = 1.80       # Minimum 1.8% price target (+36% ROE at 20x)
MAX_TP_PCT = 4.50       # Realistic 1H-4H multi-hour swing target (+90% ROE at 20x)
MIN_RR_RATIO = 1.55     # Minimum Reward-to-Risk ratio

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 SwingScanner/2.0"})


def fetch_klines(symbol: str, interval: str = "1h", limit: int = 200) -> pd.DataFrame:
    """Fetch Binance Futures OHLCV klines and return clean numeric DataFrame."""
    url = f"{BINANCE_FAPI_BASE}/fapi/v1/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    try:
        resp = SESSION.get(url, params=params, timeout=8)
        resp.raise_for_status()
        raw = resp.json()
        if not raw or len(raw) < 60:
            return pd.DataFrame()
        cols = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_vol", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore"
        ]
        df = pd.DataFrame(raw, columns=cols)
        num_cols = ["open", "high", "low", "close", "volume", "quote_vol", "taker_buy_base"]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df.dropna(subset=["open", "high", "low", "close", "volume"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df
    except Exception:
        return pd.DataFrame()


def fetch_funding_and_oi(symbol: str) -> dict:
    """Fetch current funding rate and 1H Open Interest delta (%) for confirmation."""
    out = {"funding_rate": 0.0, "oi_delta_pct": 0.0}
    try:
        r_prem = SESSION.get(
            f"{BINANCE_FAPI_BASE}/fapi/v1/premiumIndex",
            params={"symbol": symbol},
            timeout=6,
        )
        if r_prem.status_code == 200:
            out["funding_rate"] = float(r_prem.json().get("lastFundingRate", 0.0)) * 100.0
    except Exception:
        pass

    try:
        r_oi = SESSION.get(
            f"{BINANCE_FAPI_BASE}/futures/data/openInterestHist",
            params={"symbol": symbol, "period": "1h", "limit": 4},
            timeout=6,
        )
        if r_oi.status_code == 200:
            oi_data = r_oi.json()
            if isinstance(oi_data, list) and len(oi_data) >= 2:
                prev_oi = float(oi_data[-2]["sumOpenInterestValue"])
                curr_oi = float(oi_data[-1]["sumOpenInterestValue"])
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

    # EMAs
    df["ema9"] = close.ewm(span=9, adjust=False).mean()
    df["ema21"] = close.ewm(span=21, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()
    df["ema200"] = close.ewm(span=200, adjust=False).mean()

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["atr_pct"] = (df["atr"] / close) * 100.0

    # ADX (14)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr_smooth = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / tr_smooth
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / tr_smooth
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    df["plus_di"] = plus_di.fillna(0.0)
    df["minus_di"] = minus_di.fillna(0.0)

    # Bollinger Bands (20, 2.0) & Keltner Channels (20, 1.5) for Volatility Squeeze
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["bb_upper"] = sma20 + 2.0 * std20
    df["bb_lower"] = sma20 - 2.0 * std20
    df["bb_width"] = ((df["bb_upper"] - df["bb_lower"]) / sma20.replace(0, np.nan)) * 100.0

    kc_mid = close.ewm(span=20, adjust=False).mean()
    df["kc_upper"] = kc_mid + 1.5 * df["atr"]
    df["kc_lower"] = kc_mid - 1.5 * df["atr"]
    df["squeeze_on"] = (df["bb_upper"] < df["kc_upper"]) & (df["bb_lower"] > df["kc_lower"])

    # Relative Volume (RVOL) & Taker Buy Ratio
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

    recent_high = highs[-1] if highs else float(sub["high"].max())
    recent_low = lows[-1] if lows else float(sub["low"].min())
    return {
        "swing_high": recent_high,
        "swing_low": recent_low,
        "highs": highs[-4:],
        "lows": lows[-4:],
    }
# ==============================================================================
# ENGINE.PY — PART 2 OF 4
# 1H & 4H SWING CANDLESTICK & CHART PATTERN DETECTOR (NON-BLOCKING BOOSTERS)
# ==============================================================================


def _candle_parts(row: pd.Series) -> dict:
    """Return body, upper wick, lower wick, total range, and bullish flag."""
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
        "range": rng,
        "body": body,
        "body_pct": body / rng,
        "upper_pct": upper_wick / rng,
        "lower_pct": lower_wick / rng,
        "bullish": c > o,
        "bearish": c < o,
    }


def detect_swing_patterns(df: pd.DataFrame, tf_label: str = "1H") -> dict:
    """
    Detect 1H / 4H candlestick and multi-bar chart patterns on the last closed bar (-2)
    and active bar (-1). Returns directional score boosts and readable pattern tags.
    """
    result = {
        "long_boost": 0,
        "short_boost": 0,
        "long_tags": [],
        "short_tags": [],
    }
    if df.empty or len(df) < 30:
        return result

    # Use last 3 completed candles (-4, -3, -2) plus live forming candle (-1) check
    c_prev2 = _candle_parts(df.iloc[-4])
    c_prev1 = _candle_parts(df.iloc[-3])
    c_last = _candle_parts(df.iloc[-2])

    mult = 1.25 if tf_label == "4H" else 1.0

    # 1. Hammer / Bullish Pin Bar (long lower wick >= 55% of range, small upper wick)
    if (
        c_last["lower_pct"] >= 0.55
        and c_last["upper_pct"] <= 0.20
        and c_last["body_pct"] <= 0.35
    ):
        pts = int(round(8 * mult))
        result["long_boost"] += pts
        result["long_tags"].append(f"{tf_label}-Hammer")

    # 2. Shooting Star / Bearish Pin Bar (long upper wick >= 55% of range, small lower wick)
    if (
        c_last["upper_pct"] >= 0.55
        and c_last["lower_pct"] <= 0.20
        and c_last["body_pct"] <= 0.35
    ):
        pts = int(round(8 * mult))
        result["short_boost"] += pts
        result["short_tags"].append(f"{tf_label}-ShootingStar")

    # 3. Bullish Engulfing (bearish c_prev1 engulfed by larger bullish c_last)
    if (
        c_prev1["bearish"]
        and c_last["bullish"]
        and c_last["close"] >= c_prev1["open"]
        and c_last["open"] <= c_prev1["close"]
        and c_last["body"] > c_prev1["body"] * 1.15
    ):
        pts = int(round(10 * mult))
        result["long_boost"] += pts
        result["long_tags"].append(f"{tf_label}-BullEngulf")

    # 4. Bearish Engulfing (bullish c_prev1 engulfed by larger bearish c_last)
    if (
        c_prev1["bullish"]
        and c_last["bearish"]
        and c_last["close"] <= c_prev1["open"]
        and c_last["open"] >= c_prev1["close"]
        and c_last["body"] > c_prev1["body"] * 1.15
    ):
        pts = int(round(10 * mult))
        result["short_boost"] += pts
        result["short_tags"].append(f"{tf_label}-BearEngulf")

    # 5. Morning Star (3-bar bullish reversal: strong red -> small indecision -> strong green)
    if (
        c_prev2["bearish"]
        and c_prev2["body_pct"] >= 0.50
        and c_prev1["body_pct"] <= 0.35
        and c_last["bullish"]
        and c_last["body_pct"] >= 0.45
        and c_last["close"] > (c_prev2["open"] + c_prev2["close"]) / 2.0
    ):
        pts = int(round(12 * mult))
        result["long_boost"] += pts
        result["long_tags"].append(f"{tf_label}-MorningStar")

    # 6. Evening Star (3-bar bearish reversal: strong green -> small indecision -> strong red)
    if (
        c_prev2["bullish"]
        and c_prev2["body_pct"] >= 0.50
        and c_prev1["body_pct"] <= 0.35
        and c_last["bearish"]
        and c_last["body_pct"] >= 0.45
        and c_last["close"] < (c_prev2["open"] + c_prev2["close"]) / 2.0
    ):
        pts = int(round(12 * mult))
        result["short_boost"] += pts
        result["short_tags"].append(f"{tf_label}-EveningStar")

    # 7. Bullish / Bearish Flag Breakout (strong prior impulse pole + tight 4-bar consolidation + breakout)
    pole_slice = df.iloc[-10:-6]
    flag_slice = df.iloc[-6:-2]
    if len(pole_slice) == 4 and len(flag_slice) == 4:
        pole_move = (float(pole_slice["close"].iloc[-1]) - float(pole_slice["open"].iloc[0])) / float(pole_slice["open"].iloc[0])
        flag_high = float(flag_slice["high"].max())
        flag_low = float(flag_slice["low"].min())
        flag_span = (flag_high - flag_low) / max(flag_low, 1e-9)

        if pole_move >= 0.025 and flag_span <= abs(pole_move) * 0.65 and c_last["close"] > flag_high:
            pts = int(round(11 * mult))
            result["long_boost"] += pts
            result["long_tags"].append(f"{tf_label}-BullFlag")

        if pole_move <= -0.025 and flag_span <= abs(pole_move) * 0.65 and c_last["close"] < flag_low:
            pts = int(round(11 * mult))
            result["short_boost"] += pts
            result["short_tags"].append(f"{tf_label}-BearFlag")

    # 8. Double Bottom ("W") / Double Top ("M") Neckline Break on 1H
    if tf_label == "1H" and len(df) >= 35:
        win = df.iloc[-32:-1].reset_index(drop=True)
        mid_idx = len(win) // 2
        left_low = float(win["low"].iloc[:mid_idx].min())
        right_low = float(win["low"].iloc[mid_idx:-2].min())
        neckline_high = float(win["high"].iloc[4:-2].max())

        if (
            abs(left_low - right_low) / max(left_low, 1e-9) <= 0.009
            and (neckline_high - left_low) / max(left_low, 1e-9) >= 0.015
            and c_last["close"] > neckline_high
        ):
            result["long_boost"] += 12
            result["long_tags"].append("1H-DoubleBottom")

        left_high = float(win["high"].iloc[:mid_idx].max())
        right_high = float(win["high"].iloc[mid_idx:-2].max())
        neckline_low = float(win["low"].iloc[4:-2].min())

        if (
            abs(left_high - right_high) / max(left_high, 1e-9) <= 0.009
            and (left_high - neckline_low) / max(neckline_low, 1e-9) >= 0.015
            and c_last["close"] < neckline_low
        ):
            result["short_boost"] += 12
            result["short_tags"].append("1H-DoubleTop")

    return result
# ==============================================================================
# ENGINE.PY — PART 3A OF 4
# BTC 4H/1D REGIME GUARD & 7-DAY RANGE FILTER
# ==============================================================================


def get_btc_swing_regime() -> dict:
    """
    Evaluate Bitcoin on 1H, 4H, and 1D so altcoin swing trades stay aligned
    with macro momentum and avoid dead sideways chop.
    """
    df_1h = compute_indicators(fetch_klines("BTCUSDT", "1h", 120))
    df_4h = compute_indicators(fetch_klines("BTCUSDT", "4h", 120))
    df_1d = compute_indicators(fetch_klines("BTCUSDT", "1d", 100))

    if df_1h.empty or df_4h.empty or df_1d.empty:
        return {
            "bias": "NEUTRAL",
            "adx_4h": 0.0,
            "allow_long": True,
            "allow_short": True,
            "summary": "BTC Data Unavailable",
        }

    c1h = df_1h.iloc[-2]
    c4h = df_4h.iloc[-2]
    c1d = df_1d.iloc[-2]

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
    """
    Prevent buying at the extreme top (>94%) of a 7-day range or shorting
    at the extreme bottom (<6%) unless it is an explicit BREAK-RETEST or SQUEEZE.
    """
    if len(df_1h) < 168:
        return True, "OK"

    week_slice = df_1h.iloc[-168:]
    wk_high = float(week_slice["high"].max())
    wk_low = float(week_slice["low"].min())
    curr_price = float(df_1h["close"].iloc[-1])

    span = max(wk_high - wk_low, 1e-9)
    pos_pct = ((curr_price - wk_low) / span) * 100.0

    is_breakout_style = setup_type in ("BREAK-RETEST", "SQUEEZE")
    max_long_pos = 94.0 if is_breakout_style else 86.0
    min_short_pos = 6.0 if is_breakout_style else 14.0

    if side == "LONG" and pos_pct > max_long_pos:
        return False, f"Near 7D High ({pos_pct:.0f}%)"
    if side == "SHORT" and pos_pct < min_short_pos:
        return False, f"Near 7D Low ({pos_pct:.0f}%)"

    return True, f"7D Pos {pos_pct:.0f}%"
# ==============================================================================
# ENGINE.PY — PART 3B OF 4
# 5 BIG-MOVE SETUP DETECTORS (PULLBACK, BREAK-RETEST, SQUEEZE, SWEEP, REVERSAL)
# ==============================================================================


def detect_big_move_setup(
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    swings_4h: dict,
) -> dict | None:
    """Evaluate all 5 high-impact 1H-4H price action setups and return the best match."""
    if len(df_1h) < 60 or len(df_4h) < 60 or len(df_1d) < 60:
        return None

    c1 = df_1h.iloc[-2]
    p1 = df_1h.iloc[-3]
    live = df_1h.iloc[-1]
    c4 = df_4h.iloc[-2]
    cd = df_1d.iloc[-2]

    price = float(live["close"])
    ema21_1h = float(c1["ema21"])
    ema50_1h = float(c1["ema50"])
    rsi_1h = float(c1["rsi"])
    rvol_1h = float(c1["rvol"])
    taker_1h = float(c1["taker_ratio"])

    trend_1h_bull = float(c1["close"]) > ema21_1h and ema21_1h > ema50_1h
    trend_1h_bear = float(c1["close"]) < ema21_1h and ema21_1h < ema50_1h
    trend_4h_bull = float(c4["close"]) > float(c4["ema21"]) and float(c4["ema21"]) > float(c4["ema50"])
    trend_4h_bear = float(c4["close"]) < float(c4["ema21"]) and float(c4["ema21"]) < float(c4["ema50"])
    trend_1d_bull = float(cd["close"]) > float(cd["ema21"])
    trend_1d_bear = float(cd["close"]) < float(cd["ema21"])

    dist_ema21_pct = abs(price - ema21_1h) / max(ema21_1h, 1e-9) * 100.0
    sh_4h = swings_4h.get("swing_high", np.nan)
    sl_4h = swings_4h.get("swing_low", np.nan)
    candidates = []

    # 1. TREND PULLBACK (1H + 4H + 1D Aligned)
    if trend_1h_bull and trend_4h_bull and trend_1d_bull:
        tapped = float(c1["low"]) <= ema21_1h * 1.006 or dist_ema21_pct <= 1.50
        if tapped and float(c1["close"]) > ema21_1h and 42.0 <= rsi_1h <= 66.0 and rvol_1h >= 0.85:
            score = 72 + (6 if taker_1h >= 0.52 else 0) + (5 if rvol_1h >= 1.15 else 0)
            candidates.append({
                "side": "LONG",
                "setup": "PULLBACK",
                "base_score": score,
                "reason": f"1H+4H+1D Bull Pullback to 1H EMA21 ({dist_ema21_pct:.2f}%)",
            })

    if trend_1h_bear and trend_4h_bear and trend_1d_bear:
        tapped = float(c1["high"]) >= ema21_1h * 0.994 or dist_ema21_pct <= 1.50
        if tapped and float(c1["close"]) < ema21_1h and 34.0 <= rsi_1h <= 58.0 and rvol_1h >= 0.85:
            score = 72 + (6 if taker_1h <= 0.48 else 0) + (5 if rvol_1h >= 1.15 else 0)
            candidates.append({
                "side": "SHORT",
                "setup": "PULLBACK",
                "base_score": score,
                "reason": f"1H+4H+1D Bear Bounce to 1H EMA21 ({dist_ema21_pct:.2f}%)",
            })

    # 2. BREAK & RETEST (Throwback / Breakdown Retest)
    if not np.isnan(sh_4h) and trend_4h_bull:
        broke = float(p1["close"]) > sh_4h or float(df_1h["close"].iloc[-4]) > sh_4h
        retest = abs(float(c1["low"]) - sh_4h) / sh_4h <= 0.0085 and float(c1["close"]) > sh_4h
        if broke and retest and rvol_1h >= 1.05:
            candidates.append({
                "side": "LONG",
                "setup": "BREAK-RETEST",
                "base_score": 76,
                "reason": f"4H Resistance Break & Throwback at {sh_4h:.4f}",
            })

    if not np.isnan(sl_4h) and trend_4h_bear:
        broke = float(p1["close"]) < sl_4h or float(df_1h["close"].iloc[-4]) < sl_4h
        retest = abs(float(c1["high"]) - sl_4h) / sl_4h <= 0.0085 and float(c1["close"]) < sl_4h
        if broke and retest and rvol_1h >= 1.05:
            candidates.append({
                "side": "SHORT",
                "setup": "BREAK-RETEST",
                "base_score": 76,
                "reason": f"4H Support Breakdown & Retest at {sl_4h:.4f}",
            })

    # 3. VOLATILITY SQUEEZE EXPANSION
    was_sqz = bool(df_1h["squeeze_on"].iloc[-5:-2].any())
    if was_sqz and rvol_1h >= 1.35:
        if trend_4h_bull and float(c1["close"]) > float(c1["bb_upper"]) and taker_1h >= 0.53:
            candidates.append({
                "side": "LONG",
                "setup": "SQUEEZE",
                "base_score": 78,
                "reason": f"1H Volatility Squeeze Breakout Up ({rvol_1h:.2f}x RVOL)",
            })
        if trend_4h_bear and float(c1["close"]) < float(c1["bb_lower"]) and taker_1h <= 0.47:
            candidates.append({
                "side": "SHORT",
                "setup": "SQUEEZE",
                "base_score": 78,
                "reason": f"1H Volatility Squeeze Breakdown ({rvol_1h:.2f}x RVOL)",
            })

    # 4. LIQUIDITY SWEEP REVERSAL
    if not np.isnan(sl_4h) and float(c1["low"]) < sl_4h * 0.997 and float(c1["close"]) > sl_4h:
        if rvol_1h >= 1.25 and rsi_1h <= 46.0:
            candidates.append({
                "side": "LONG",
                "setup": "LIQ-SWEEP",
                "base_score": 75,
                "reason": f"Liquidity Sweep Below 4H Low ({sl_4h:.4f}) & Reclaim",
            })

    if not np.isnan(sh_4h) and float(c1["high"]) > sh_4h * 1.003 and float(c1["close"]) < sh_4h:
        if rvol_1h >= 1.25 and rsi_1h >= 54.0:
            candidates.append({
                "side": "SHORT",
                "setup": "LIQ-SWEEP",
                "base_score": 75,
                "reason": f"Liquidity Sweep Above 4H High ({sh_4h:.4f}) & Reject",
            })

    # 5. TREND REVERSAL (EMA21/50 Cross + Volume Surge)
    cross_up = float(p1["ema21"]) <= float(p1["ema50"]) and ema21_1h > ema50_1h
    cross_dn = float(p1["ema21"]) >= float(p1["ema50"]) and ema21_1h < ema50_1h

    if cross_up and float(c1["close"]) > ema21_1h and rvol_1h >= 1.30 and taker_1h >= 0.53:
        candidates.append({
            "side": "LONG",
            "setup": "REVERSAL",
            "base_score": 74,
            "reason": f"1H Bullish Reversal (EMA21/50 Cross + {rvol_1h:.2f}x RVOL)",
        })

    if cross_dn and float(c1["close"]) < ema21_1h and rvol_1h >= 1.30 and taker_1h <= 0.47:
        candidates.append({
            "side": "SHORT",
            "setup": "REVERSAL",
            "base_score": 74,
            "reason": f"1H Bearish Reversal (EMA21/50 Cross + {rvol_1h:.2f}x RVOL)",
        })

    if not candidates:
        return None

    candidates.sort(key=lambda x: x["base_score"], reverse=True)
    return candidates[0]
# ==============================================================================
# ENGINE.PY — PART 4 OF 4
# STRUCTURAL SL/TP (20X ISOLATED), PATTERN BOOSTING & PARALLEL MULTI-COIN SCANNER
# ==============================================================================


def calculate_swing_levels(
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    side: str,
    setup_type: str,
    leverage: int = 20,
    margin_usd: float = 20.0,
) -> dict | None:
    """
    Compute structural Stop-Loss and single 100% Take-Profit target bounded by
    20x isolated liquidation safety (1.15% - 2.20% SL, 1.80% - 4.50% TP).
    """
    price = float(df_1h["close"].iloc[-1])
    atr_1h = float(df_1h["atr"].iloc[-2])
    atr_4h = float(df_4h["atr"].iloc[-2])

    # Dynamic liquidation cap: keep max SL at least 2.2% away from isolated liq
    liq_dist_pct = (100.0 / max(leverage, 1)) * 0.90
    hard_max_sl = min(MAX_SL_PCT, max(1.0, liq_dist_pct - 2.20))

    recent_low = float(df_1h["low"].iloc[-8:-1].min())
    recent_high = float(df_1h["high"].iloc[-8:-1].max())

    if side == "LONG":
        raw_sl = min(recent_low - 0.35 * atr_1h, price - 1.35 * atr_1h)
        sl_pct = ((price - raw_sl) / price) * 100.0
        sl_pct = max(MIN_SL_PCT, min(hard_max_sl, sl_pct))
        sl_price = price * (1.0 - sl_pct / 100.0)

        # Target 1.7x - 2.1x R:R scaled by 4H ATR, capped at 4.50%
        rr_mult = 1.95 if setup_type in ("BREAK-RETEST", "SQUEEZE") else 1.75
        atr_target_pct = ((1.45 * atr_4h) / price) * 100.0
        tp_pct = max(MIN_TP_PCT, sl_pct * rr_mult, atr_target_pct)
        tp_pct = min(MAX_TP_PCT, tp_pct)
        tp_price = price * (1.0 + tp_pct / 100.0)
    else:
        raw_sl = max(recent_high + 0.35 * atr_1h, price + 1.35 * atr_1h)
        sl_pct = ((raw_sl - price) / price) * 100.0
        sl_pct = max(MIN_SL_PCT, min(hard_max_sl, sl_pct))
        sl_price = price * (1.0 + sl_pct / 100.0)

        rr_mult = 1.95 if setup_type in ("BREAK-RETEST", "SQUEEZE") else 1.75
        atr_target_pct = ((1.45 * atr_4h) / price) * 100.0
        tp_pct = max(MIN_TP_PCT, sl_pct * rr_mult, atr_target_pct)
        tp_pct = min(MAX_TP_PCT, tp_pct)
        tp_price = price * (1.0 - tp_pct / 100.0)

    rr_ratio = tp_pct / max(sl_pct, 1e-9)
    if rr_ratio < MIN_RR_RATIO:
        return None

    notional = margin_usd * leverage
    est_profit_usd = notional * (tp_pct / 100.0)
    est_loss_usd = notional * (sl_pct / 100.0)

    # Estimate hold time based on 1H ATR velocity
    atr_1h_pct = max((atr_1h / price) * 100.0, 0.35)
    est_hours = max(2, min(18, int(round((tp_pct / atr_1h_pct) * 1.4))))

    return {
        "entry": price,
        "sl": sl_price,
        "tp": tp_price,
        "sl_pct": round(sl_pct, 2),
        "tp_pct": round(tp_pct, 2),
        "rr": round(rr_ratio, 2),
        "est_profit_usd": round(est_profit_usd, 2),
        "est_loss_usd": round(est_loss_usd, 2),
        "est_hours": f"~{est_hours}h–{est_hours + 3}h",
    }


def scan_single_coin(
    symbol: str,
    btc_regime: dict,
    leverage: int = 20,
    margin_usd: float = 20.0,
    min_score: int = 75,
) -> dict:
    """Analyze one coin across 1H, 4H, and 1D and return a structured status/signal dict."""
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

    price = float(df_1h["close"].iloc[-1])
    rvol_1h = round(float(df_1h["rvol"].iloc[-2]), 2)
    base_row["price"] = price
    base_row["rvol"] = rvol_1h

    swings_4h = find_swing_levels(df_4h, lookback=48, order=3)
    setup = detect_big_move_setup(df_1h, df_4h, df_1d, swings_4h)

    if setup is None:
        base_row["note"] = "Waiting for 1H-4H setup trigger"
        return base_row

    side = setup["side"]
    setup_type = setup["setup"]

    # BTC Regime Filter (allow REVERSAL/LIQ-SWEEP only if high conviction)
    if side == "LONG" and not btc_regime.get("allow_long", True) and setup_type not in ("REVERSAL", "LIQ-SWEEP"):
        base_row["note"] = f"Blocked by {btc_regime.get('summary', 'BTC Bear')}"
        return base_row
    if side == "SHORT" and not btc_regime.get("allow_short", True) and setup_type not in ("REVERSAL", "LIQ-SWEEP"):
        base_row["note"] = f"Blocked by {btc_regime.get('summary', 'BTC Bull')}"
        return base_row

    # 7-Day Range Extremes Guard
    ok_range, range_note = check_7d_range_guard(df_1h, side, setup_type)
    if not ok_range:
        base_row["note"] = f"Blocked: {range_note}"
        return base_row

    # 1H & 4H Candlestick / Chart Pattern Score Boost (Non-Blocking)
    pat_1h = detect_swing_patterns(df_1h, "1H")
    pat_4h = detect_swing_patterns(df_4h, "4H")

    if side == "LONG":
        pat_boost = pat_1h["long_boost"] + pat_4h["long_boost"]
        pat_tags = pat_4h["long_tags"] + pat_1h["long_tags"]
    else:
        pat_boost = pat_1h["short_boost"] + pat_4h["short_boost"]
        pat_tags = pat_4h["short_tags"] + pat_1h["short_tags"]

    # Open Interest & Funding Confirmation
    deriv = fetch_funding_and_oi(symbol)
    oi_delta = deriv["oi_delta_pct"]
    funding = deriv["funding_rate"]
    oi_boost = 4 if oi_delta > 0.35 else (2 if oi_delta > 0.0 else 0)
    fund_boost = 2 if (side == "LONG" and funding < 0.03) or (side == "SHORT" and funding > -0.03) else 0

    total_score = min(100, setup["base_score"] + min(pat_boost, 18) + oi_boost + fund_boost)

    if total_score < min_score:
        base_row["note"] = f"{setup_type} ({side}) score {total_score} < {min_score}"
        return base_row

    levels = calculate_swing_levels(df_1h, df_4h, side, setup_type, leverage, margin_usd)
    if levels is None:
        base_row["note"] = f"{setup_type} ({side}) R:R below {MIN_RR_RATIO}x"
        return base_row

    pattern_str = ", ".join(pat_tags) if pat_tags else "Trend/Vol Core"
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
        "patterns": pattern_str,
        "rvol": rvol_1h,
        "oi_delta": round(oi_delta, 2),
        "note": f"{setup['reason']} | {range_note}",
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
                sym = futures[fut]
                results.append({
                    "symbol": sym,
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
