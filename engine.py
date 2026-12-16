import time
import requests
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

# ==========================================================
# 1. CORE CONFIGURATION (6 COINS | 30X ISOLATED | $20 MARGIN)
# ==========================================================
SYMBOLS = (
    "SOLUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "SUIUSDT",
    "BNBUSDT",
    "ZECUSDT",
)

BTC_SYMBOL = "BTCUSDT"
DEFAULT_MARGIN = 20.0
DEFAULT_LEVERAGE = 30

# 30x Isolated Safety Bounds (~3.33% liquidation distance)
MIN_SL_PCT = 0.0085   # 0.85% minimum floor to survive routine wick noise
MAX_SL_PCT = 0.0160   # 1.60% hard cap (~48% ROE max loss, safe from liquidation)
MIN_RR_RATIO = 1.50   # Minimum Reward-to-Risk ratio required after all resistance checks

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (ProSixCoinBot/5.5)"})

BINANCE_HOSTS = (
    "https://" + "fapi" + ".binance.com",
    "https://" + "fapi1" + ".binance.com",
    "https://" + "fapi2" + ".binance.com",
    "https://" + "fapi3" + ".binance.com",
)
BYBIT_BASE = "https://" + "api" + ".bybit.com"
MEXC_BASE = "https://" + "contract" + ".mexc.com"

# ==========================================================
# 2. 3-EXCHANGE FUTURES DATA FETCHER (BINANCE -> BYBIT -> MEXC)
# ==========================================================
def _to_mexc_symbol(symbol: str) -> str:
    return symbol.replace("USDT", "_USDT")

def _get_binance_json(endpoint: str, params: dict, timeout: float = 2.5):
    for host in BINANCE_HOSTS:
        try:
            resp = SESSION.get(f"{host}{endpoint}", params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            continue
    return None

def _get_bybit_json(endpoint: str, params: dict, timeout: float = 3.0):
    try:
        resp = SESSION.get(f"{BYBIT_BASE}{endpoint}", params=params, timeout=timeout)
        if resp.status_code == 200:
            payload = resp.json()
            if payload.get("retCode") == 0:
                return payload.get("result", {})
    except Exception:
        pass
    return None

def _get_mexc_json(endpoint: str, params: dict = None, timeout: float = 3.5):
    try:
        resp = SESSION.get(f"{MEXC_BASE}{endpoint}", params=params, timeout=timeout)
        if resp.status_code == 200:
            payload = resp.json()
            if payload.get("success") is True and "data" in payload:
                return payload.get("data")
    except Exception:
        pass
    return None

def fetch_klines(symbol: str, interval: str, limit: int = 120) -> pd.DataFrame:
    for _ in range(2):
        # 1. Primary: Binance Futures Mirrors
        data = _get_binance_json("/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": limit})
        if data and isinstance(data, list) and len(data) >= 30:
            cols = (
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_vol", "trades", "taker_buy_base",
                "taker_buy_quote", "ignore"
            )
            df = pd.DataFrame(data, columns=cols)
            for c in ("open", "high", "low", "close", "volume", "quote_vol", "taker_buy_base"):
                df[c] = df[c].astype(float)
            df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
            return df

        # 2. Secondary: Bybit V5 Linear Perpetuals
        bybit_map = {"5m": "5", "15m": "15", "1h": "60", "4h": "240"}
        res = _get_bybit_json(
            "/v5/market/kline",
            {"category": "linear", "symbol": symbol, "interval": bybit_map.get(interval, "5"), "limit": limit},
        )
        rows = res.get("list", ()) if res else ()
        if rows and len(rows) >= 30:
            rows = list(reversed(rows))
            df = pd.DataFrame(rows, columns=("open_time", "open", "high", "low", "close", "volume", "quote_vol"))
            for c in ("open", "high", "low", "close", "volume", "quote_vol"):
                df[c] = df[c].astype(float)
            df["open_time"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms")
            bar_range = (df["high"] - df["low"]).replace(0, np.nan)
            buy_share = ((df["close"] - df["low"]) / bar_range).clip(0.15, 0.85).fillna(0.5)
            df["taker_buy_base"] = df["volume"] * buy_share
            return df

        # 3. Tertiary: MEXC Futures Perpetuals
        mexc_map = {"5m": "Min5", "15m": "Min15", "1h": "Min60", "4h": "Hour4"}
        sec_map = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400}
        mexc_sym = _to_mexc_symbol(symbol)
        now_sec = int(time.time())
        start_sec = now_sec - (limit * sec_map.get(interval, 300))
        m_data = _get_mexc_json(
            f"/api/v1/contract/kline/{mexc_sym}",
            {"interval": mexc_map.get(interval, "Min5"), "start": start_sec, "end": now_sec},
        )
        if m_data and isinstance(m_data, dict) and len(m_data.get("close", ())) >= 30:
            df = pd.DataFrame({
                "open_time": pd.to_datetime(m_data.get("time"), unit="s"),
                "open": pd.Series(m_data.get("open"), dtype=float),
                "high": pd.Series(m_data.get("high"), dtype=float),
                "low": pd.Series(m_data.get("low"), dtype=float),
                "close": pd.Series(m_data.get("close"), dtype=float),
                "volume": pd.Series(m_data.get("vol"), dtype=float),
                "quote_vol": pd.Series(m_data.get("amount", m_data.get("vol")), dtype=float),
            })
            bar_range = (df["high"] - df["low"]).replace(0, np.nan)
            buy_share = ((df["close"] - df["low"]) / bar_range).clip(0.15, 0.85).fillna(0.5)
            df["taker_buy_base"] = df["volume"] * buy_share
            return df

        time.sleep(0.35)

    return pd.DataFrame()
def fetch_oi_delta(symbol: str) -> float:
    data = _get_binance_json("/futures/data/openInterestHist", {"symbol": symbol, "period": "5m", "limit": 4})
    if data and isinstance(data, list) and len(data) >= 2:
        try:
            old_oi = float(data[0].get("sumOpenInterest", 0))
            new_oi = float(data[-1].get("sumOpenInterest", 0))
            return ((new_oi - old_oi) / old_oi) * 100.0 if old_oi > 0 else 0.0
        except Exception:
            pass

    res = _get_bybit_json("/v5/market/open-interest", {"category": "linear", "symbol": symbol, "intervalTime": "5min", "limit": 4})
    rows = res.get("list", ()) if res else ()
    if len(rows) >= 2:
        try:
            new_oi = float(rows[0].get("openInterest", 0))
            old_oi = float(rows[-1].get("openInterest", 0))
            return ((new_oi - old_oi) / old_oi) * 100.0 if old_oi > 0 else 0.0
        except Exception:
            pass
    return 0.0

def fetch_funding_rate(symbol: str) -> float:
    data = _get_binance_json("/fapi/v1/premiumIndex", {"symbol": symbol})
    if data and "lastFundingRate" in data:
        try:
            return float(data.get("lastFundingRate", 0)) * 100.0
        except Exception:
            pass

    res = _get_bybit_json("/v5/market/tickers", {"category": "linear", "symbol": symbol})
    rows = res.get("list", ()) if res else ()
    if rows and "fundingRate" in rows[0]:
        try:
            return float(rows[0].get("fundingRate", 0)) * 100.0
        except Exception:
            pass

    m_data = _get_mexc_json(f"/api/v1/contract/funding_rate/{_to_mexc_symbol(symbol)}")
    if m_data and "fundingRate" in m_data:
        try:
            return float(m_data.get("fundingRate", 0)) * 100.0
        except Exception:
            pass
    return 0.0

def fetch_top_trader_ratio(symbol: str) -> float:
    data = _get_binance_json("/futures/data/topLongShortPositionRatio", {"symbol": symbol, "period": "5m", "limit": 1})
    if data and isinstance(data, list) and len(data) > 0:
        try:
            return float(data[0].get("longShortRatio", 1.0))
        except Exception:
            pass

    res = _get_bybit_json("/v5/market/account-ratio", {"category": "linear", "symbol": symbol, "period": "5min", "limit": 1})
    rows = res.get("list", ()) if res else ()
    if rows:
        try:
            buy_r = float(rows[0].get("buyRatio", 0.5))
            sell_r = float(rows[0].get("sellRatio", 0.5))
            return (buy_r / sell_r) if sell_r > 0 else 1.0
        except Exception:
            pass
    return 1.0

def _parse_book_levels(bids: list, asks: list) -> dict:
    top_bid = bids[0]
    top_ask = asks[0]
    best_bid = float(top_bid[0])
    best_ask = float(top_ask[0])
    mid = (best_bid + best_ask) / 2.0
    spread_pct = ((best_ask - best_bid) / mid) * 100.0 if mid > 0 else 999.0
    bid_vol = sum(float(lvl[0]) * float(lvl[1]) for lvl in bids)
    ask_vol = sum(float(lvl[0]) * float(lvl[1]) for lvl in asks)
    return {"spread_pct": spread_pct, "bid_ask_ratio": (bid_vol / ask_vol) if ask_vol > 0 else 1.0}

def fetch_orderbook_metrics(symbol: str) -> dict:
    data = _get_binance_json("/fapi/v1/depth", {"symbol": symbol, "limit": 10})
    if data and data.get("bids") and data.get("asks"):
        try:
            return _parse_book_levels(data.get("bids"), data.get("asks"))
        except Exception:
            pass

    res = _get_bybit_json("/v5/market/orderbook", {"category": "linear", "symbol": symbol, "limit": 10})
    if res and res.get("b") and res.get("a"):
        try:
            return _parse_book_levels(res.get("b"), res.get("a"))
        except Exception:
            pass

    m_data = _get_mexc_json(f"/api/v1/contract/depth/{_to_mexc_symbol(symbol)}", {"limit": 10})
    if m_data and m_data.get("bids") and m_data.get("asks"):
        try:
            return _parse_book_levels(m_data.get("bids"), m_data.get("asks"))
        except Exception:
            pass

    return {"spread_pct": 999.0, "bid_ask_ratio": 1.0}

def fetch_coin_bundle(symbol: str) -> dict:
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_5m = pool.submit(fetch_klines, symbol, "5m", 120)
        f_15m = pool.submit(fetch_klines, symbol, "15m", 120)
        f_1h = pool.submit(fetch_klines, symbol, "1h", 120)
        f_4h = pool.submit(fetch_klines, symbol, "4h", 60)
        f_oi = pool.submit(fetch_oi_delta, symbol)
        f_fund = pool.submit(fetch_funding_rate, symbol)
        f_top = pool.submit(fetch_top_trader_ratio, symbol)
        f_book = pool.submit(fetch_orderbook_metrics, symbol)

        return {
            "symbol": symbol,
            "df_5m": f_5m.result(),
            "df_15m": f_15m.result(),
            "df_1h": f_1h.result(),
            "df_4h": f_4h.result(),
            "oi_delta_pct": f_oi.result(),
            "funding_pct": f_fund.result(),
            "top_ls_ratio": f_top.result(),
            "orderbook": f_book.result(),
        }
# ==========================================================
# 3. TECHNICAL INDICATORS & 4 FAST SCALP CANDLE PATTERNS
# ==========================================================
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or len(df) < 30:
        return df

    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["ema_9"] = close.ewm(span=9, adjust=False).mean()
    df["ema_21"] = close.ewm(span=21, adjust=False).mean()
    df["ema_50"] = close.ewm(span=50, adjust=False).mean()
    df["ema_99"] = close.ewm(span=99, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    prev_close = close.shift(1)
    tr = pd.concat(
        (high - low, (high - prev_close).abs(), (low - prev_close).abs()),
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["atr_pct"] = df["atr"] / close

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr_safe = df["atr"].replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    vol_ma = df["volume"].rolling(20).mean().replace(0, np.nan)
    df["rvol"] = (df["volume"] / vol_ma).fillna(1.0)
    df["taker_buy_ratio"] = (df["taker_buy_base"] / df["volume"].replace(0, np.nan)).fillna(0.5)

    typical_price = (high + low + close) / 3.0
    pv = (typical_price * df["volume"]).rolling(48, min_periods=10).sum()
    vol_sum = df["volume"].rolling(48, min_periods=10).sum().replace(0, np.nan)
    df["vwap"] = (pv / vol_sum).fillna(close)

    return df

def detect_scalp_patterns(df: pd.DataFrame, direction: str) -> list:
    """
    Detects 4 fast scalping price-action triggers on closed candles:
    1. Hammer / Shooting Star
    2. Bullish / Bearish Engulfing
    3. Morning Star / Evening Star
    4. Bullish / Bearish Flag Breakout
    """
    if df.empty or len(df) < 12:
        return []

    patterns = []
    b1 = df.iloc[-2]  # Latest closed candle
    b2 = df.iloc[-3]  # Previous closed candle
    b3 = df.iloc[-4]  # 2 candles ago

    o1, h1, l1, c1 = float(b1["open"]), float(b1["high"]), float(b1["low"]), float(b1["close"])
    o2, h2, l2, c2 = float(b2["open"]), float(b2["high"]), float(b2["low"]), float(b2["close"])
    o3, h3, l3, c3 = float(b3["open"]), float(b3["high"]), float(b3["low"]), float(b3["close"])

    rng1 = max(h1 - l1, 1e-9)
    body1 = abs(c1 - o1)
    upper_wick1 = h1 - max(o1, c1)
    lower_wick1 = min(o1, c1) - l1

    rng2 = max(h2 - l2, 1e-9)
    body2 = abs(c2 - o2)

    rng3 = max(h3 - l3, 1e-9)
    body3 = abs(c3 - o3)

    if direction == "LONG":
        # 1. Hammer (long lower wick >= 2x body, tiny upper wick, closes in upper 40% of bar)
        if (
            body1 > 0
            and lower_wick1 >= 2.0 * body1
            and upper_wick1 <= 0.35 * rng1
            and (c1 - l1) / rng1 >= 0.60
        ):
            patterns.append("Hammer")

        # 2. Bullish Engulfing (red bar followed by strong green bar swallowing prior body)
        if (
            c2 < o2
            and c1 > o1
            and c1 >= o2
            and o1 <= c2
            and body1 > body2 * 1.05
        ):
            patterns.append("Bullish Engulfing")

        # 3. Morning Star (big red bar -> small indecision bar -> green bar closing above bar 3 midpoint)
        mid3 = (o3 + c3) / 2.0
        if (
            c3 < o3
            and body3 >= 0.45 * rng3
            and body2 <= 0.40 * rng2
            and c1 > o1
            and body1 >= 0.45 * rng1
            and c1 > mid3
        ):
            patterns.append("Morning Star")

        # 4. Bullish Flag Breakout (strong impulse pole -> 3-4 bar tight pullback -> breakout above flag high)
        pole = df.iloc[-8:-5]
        flag = df.iloc[-5:-2]
        pole_gain = (float(pole["close"].iloc[-1]) - float(pole["open"].iloc[0])) / float(pole["open"].iloc[0])
        flag_high = float(flag["high"].max())
        flag_low = float(flag["low"].min())
        pole_low = float(pole["low"].min())
        if (
            pole_gain >= 0.0055
            and flag_low > pole_low + (float(pole["high"].max()) - pole_low) * 0.45
            and c1 > o1
            and c1 > flag_high
        ):
            patterns.append("Bullish Flag")

    else:
        # 1. Shooting Star (long upper wick >= 2x body, tiny lower wick, closes in lower 40% of bar)
        if (
            body1 > 0
            and upper_wick1 >= 2.0 * body1
            and lower_wick1 <= 0.35 * rng1
            and (h1 - c1) / rng1 >= 0.60
        ):
            patterns.append("Shooting Star")

        # 2. Bearish Engulfing (green bar followed by strong red bar swallowing prior body)
        if (
            c2 > o2
            and c1 < o1
            and o1 >= c2
            and c1 <= o2
            and body1 > body2 * 1.05
        ):
            patterns.append("Bearish Engulfing")

        # 3. Evening Star (big green bar -> small indecision bar -> red bar closing below bar 3 midpoint)
        mid3 = (o3 + c3) / 2.0
        if (
            c3 > o3
            and body3 >= 0.45 * rng3
            and body2 <= 0.40 * rng2
            and c1 < o1
            and body1 >= 0.45 * rng1
            and c1 < mid3
        ):
            patterns.append("Evening Star")

        # 4. Bearish Flag Breakout (sharp drop pole -> 3-4 bar tight bounce -> breakdown below flag low)
        pole = df.iloc[-8:-5]
        flag = df.iloc[-5:-2]
        pole_drop = (float(pole["open"].iloc[0]) - float(pole["close"].iloc[-1])) / float(pole["open"].iloc[0])
        flag_high = float(flag["high"].max())
        flag_low = float(flag["low"].min())
        pole_high = float(pole["high"].max())
        if (
            pole_drop >= 0.0055
            and flag_high < pole_high - (pole_high - float(pole["low"].min())) * 0.45
            and c1 < o1
            and c1 < flag_low
        ):
            patterns.append("Bearish Flag")

    return patterns

def check_btc_regime() -> dict:
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_5m = pool.submit(fetch_klines, BTC_SYMBOL, "5m", 80)
        f_15m = pool.submit(fetch_klines, BTC_SYMBOL, "15m", 80)
        df_5m = add_indicators(f_5m.result())
        df_15m = add_indicators(f_15m.result())

    if df_5m.empty or df_15m.empty:
        return {"safe": False, "reason": "BTC data unavailable", "btc_price": 0.0, "btc_adx": 0.0}

    last_5m = df_5m.iloc[-2]
    last_15m = df_15m.iloc[-2]
    btc_price = float(df_5m.iloc[-1]["close"])
    btc_adx = float(last_15m["adx"])
    candle_move_pct = abs(float(last_5m["close"]) - float(last_5m["open"])) / float(last_5m["open"])

    if btc_adx < 19.0 and float(last_5m["adx"]) < 20.0:
        return {
            "safe": False,
            "reason": f"BTC Dead Chop (15m ADX {btc_adx:.1f} < 19)",
            "btc_price": btc_price,
            "btc_adx": btc_adx,
        }

    if candle_move_pct > 0.0135:
        return {
            "safe": False,
            "reason": f"BTC Shock Candle ({candle_move_pct*100:.2f}% in 5m)",
            "btc_price": btc_price,
            "btc_adx": btc_adx,
        }

    return {
        "safe": True,
        "reason": f"BTC Active (15m ADX {btc_adx:.1f})",
        "btc_price": btc_price,
        "btc_adx": btc_adx,
    }
# ==========================================================
# 4. 8-LAYER EVALUATOR (TREND + VOLUME + CANDLE TRIGGERS)
# ==========================================================
def evaluate_coin(bundle: dict, margin: float = DEFAULT_MARGIN, leverage: int = DEFAULT_LEVERAGE) -> dict:
    symbol = bundle["symbol"]
    df_5m = add_indicators(bundle["df_5m"])
    df_15m = add_indicators(bundle["df_15m"])
    df_1h = add_indicators(bundle["df_1h"])
    df_4h = add_indicators(bundle["df_4h"])

    if df_5m.empty or df_15m.empty or df_1h.empty or df_4h.empty:
        return {"symbol": symbol, "passed": False, "reason": "Incomplete kline data", "score": 0.0, "pattern": "—"}

    c5 = df_5m.iloc[-2]
    live_price = float(df_5m.iloc[-1]["close"])
    c15 = df_15m.iloc[-2]
    c1h = df_1h.iloc[-2]
    c4h = df_4h.iloc[-2]

    oi_delta = bundle["oi_delta_pct"]
    funding = bundle["funding_pct"]
    top_ls = bundle["top_ls_ratio"]
    spread_pct = bundle["orderbook"]["spread_pct"]
    book_ratio = bundle["orderbook"]["bid_ask_ratio"]

    # Layer 1: Spread Guard
    max_spread = 0.08 if symbol == "ZECUSDT" else 0.05
    if spread_pct > max_spread:
        return {"symbol": symbol, "passed": False, "reason": f"Wide spread ({spread_pct:.3f}%)", "score": 0.0, "pattern": "—"}

    # Layer 2: 4-Timeframe Macro & Micro Alignment (5m + 15m + 1h + 4h)
    bull_5m = c5["ema_9"] > c5["ema_21"] and live_price > c5["vwap"]
    bear_5m = c5["ema_9"] < c5["ema_21"] and live_price < c5["vwap"]

    bull_15m = c15["ema_9"] > c15["ema_21"] and c15["close"] > c15["ema_50"]
    bear_15m = c15["ema_9"] < c15["ema_21"] and c15["close"] < c15["ema_50"]

    bull_1h = c1h["close"] > c1h["ema_21"] and c1h["close"] > c1h["ema_50"]
    bear_1h = c1h["close"] < c1h["ema_21"] and c1h["close"] < c1h["ema_50"]

    bull_4h = c4h["close"] > c4h["ema_21"]
    bear_4h = c4h["close"] < c4h["ema_21"]

    direction = None
    if bull_5m and bull_15m and bull_1h and bull_4h:
        direction = "LONG"
    elif bear_5m and bear_15m and bear_1h and bear_4h:
        direction = "SHORT"
    else:
        return {"symbol": symbol, "passed": False, "reason": "4-TF trend misaligned (5m/15m/1h/4h)", "score": 0.0, "pattern": "—"}

    # Layer 3: Anti-Top / Anti-Bottom Chasing (24-Hour Range Position)
    high_24h = float(df_1h["high"].iloc[-24:].max())
    low_24h = float(df_1h["low"].iloc[-24:].min())
    range_24h = high_24h - low_24h
    if range_24h > 0:
        pos_in_24h = (live_price - low_24h) / range_24h
        if direction == "LONG" and pos_in_24h > 0.80:
            return {"symbol": symbol, "passed": False, "reason": f"Chasing 24h top ({pos_in_24h*100:.0f}%)", "score": 0.0, "pattern": "—"}
        if direction == "SHORT" and pos_in_24h < 0.20:
            return {"symbol": symbol, "passed": False, "reason": f"Chasing 24h bottom ({pos_in_24h*100:.0f}%)", "score": 0.0, "pattern": "—"}

    # Layer 4: Pullback-Not-Spike Filter (EMA21 Stretch Cap)
    ema21_dist_pct = (live_price - float(c5["ema_21"])) / float(c5["ema_21"])
    if direction == "LONG" and ema21_dist_pct > 0.0065:
        return {"symbol": symbol, "passed": False, "reason": f"Overextended spike (+{ema21_dist_pct*100:.2f}%)", "score": 0.0, "pattern": "—"}
    if direction == "SHORT" and ema21_dist_pct < -0.0065:
        return {"symbol": symbol, "passed": False, "reason": f"Overextended drop ({ema21_dist_pct*100:.2f}%)", "score": 0.0, "pattern": "—"}

    # Layer 5: 4 Fast Scalping Candlestick Pattern Confirmation (5m + 15m)
    pats_5m = [f"5m {p}" for p in detect_scalp_patterns(df_5m, direction)]
    pats_15m = [f"15m {p}" for p in detect_scalp_patterns(df_15m, direction)]
    matched_patterns = pats_5m + pats_15m

    if not matched_patterns:
        return {
            "symbol": symbol,
            "passed": False,
            "direction": direction,
            "reason": "Waiting for candle trigger (Engulf/Hammer/Star/Flag)",
            "score": 0.0,
            "pattern": "None",
        }

    pattern_label = " + ".join(matched_patterns[:2])

    # Layer 6: Trend Strength, RVOL & Derivatives Flow
    adx_5m = float(c5["adx"])
    adx_15m = float(c15["adx"])
    rsi_5m = float(c5["rsi"])
    rvol = float(c5["rvol"])
    taker_buy_ratio = float(c5["taker_buy_ratio"])

    if adx_5m < 23.0 or adx_15m < 21.0:
        return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Weak trend ADX ({adx_5m:.1f}/{adx_15m:.1f})", "score": 0.0, "pattern": pattern_label}

    if rvol < 1.20:
        return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Low RVOL ({rvol:.2f}x)", "score": 0.0, "pattern": pattern_label}

    if direction == "LONG":
        if rsi_5m > 68.0:
            return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Overbought RSI ({rsi_5m:.1f})", "score": 0.0, "pattern": pattern_label}
        if taker_buy_ratio < 0.54:
            return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Weak taker buying ({taker_buy_ratio*100:.1f}%)", "score": 0.0, "pattern": pattern_label}
        if oi_delta < -0.10:
            return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"OI dropping ({oi_delta:.2f}%)", "score": 0.0, "pattern": pattern_label}
        if funding > 0.04:
            return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Overheated funding ({funding:.3f}%)", "score": 0.0, "pattern": pattern_label}
        if top_ls < 0.85:
            return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Top traders heavily short ({top_ls:.2f})", "score": 0.0, "pattern": pattern_label}
    else:
        if rsi_5m < 32.0:
            return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Oversold RSI ({rsi_5m:.1f})", "score": 0.0, "pattern": pattern_label}
        if taker_buy_ratio > 0.46:
            return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Weak taker selling ({(1-taker_buy_ratio)*100:.1f}%)", "score": 0.0, "pattern": pattern_label}
        if oi_delta < -0.10:
            return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"OI dropping ({oi_delta:.2f}%)", "score": 0.0, "pattern": pattern_label}
        if funding < -0.04:
            return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Extreme negative funding ({funding:.3f}%)", "score": 0.0, "pattern": pattern_label}
        if top_ls > 1.25:
            return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Top traders heavily long ({top_ls:.2f})", "score": 0.0, "pattern": pattern_label}

    # Layer 7: Dynamic SL/TP & MA99 / 1H Structural Wall Clearance
    atr_5m = float(c5["atr"])
    atr_15m = float(c15["atr"])

    momentum_factor = 1.0
    if adx_5m >= 32.0:
        momentum_factor += 0.22
    elif adx_5m >= 26.0:
        momentum_factor += 0.10

    if rvol >= 1.80:
        momentum_factor += 0.22
    elif rvol >= 1.45:
        momentum_factor += 0.10

    if oi_delta >= 0.35:
        momentum_factor += 0.14

    recent_15m_low = float(df_15m["low"].iloc[-6:-1].min())
    recent_15m_high = float(df_15m["high"].iloc[-6:-1].max())

    if direction == "LONG":
        struct_sl_dist = max(live_price - recent_15m_low, 0.0) + (0.35 * atr_5m)
        atr_sl_dist = 1.15 * atr_15m
        raw_sl_pct = max(struct_sl_dist, atr_sl_dist) / live_price
    else:
        struct_sl_dist = max(recent_15m_high - live_price, 0.0) + (0.35 * atr_5m)
        atr_sl_dist = 1.15 * atr_15m
        raw_sl_pct = max(struct_sl_dist, atr_sl_dist) / live_price

    if raw_sl_pct > MAX_SL_PCT:
        return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"SL too wide for 30x ({raw_sl_pct*100:.2f}%)", "score": 0.0, "pattern": pattern_label}

    sl_pct = max(raw_sl_pct, MIN_SL_PCT)
    base_rr = 1.55 * momentum_factor
    raw_tp_pct = min(sl_pct * base_rr, 0.032)

    ma99_15m = float(c15["ema_99"])
    ma99_1h = float(c1h["ema_99"])

    if direction == "LONG":
        major_res = float(df_1h["high"].iloc[-24:-1].max())
        ceilings = [major_res]
        if ma99_15m > live_price:
            ceilings.append(ma99_15m)
        if ma99_1h > live_price:
            ceilings.append(ma99_1h)
        nearest_ceiling = min(ceilings)
        room_pct = (nearest_ceiling - live_price) / live_price
        tp_pct = min(raw_tp_pct, room_pct * 0.88)
    else:
        major_sup = float(df_1h["low"].iloc[-24:-1].min())
        floors = [major_sup]
        if ma99_15m < live_price:
            floors.append(ma99_15m)
        if ma99_1h < live_price:
            floors.append(ma99_1h)
        nearest_floor = max(floors)
        room_pct = (live_price - nearest_floor) / live_price
        tp_pct = min(raw_tp_pct, room_pct * 0.88)

    rr_ratio = tp_pct / sl_pct
    if rr_ratio < MIN_RR_RATIO:
        return {"symbol": symbol, "passed": False, "direction": direction, "reason": f"Blocked by MA99/1H wall (R:R {rr_ratio:.2f})", "score": 0.0, "pattern": pattern_label}

    if direction == "LONG":
        sl_price = live_price * (1.0 - sl_pct)
        tp_price = live_price * (1.0 + tp_pct)
    else:
        sl_price = live_price * (1.0 + sl_pct)
        tp_price = live_price * (1.0 - tp_pct)

    atr_5m_pct = max(atr_5m / live_price, 0.001)
    est_bars = max(int(round((tp_pct / atr_5m_pct) * 1.4)), 2)
    est_minutes = min(est_bars * 5, 180)

    # Layer 8: Composite Score + Candlestick Confluence Bonus
    flow_edge = abs(taker_buy_ratio - 0.50) * 200.0
    book_bonus = 5.0 if (direction == "LONG" and book_ratio > 1.1) or (direction == "SHORT" and book_ratio < 0.9) else 0.0
    candle_bonus = 14.0 if len(matched_patterns) >= 2 else 8.0

    score = (
        min(adx_5m, 45.0) * 0.80
        + min(rvol, 3.0) * 11.0
        + min(flow_edge, 28.0)
        + max(min(oi_delta * 10.0, 10.0), 0.0)
        + book_bonus
        + candle_bonus
    )

    move_tier = "HIGH EXPANSION" if momentum_factor >= 1.32 else ("STRONG MOVE" if momentum_factor >= 1.16 else "STANDARD SCALP")

    return {
        "symbol": symbol,
        "passed": True,
        "direction": direction,
        "pattern": pattern_label,
        "move_tier": move_tier,
        "entry": live_price,
        "sl": sl_price,
        "tp": tp_price,
        "sl_pct": sl_pct * 100.0,
        "tp_pct": tp_pct * 100.0,
        "sl_roe": -(sl_pct * leverage * 100.0),
        "tp_roe": tp_pct * leverage * 100.0,
        "sl_usd": -(margin * sl_pct * leverage),
        "tp_usd": margin * tp_pct * leverage,
        "rr_ratio": rr_ratio,
        "est_minutes": est_minutes,
        "adx_5m": adx_5m,
        "adx_15m": adx_15m,
        "rvol": rvol,
        "taker_pct": (taker_buy_ratio if direction == "LONG" else (1.0 - taker_buy_ratio)) * 100.0,
        "oi_delta": oi_delta,
        "funding": funding,
        "score": round(score, 1),
        "reason": f"PASSED [{pattern_label}]",
    }

# ==========================================================
# 5. MASTER 6-COIN SCANNER (PACED CONCURRENCY)
# ==========================================================
def run_six_coin_scan(margin: float = DEFAULT_MARGIN, leverage: int = DEFAULT_LEVERAGE) -> dict:
    start_ts = time.time()

    btc_status = check_btc_regime()

    with ThreadPoolExecutor(max_workers=2) as pool:
        bundles = list(pool.map(fetch_coin_bundle, SYMBOLS))

    evaluations = list()
    for b in bundles:
        res = evaluate_coin(b, margin=margin, leverage=leverage)
        if not btc_status["safe"] and res["passed"]:
            res["passed"] = False
            res["reason"] = f"Paused: {btc_status['reason']}"
        evaluations.append(res)

    passed_signals = [e for e in evaluations if e["passed"]]
    passed_signals.sort(key=lambda x: x["score"], reverse=True)

    best_signal = passed_signals[0] if passed_signals else None
    elapsed = round(time.time() - start_ts, 2)

    return {
        "best_signal": best_signal,
        "all_results": evaluations,
        "btc_status": btc_status,
        "scan_seconds": elapsed,
    }
