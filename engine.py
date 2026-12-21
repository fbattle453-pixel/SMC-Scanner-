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

OKX_CANDLES_URL = f"https://{_OKX_HOST}/api/v5/market/candles"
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
    """Formats crypto prices cleanly with full precision and no '...' truncation."""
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
        backoff_factor=0.2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 SMC-Bot/5.0"})
    return session

def fetch_klines(session: requests.Session, symbol: str, interval: str = "1h", limit: int = 210) -> pd.DataFrame:
    base_coin = symbol[:-4] if symbol.endswith("USDT") else symbol

    # 1. OKX Perpetual Swap Public API
    okx_map = {"15m": "15m", "1h": "1H", "4h": "4H", "1d": "1D"}
    okx_inst = f"{base_coin}-USDT-SWAP"
    try:
        r = session.get(
            OKX_CANDLES_URL,
            params={"instId": okx_inst, "bar": okx_map.get(interval, "1H"), "limit": str(min(limit, 300))},
            timeout=6,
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
            timeout=6,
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
            timeout=6,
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

def get_4h_trend_bias(session: requests.Session, symbol: str, df_4h_override: Optional[pd.DataFrame] = None) -> str:
    df4 = df_4h_override if (df_4h_override is not None and not df_4h_override.empty) else fetch_klines(session, symbol, interval="4h", limit=210)
    if df4.empty or len(df4) < 60:
        return "NEUTRAL"

    closes = df4["close"]
    ema50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(closes.ewm(span=min(200, len(df4)), adjust=False).mean().iloc[-1])
    last_close = float(closes.iloc[-1])

    if last_close > ema50 and ema50 >= ema200:
        return "BULLISH"
    if last_close < ema50 and ema50 <= ema200:
        return "BEARISH"
    if last_close > ema200 and last_close > ema50:
        return "BULLISH"
    if last_close < ema200 and last_close < ema50:
        return "BEARISH"
    return "NEUTRAL"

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

def find_deep_fvgs(
    df: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    direction: str,
    fib_618: float,
    fib_786: float,
) -> List[Dict[str, Any]]:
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
                overlaps_gp = (gap_low <= hi_bound * 1.004) and (gap_high >= lo_bound * 0.996)
                is_deep = gap_high <= max(fib_618 * 1.006, lo_bound)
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
                overlaps_gp = (gap_high >= lo_bound * 0.996) and (gap_low <= hi_bound * 1.004)
                is_deep = gap_low >= min(fib_618 * 0.994, hi_bound)
                if overlaps_gp or is_deep:
                    fvgs.append({
                        "idx": i,
                        "low": gap_low,
                        "high": gap_high,
                        "mid": (gap_low + gap_high) / 2.0,
                        "overlaps_gp": overlaps_gp,
                    })
    return fvgs
def detect_smc_choch_bos_fib(df: pd.DataFrame, pivot_bars: int = 2) -> Dict[str, Any]:
    """
    Detects fresh Bullish or Bearish CHoCH -> BOS -> Fibonacci 0.618-0.786 Golden Pocket
    with Deep Discount/Premium FVG alignment, strict 0.786 close invalidation, and single TP.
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

    best_setup: Optional[Dict[str, Any]] = None

    for k in range(len(pivots) - 4, 1, -1):
        p0, p1, p2, p3, p4 = pivots[k - 1], pivots[k], pivots[k + 1], pivots[k + 2], pivots[k + 3]

        # CASE A: BULLISH CHoCH -> BULLISH BOS -> PULLBACK TO 0.618-0.786 FIB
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

            choch_close_idx = None
            for idx in range(p3["idx"] + 1, p4["idx"] + 1):
                if closes[idx] > choch_level:
                    choch_close_idx = idx
                    break
            if choch_close_idx is None:
                continue

            bos_close_idx = None
            for idx in range(p4["idx"] + 1, n_closed):
                if closes[idx] > bos_level:
                    bos_close_idx = idx
                    break
            # Freshness cap: ignore stale BOS older than 18 closed candles
            if bos_close_idx is None or (n_closed - bos_close_idx) > 18:
                continue

            post_bos_highs = highs[p4["idx"] : n_closed]
            rel_peak = int(np.argmax(post_bos_highs))
            imp_high_idx = p4["idx"] + rel_peak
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

            # Strict 0.786 Close Invalidation: discard if any candle already closed below Fib 0.786
            if imp_high_idx + 1 < n_closed:
                min_close_after_peak = float(np.min(closes[imp_high_idx + 1 : n_closed]))
                if min_close_after_peak < fib_786:
                    continue

            deep_fvgs = find_deep_fvgs(df, imp_low_idx, imp_high_idx, "LONG", fib_618, fib_786)
            chosen_fvg = deep_fvgs[-1] if deep_fvgs else None

            if chosen_fvg:
                entry_price = round((fib_618 * 0.45) + (chosen_fvg["high"] * 0.55), 8)
                entry_price = min(max(entry_price, fib_786), fib_618 * 1.003)
                zone_top = max(fib_618, chosen_fvg["high"])
                zone_bot = min(fib_786, chosen_fvg["low"])
            else:
                entry_price = fib_618
                zone_top = fib_618
                zone_bot = fib_786

            sl_price = imp_low * 0.9975
            tp_price = imp_high

            if entry_price <= sl_price or live_price < fib_786 * 0.998:
                continue

            best_setup = {
                "valid": True,
                "direction": "LONG",
                "choch_level": choch_level,
                "choch_idx": choch_close_idx,
                "bos_level": bos_level,
                "bos_idx": bos_close_idx,
                "imp_low": imp_low,
                "imp_low_idx": imp_low_idx,
                "imp_high": imp_high,
                "imp_high_idx": imp_high_idx,
                "fib_500": fib_500,
                "fib_618": fib_618,
                "fib_705": fib_705,
                "fib_786": fib_786,
                "fvg": chosen_fvg,
                "zone_top": zone_top,
                "zone_bot": zone_bot,
                "entry": entry_price,
                "sl": sl_price,
                "tp": tp_price,
                "live_price": live_price,
            }
            break

        # CASE B: BEARISH CHoCH -> BEARISH BOS -> PULLBACK TO 0.618-0.786 FIB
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

            choch_close_idx = None
            for idx in range(p3["idx"] + 1, p4["idx"] + 1):
                if closes[idx] < choch_level:
                    choch_close_idx = idx
                    break
            if choch_close_idx is None:
                continue

            bos_close_idx = None
            for idx in range(p4["idx"] + 1, n_closed):
                if closes[idx] < bos_level:
                    bos_close_idx = idx
                    break
            # Freshness cap: ignore stale BOS older than 18 closed candles
            if bos_close_idx is None or (n_closed - bos_close_idx) > 18:
                continue

            post_bos_lows = lows[p4["idx"] : n_closed]
            rel_trough = int(np.argmin(post_bos_lows))
            imp_low_idx = p4["idx"] + rel_trough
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

            # Strict 0.786 Close Invalidation: discard if any candle already closed above Fib 0.786
            if imp_low_idx + 1 < n_closed:
                max_close_after_trough = float(np.max(closes[imp_low_idx + 1 : n_closed]))
                if max_close_after_trough > fib_786:
                    continue

            deep_fvgs = find_deep_fvgs(df, imp_high_idx, imp_low_idx, "SHORT", fib_618, fib_786)
            chosen_fvg = deep_fvgs[-1] if deep_fvgs else None

            if chosen_fvg:
                entry_price = round((fib_618 * 0.45) + (chosen_fvg["low"] * 0.55), 8)
                entry_price = max(min(entry_price, fib_786), fib_618 * 0.997)
                zone_top = max(fib_786, chosen_fvg["high"])
                zone_bot = min(fib_618, chosen_fvg["low"])
            else:
                entry_price = fib_618
                zone_top = fib_786
                zone_bot = fib_618

            sl_price = imp_high * 1.0025
            tp_price = imp_low

            if entry_price >= sl_price or live_price > fib_786 * 1.002:
                continue

            best_setup = {
                "valid": True,
                "direction": "SHORT",
                "choch_level": choch_level,
                "choch_idx": choch_close_idx,
                "bos_level": bos_level,
                "bos_idx": bos_close_idx,
                "imp_low": imp_low,
                "imp_low_idx": imp_low_idx,
                "imp_high": imp_high,
                "imp_high_idx": imp_high_idx,
                "fib_500": fib_500,
                "fib_618": fib_618,
                "fib_705": fib_705,
                "fib_786": fib_786,
                "fvg": chosen_fvg,
                "zone_top": zone_top,
                "zone_bot": zone_bot,
                "entry": entry_price,
                "sl": sl_price,
                "tp": tp_price,
                "live_price": live_price,
            }
            break

    return best_setup if best_setup else {"valid": False}
def send_telegram_smc_alert(bot_token: str, chat_id: str, item: Dict[str, Any], timeframe: str) -> bool:
    """
    Sends a formatted single-TP SMC CHoCH + BOS + Fib Golden Pocket alert to Telegram.
    """
    if not bot_token or not chat_id:
        return False

    side_icon = "🟢 LONG" if item.get("side") == "LONG" else "🔴 SHORT"
    msg = (
        f"📐 <b>CONFIRMED SMC SIGNAL ({timeframe.upper()})</b>\n"
        f"Pair: <b>{item['symbol']}</b> | {side_icon}\n"
        f"Status: <b>{item['status']}</b> ({item.get('dist_pct', 0):.2f}% from entry)\n"
        f"4H Trend: <b>{item.get('trend_4h', 'N/A')}</b> | Score: <b>{item['score']}/100</b>\n\n"
        f"⏰ <b>Action:</b> {item['entry_timing']}\n\n"
        f"• Live Price: <code>{fmt_price(item['live_price'])}</code>\n"
        f"• Entry Price: <code>{fmt_price(item['entry'])}</code>\n"
        f"• Stop Loss (SL): <code>{fmt_price(item['sl'])}</code>\n"
        f"• Take Profit (100% Exit): <code>{fmt_price(item['tp'])}</code> (R:R 1:{item['rr']})\n"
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
    min_rr: float = 1.4,
) -> Dict[str, Any]:
    base_empty = {
        "symbol": symbol,
        "status": "NO DATA",
        "side": "-",
        "trend_4h": "-",
        "entry_timing": "Exchange data unavailable.",
        "score": 0,
        "live_price": 0.0,
        "entry": 0.0,
        "sl": 0.0,
        "tp": 0.0,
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
        smc = detect_smc_choch_bos_fib(df, pivot_bars=pivot_bars)

        if not smc.get("valid"):
            out = dict(base_empty)
            out["status"] = "NO STRUCTURE"
            out["entry_timing"] = "No fresh CHoCH + BOS + Fib structure on current chart."
            out["live_price"] = live_price
            out["df"] = df
            return out

        direction = smc["direction"]
        entry = float(smc["entry"])
        sl = float(smc["sl"])
        tp = float(smc["tp"])
        zone_top = float(smc["zone_top"])
        zone_bot = float(smc["zone_bot"])

        sl_dist_pct = abs(entry - sl) / max(entry, 1e-12)
        tp_dist_pct = abs(tp - entry) / max(entry, 1e-12)
        rr = round(tp_dist_pct / max(sl_dist_pct, 1e-6), 2)
        dist_to_entry_pct = ((live_price - entry) / max(entry, 1e-12)) * 100.0
        abs_dist_pct = round(abs(dist_to_entry_pct), 2)

        df_4h_pre = df if timeframe == "4h" else None
        trend_4h = get_4h_trend_bias(session, symbol, df_4h_override=df_4h_pre)

        if rr < min_rr:
            out = dict(base_empty)
            out["status"] = f"FILTERED (R:R 1:{rr} < {min_rr})"
            out["side"] = direction
            out["trend_4h"] = trend_4h
            out["entry_timing"] = f"Setup skipped: R:R 1:{rr} is below minimum 1:{min_rr}."
            out["live_price"] = live_price
            out["entry"] = entry
            out["sl"] = sl
            out["tp"] = tp
            out["rr"] = rr
            out["dist_pct"] = abs_dist_pct
            out["df"] = df
            return out

        if use_4h_filter:
            if direction == "LONG" and trend_4h != "BULLISH":
                out = dict(base_empty)
                out["status"] = f"FILTERED (4H {trend_4h})"
                out["side"] = direction
                out["trend_4h"] = trend_4h
                out["entry_timing"] = f"LONG skipped because 4H trend is {trend_4h}."
                out["live_price"] = live_price
                out["entry"] = entry
                out["sl"] = sl
                out["tp"] = tp
                out["rr"] = rr
                out["dist_pct"] = abs_dist_pct
                out["df"] = df
                return out
            if direction == "SHORT" and trend_4h != "BEARISH":
                out = dict(base_empty)
                out["status"] = f"FILTERED (4H {trend_4h})"
                out["side"] = direction
                out["trend_4h"] = trend_4h
                out["entry_timing"] = f"SHORT skipped because 4H trend is {trend_4h}."
                out["live_price"] = live_price
                out["entry"] = entry
                out["sl"] = sl
                out["tp"] = tp
                out["rr"] = rr
                out["dist_pct"] = abs_dist_pct
                out["df"] = df
                return out
        # Isolated Margin & Risk-based Position Sizing strictly for single TP
        risk_usd = round(account_balance * (risk_pct / 100.0), 2)
        raw_position_usd = risk_usd / max(sl_dist_pct, 0.002)
        max_position_usd = account_balance * leverage * 0.90
        position_usd = round(min(raw_position_usd, max_position_usd), 2)
        margin_usd = round(position_usd / max(leverage, 1), 2)
        actual_risk_usd = round(position_usd * sl_dist_pct, 2)
        reward_usd = round(position_usd * tp_dist_pct, 2)

        in_zone = (zone_bot * 0.9985) <= live_price <= (zone_top * 1.0015)

        # Candle-Bounce / Rejection Confirmation to avoid falling knives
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
                f"CONFIRMED BOUNCE ({abs_dist_pct:.2f}% from entry): Price ({fmt_price(live_price)}) is rejecting the 0.618–0.786 Fib + FVG zone. "
                f"Enter {direction} around {fmt_price(entry)}."
            )
        elif in_zone and not has_rejection:
            status = "WAIT FOR REJECTION"
            entry_timing = (
                f"IN ZONE — WAIT FOR CANDLE BOUNCE: Price ({fmt_price(live_price)}) reached the Golden Pocket, "
                f"but no {direction} rejection candle has closed yet. Avoid catching a falling knife."
            )
        elif direction == "LONG" and live_price > zone_top:
            status = "LIMIT ORDER READY"
            entry_timing = (
                f"NEAR ENTRY ({abs_dist_pct:.2f}% pullback needed): Place Buy Limit at {fmt_price(entry)} "
                f"(0.618–0.786 Fib + Deep FVG)."
            )
        elif direction == "SHORT" and live_price < zone_bot:
            status = "LIMIT ORDER READY"
            entry_timing = (
                f"NEAR ENTRY ({abs_dist_pct:.2f}% rally needed): Place Sell Limit at {fmt_price(entry)} "
                f"(0.618–0.786 Fib + Deep FVG)."
            )
        else:
            status = "DEEP RETRACEMENT"
            entry_timing = (
                f"DEEP ZONE ({abs_dist_pct:.2f}% from ideal entry): "
                f"Wait for {direction} rejection candle near {fmt_price(entry)} before SL {fmt_price(sl)}."
            )

        score = 60
        if smc.get("fvg") is not None:
            score += 18 if smc["fvg"].get("overlaps_gp") else 10
        if rr >= 2.5:
            score += 14
        elif rr >= 1.8:
            score += 9
        elif rr >= 1.4:
            score += 5
        if in_zone and has_rejection:
            score += 10
        elif abs_dist_pct <= 1.5:
            score += 5

        return {
            "symbol": symbol,
            "status": status,
            "side": direction,
            "trend_4h": trend_4h,
            "entry_timing": entry_timing,
            "score": min(100, score),
            "live_price": live_price,
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "rr": rr,
            "dist_pct": abs_dist_pct,
            "margin_usd": margin_usd,
            "position_usd": position_usd,
            "risk_usd": actual_risk_usd,
            "reward_usd": reward_usd,
            "leverage": leverage,
            "fvg_status": (
                "Deep FVG + Fib Overlap"
                if (smc.get("fvg") and smc["fvg"].get("overlaps_gp"))
                else ("Deep FVG" if smc.get("fvg") else "Fib 0.618 Pocket")
            ),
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
    timeframe: str = "1h",
    account_balance: float = 500.0,
    risk_pct: float = 2.0,
    leverage: int = 10,
    pivot_bars: int = 2,
    use_4h_filter: bool = True,
    min_rr: float = 1.4,
) -> List[Dict[str, Any]]:
    session = make_session()
    results: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(
                analyze_smc_coin,
                session,
                sym,
                timeframe,
                account_balance,
                risk_pct,
                leverage,
                pivot_bars,
                use_4h_filter,
                min_rr,
            ): sym
            for sym in coins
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
