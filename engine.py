from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BINANCE_FAPI_BASE = "https://fapi." + "binance.com"
BYBIT_API_BASE = "https://api." + "bybit.com"
MEXC_CONTRACT_BASE = "https://contract." + "mexc.com"
PKT_TZ = ZoneInfo("Asia/Karachi")

DEFAULT_SMC_COINS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT",
    "ADAUSDT", "AVAXUSDT", "SUIUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT",
    "PEPEUSDT", "SHIBUSDT", "WIFUSDT", "ARBUSDT", "OPUSDT", "NEARUSDT",
    "APTUSDT", "INJUSDT", "RENDERUSDT", "FETUSDT", "TONUSDT", "ATOMUSDT",
    "UNIUSDT", "FILUSDT", "TIAUSDT", "SEIUSDT", "JUPUSDT", "AAVEUSDT",
]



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
    session.headers.update({"User-Agent": "Mozilla/5.0 SMC-Bot/1.0"})
    return session


def _to_mexc_symbol(symbol: str) -> str:
    return symbol[:-4] + "_USDT" if symbol.endswith("USDT") else symbol


def fetch_klines(session: requests.Session, symbol: str, interval: str = "1h", limit: int = 200) -> pd.DataFrame:
    # 1. Binance Futures
    try:
        r = session.get(
            f"{BINANCE_FAPI_BASE}/fapi/v1/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
            timeout=5,
        )
        if r.status_code == 200:
            raw = r.json()
            if isinstance(raw, list) and len(raw) >= 60:
                cols = [
                    "open_time", "open", "high", "low", "close", "volume",
                    "close_time", "quote_vol", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
                ]
                df = pd.DataFrame(raw, columns=cols)
                for c in ["open", "high", "low", "close", "volume"]:
                    df[c] = df[c].astype(float)
                df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_convert(PKT_TZ)
                return df[["open_time", "open", "high", "low", "close", "volume"]]
    except Exception:
        pass

    # 2. Bybit V5 Linear Perpetual Fallback
    bybit_map = {"15m": "15", "1h": "60", "4h": "240", "1d": "D"}
    try:
        r = session.get(
            f"{BYBIT_API_BASE}/v5/market/kline",
            params={"category": "linear", "symbol": symbol, "interval": bybit_map[interval], "limit": limit},
            timeout=6,
        )
        if r.status_code == 200:
            rows = r.json().get("result", {}).get("list", [])
            if len(rows) >= 60:
                rows = list(reversed(rows))
                df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "quote_vol"])
                for c in ["open", "high", "low", "close", "volume"]:
                    df[c] = df[c].astype(float)
                df["open_time"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms", utc=True).dt.tz_convert(PKT_TZ)
                return df[["open_time", "open", "high", "low", "close", "volume"]]
    except Exception:
        pass

    # 3. MEXC Futures Fallback
    mexc_map = {"15m": "Min15", "1h": "Hour1", "4h": "Hour4", "1d": "Day1"}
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
        "open_time": pd.to_datetime(times[-limit:], unit="s", utc=True).tz_convert(PKT_TZ),
        "open": [float(x) for x in data["open"][-limit:]],
        "high": [float(x) for x in data["high"][-limit:]],
        "low": [float(x) for x in data["low"][-limit:]],
        "close": [float(x) for x in data["close"][-limit:]],
        "volume": [float(x) for x in data["vol"][-limit:]],
    })
    return df


def find_fractal_pivots(df: pd.DataFrame, left: int = 3, right: int = 3) -> List[Dict[str, Any]]:
    """
    Identifies confirmed fractal swing highs and swing lows on closed candles.
    """
    pivots: List[Dict[str, Any]] = []
    highs = df["high"].values
    lows = df["low"].values
    n = len(df) - 1  # exclude live forming candle

    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        if highs[i] == np.max(win_h) and np.sum(win_h == highs[i]) == 1:
            pivots.append({"idx": i, "type": "HIGH", "price": float(highs[i])})
        elif lows[i] == np.min(win_l) and np.sum(win_l == lows[i]) == 1:
            pivots.append({"idx": i, "type": "LOW", "price": float(lows[i])})

    # Clean consecutive same-type pivots to keep the extreme pivot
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
    """
    Finds 3-candle Fair Value Gaps (FVGs) along the impulse leg and filters for
    Deep Discount (LONG) / Deep Premium (SHORT) FVGs overlapping the 0.618-0.786 Fib zone.
    """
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


def detect_smc_choch_bos_fib(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Detects Bullish or Bearish CHoCH -> BOS -> Fibonacci 0.618-0.786 Golden Pocket
    with Deep Discount/Premium FVG alignment.
    """
    if df.empty or len(df) < 70:
        return {"valid": False}

    pivots = find_fractal_pivots(df, left=2, right=2)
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
            if bos_close_idx is None or (n_closed - bos_close_idx) > 45:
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

            if imp_high_idx + 1 < n_closed:
                min_after_peak = float(np.min(lows[imp_high_idx + 1 :]))
                if min_after_peak <= imp_low * 0.998:
                    continue

            fib_500 = imp_high - 0.500 * leg_range
            fib_618 = imp_high - 0.618 * leg_range
            fib_705 = imp_high - 0.705 * leg_range
            fib_786 = imp_high - 0.786 * leg_range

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
            tp1_price = imp_high
            tp2_price = imp_high + 0.272 * leg_range

            if entry_price <= sl_price or live_price <= sl_price:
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
                "tp": tp1_price,
                "tp2": tp2_price,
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
            if bos_close_idx is None or (n_closed - bos_close_idx) > 45:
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

            if imp_low_idx + 1 < n_closed:
                max_after_trough = float(np.max(highs[imp_low_idx + 1 :]))
                if max_after_trough >= imp_high * 1.002:
                    continue

            fib_500 = imp_low + 0.500 * leg_range
            fib_618 = imp_low + 0.618 * leg_range
            fib_705 = imp_low + 0.705 * leg_range
            fib_786 = imp_low + 0.786 * leg_range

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
            tp1_price = imp_low
            tp2_price = imp_low - 0.272 * leg_range

            if entry_price >= sl_price or live_price >= sl_price:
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
                "tp": tp1_price,
                "tp2": tp2_price,
                "live_price": live_price,
            }
            break

    return best_setup if best_setup else {"valid": False}
def analyze_smc_coin(
    session: requests.Session,
    symbol: str,
    timeframe: str = "1h",
    account_balance: float = 500.0,
    risk_pct: float = 2.0,
    leverage: int = 10,
) -> Dict[str, Any]:
    try:
        df = fetch_klines(session, symbol, interval=timeframe, limit=180)
        if df.empty or len(df) < 70:
            return {"symbol": symbol, "status": "NO DATA", "score": 0, "df": pd.DataFrame(), "smc": {}}

        smc = detect_smc_choch_bos_fib(df)
        live_price = float(df.iloc[-1]["close"])

        if not smc.get("valid"):
            return {
                "symbol": symbol,
                "status": "NO STRUCTURE",
                "side": "-",
                "entry_timing": "No active CHoCH + BOS + Fib structure on current chart.",
                "score": 0,
                "live_price": live_price,
                "entry": 0.0,
                "sl": 0.0,
                "tp": 0.0,
                "tp2": 0.0,
                "rr": 0.0,
                "margin_usd": 0.0,
                "position_usd": 0.0,
                "risk_usd": 0.0,
                "reward_usd": 0.0,
                "leverage": leverage,
                "fvg_status": "-",
                "df": df,
                "smc": {},
            }

        direction = smc["direction"]
        entry = float(smc["entry"])
        sl = float(smc["sl"])
        tp = float(smc["tp"])
        tp2 = float(smc["tp2"])
        zone_top = float(smc["zone_top"])
        zone_bot = float(smc["zone_bot"])

        sl_dist_pct = abs(entry - sl) / max(entry, 1e-12)
        tp_dist_pct = abs(tp - entry) / max(entry, 1e-12)
        rr = round(tp_dist_pct / max(sl_dist_pct, 1e-6), 2)

        # Risk-based Margin & Leverage sizing
        risk_usd = round(account_balance * (risk_pct / 100.0), 2)
        raw_position_usd = risk_usd / max(sl_dist_pct, 0.002)
        max_position_usd = account_balance * leverage * 0.90
        position_usd = round(min(raw_position_usd, max_position_usd), 2)
        margin_usd = round(position_usd / max(leverage, 1), 2)
        actual_risk_usd = round(position_usd * sl_dist_pct, 2)
        reward_usd = round(position_usd * tp_dist_pct, 2)

        # Determine WHEN to enter (Waiting for Pullback vs Inside Golden Pocket Now)
        dist_to_entry_pct = ((live_price - entry) / max(entry, 1e-12)) * 100.0
        in_zone = (zone_bot * 0.9985) <= live_price <= (zone_top * 1.0015)

        if in_zone:
            status = "ENTER NOW (IN ZONE)"
            entry_timing = (
                f"ACTIVE NOW: Price ({live_price:.5g}) is inside the 0.618–0.786 Fib + FVG zone. "
                f"Enter {direction} around {entry:.5g}."
            )
        elif direction == "LONG" and live_price > zone_top:
            status = "LIMIT ORDER READY"
            entry_timing = (
                f"WAIT FOR PULLBACK ({abs(dist_to_entry_pct):.2f}% lower): Do NOT chase top. "
                f"Place Buy Limit at {entry:.5g} (0.618–0.786 Fib + Deep FVG)."
            )
        elif direction == "SHORT" and live_price < zone_bot:
            status = "LIMIT ORDER READY"
            entry_timing = (
                f"WAIT FOR RALLY ({abs(dist_to_entry_pct):.2f}% higher): Do NOT chase bottom. "
                f"Place Sell Limit at {entry:.5g} (0.618–0.786 Fib + Deep FVG)."
            )
        else:
            status = "DEEP RETRACEMENT"
            entry_timing = (
                f"DEEP ZONE ({abs(dist_to_entry_pct):.2f}% from ideal entry): "
                f"Look for bullish/bearish rejection candle near {entry:.5g} before SL {sl:.5g}."
            )

        # Setup quality score (0-100)
        score = 60
        if smc.get("fvg") is not None:
            score += 18 if smc["fvg"].get("overlaps_gp") else 10
        if rr >= 3.0:
            score += 14
        elif rr >= 2.2:
            score += 9
        elif rr >= 1.6:
            score += 4
        if in_zone:
            score += 8

        return {
            "symbol": symbol,
            "status": status,
            "side": direction,
            "entry_timing": entry_timing,
            "score": min(100, score),
            "live_price": live_price,
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "tp2": tp2,
            "rr": rr,
            "margin_usd": margin_usd,
            "position_usd": position_usd,
            "risk_usd": actual_risk_usd,
            "reward_usd": reward_usd,
            "leverage": leverage,
            "fvg_status": "Deep FVG + Fib Overlap" if (smc.get("fvg") and smc["fvg"].get("overlaps_gp")) else ("Deep FVG" if smc.get("fvg") else "Fib 0.618 Pocket"),
            "df": df,
            "smc": smc,
        }
    except Exception as exc:
        return {
            "symbol": symbol,
            "status": "ERROR",
            "side": "-",
            "entry_timing": f"Error: {str(exc)[:60]}",
            "score": 0,
            "live_price": 0.0,
            "entry": 0.0,
            "sl": 0.0,
            "tp": 0.0,
            "tp2": 0.0,
            "rr": 0.0,
            "margin_usd": 0.0,
            "position_usd": 0.0,
            "risk_usd": 0.0,
            "reward_usd": 0.0,
            "leverage": leverage,
            "fvg_status": "-",
            "df": pd.DataFrame(),
            "smc": {},
        }


def run_smc_scanner(
    coins: List[str],
    timeframe: str = "1h",
    account_balance: float = 500.0,
    risk_pct: float = 2.0,
    leverage: int = 10,
) -> List[Dict[str, Any]]:
    session = make_session()
    results: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(
                analyze_smc_coin,
                session,
                sym,
                timeframe,
                account_balance,
                risk_pct,
                leverage,
            ): sym
            for sym in coins
        }
        for fut in as_completed(futures):
            results.append(fut.result())

    rank_map = {
        "ENTER NOW (IN ZONE)": 0,
        "LIMIT ORDER READY": 1,
        "DEEP RETRACEMENT": 2,
        "NO STRUCTURE": 3,
        "NO DATA": 4,
        "ERROR": 5,
    }
    results.sort(key=lambda r: (rank_map.get(r["status"], 6), -r["score"]))
    return results
