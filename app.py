import time
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import streamlit as st
from engine import run_six_coin_scan, SYMBOLS

# ==========================================================
# 1. PAGE CONFIG & SESSION STATE
# ==========================================================
st.set_page_config(
    page_title="6-Coin 30x Isolated Pro Bot",
    page_icon="⚡",
    layout="wide",
)

PKT = timezone(timedelta(hours=5))

if "last_alert_key" not in st.session_state:
    st.session_state.last_alert_key = ""
if "signal_history" not in st.session_state:
    st.session_state.signal_history = []
if "last_scan" not in st.session_state:
    st.session_state.last_scan = None

# ==========================================================
# 2. PKT SESSION & ROLLOVER SHIELDS
# ==========================================================
def get_pkt_guard_status() -> dict:
    now_pkt = datetime.now(PKT)
    time_str = now_pkt.strftime("%I:%M:%S %p PKT")
    hour = now_pkt.hour
    minute = now_pkt.minute

    # Guard 1: US-Open Whipsaw Window (07:15 PM - 07:45 PM PKT)
    if hour == 19 and 15 <= minute <= 45:
        return {
            "allowed": False,
            "time_str": time_str,
            "status": "PAUSED (US-Open Whipsaw 07:15–07:45 PM PKT)",
        }

    # Guard 2: Hourly Candle & Funding Rollover (:58 to :02)
    if minute >= 58 or minute <= 2:
        return {
            "allowed": False,
            "time_str": time_str,
            "status": "PAUSED (Hourly Rollover :58–:02)",
        }

    # Optimal Liquidity Windows Note
    if 13 <= hour <= 18 or (hour == 19 and minute > 45) or (20 <= hour <= 23):
        session_label = "ACTIVE (Prime London / NY Liquidity)"
    elif hour == 0 or hour == 1:
        session_label = "ACTIVE (Late NY Session)"
    else:
        session_label = "ACTIVE (Off-Peak Asian Session — Extra Strict)"

    return {
        "allowed": True,
        "time_str": time_str,
        "status": session_label,
    }

# ==========================================================
# 3. TELEGRAM NOTIFICATION SYSTEM
# ==========================================================
def send_telegram_message(text: str) -> tuple[bool, str]:
    token = st.secrets.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()

    if not token or not chat_id:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in Streamlit Secrets."

    tg_host = "https://" + "api.telegram.org/bot"
    url = f"{tg_host}{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=6)
        if resp.status_code == 200:
            return True, "Sent successfully"
        return False, f"Telegram API Error {resp.status_code}: {resp.text}"
    except Exception as exc:
        return False, f"Request failed: {exc}"

def format_price(price: float) -> str:
    if price >= 100:
        return f"{price:,.2f}"
    if price >= 1:
        return f"{price:,.4f}"
    return f"{price:,.5f}"

def build_signal_telegram_text(sig: dict, margin: float, leverage: int, pkt_time: str) -> str:
    icon = "🟢" if sig["direction"] == "LONG" else "🔴"
    return (
        f"{icon} <b>#1 BEST SIGNAL: {sig['symbol']} ({sig['direction']})</b>\n"
        f"⚙️ <b>Mode:</b> Isolated {leverage}x | <b>Margin:</b> ${margin:.0f} (${margin * leverage:.0f} Size)\n"
        f"⚡ <b>Expected Move:</b> {sig['move_tier']} (Score: {sig['score']}/100)\n\n"
        f"🎯 <b>Entry:</b> <code>{format_price(sig['entry'])}</code>\n"
        f"✅ <b>Take Profit (100%):</b> <code>{format_price(sig['tp'])}</code> (+{sig['tp_pct']:.2f}% | <b>+${sig['tp_usd']:.2f}</b> / +{sig['tp_roe']:.1f}% ROE)\n"
        f"🛑 <b>Stop Loss:</b> <code>{format_price(sig['sl'])}</code> (-{sig['sl_pct']:.2f}% | <b>-${abs(sig['sl_usd']):.2f}</b> / {sig['sl_roe']:.1f}% ROE)\n\n"
        f"📊 <b>R:R:</b> 1:{sig['rr_ratio']:.2f} | <b>Est. Time:</b> ~{sig['est_minutes']} mins\n"
        f"📈 <b>Data Proof:</b> 5m ADX {sig['adx_5m']:.1f} | RVOL {sig['rvol']:.2f}x | Taker Flow {sig['taker_pct']:.1f}% | OI {sig['oi_delta']:+.2f}%\n"
        f"🕒 {pkt_time}"
    )
# ==========================================================
# 4. SIDEBAR CONTROLS ($20 ISOLATED | 30X LEVERAGE)
# ==========================================================
with st.sidebar:
    st.header("⚙️ 30x Isolated Controls")

    margin = st.number_input(
        "Isolated Margin ($ USDT)",
        min_value=5.0,
        max_value=5000.0,
        value=20.0,
        step=5.0,
    )
    leverage = st.selectbox("Leverage (Isolated)", options=(30, 20), index=0)
    st.caption(f"Position Size: **${margin * leverage:,.0f} USDT** | Est. Liq Distance: **~{100/leverage:.2f}%**")

    st.divider()
    auto_scan = st.toggle("🔄 Auto-Scan Live (Every 15s)", value=True)
    enforce_pkt_guard = st.toggle("🛡️ PKT Whipsaw & Rollover Shield", value=True)
    enable_telegram = st.toggle("📲 Send #1 Signal to Telegram", value=True)

    st.divider()
    if st.button("🔔 Send Test Telegram Alert", use_container_width=True):
        ok, msg = send_telegram_message(
            f"✅ <b>6-Coin 30x Isolated Pro Bot Connected!</b>\n"
            f"Coins: {', '.join(SYMBOLS)}\n"
            f"Preset: ${margin:.0f} Isolated @ {leverage}x"
        )
        if ok:
            st.success("Test alert sent to Telegram!")
        else:
            st.error(msg)

    st.divider()
    st.markdown(
        "**PKT Scanner Guide:**\n"
        "- **Best Hours:** 01:00 PM – 07:10 PM & 07:50 PM – 01:00 AM PKT\n"
        "- **Auto-Paused:** 07:15 PM – 07:45 PM PKT (US Open) & `:58–:02` Rollover"
    )

# ==========================================================
# 5. MAIN DASHBOARD HEADER & EXECUTION LOOP
# ==========================================================
st.title("⚡ 6-Coin 30x Isolated Pro Scanner")
st.caption("Tracking **SOLUSDT · XRPUSDT · DOGEUSDT · SUIUSDT · BNBUSDT · ZECUSDT** | Fires only the **#1 highest-probability setup**")

guard = get_pkt_guard_status()

col_scan_btn, col_status = st.columns((1, 3))
with col_scan_btn:
    manual_trigger = st.button("🔍 Scan Now", type="primary", use_container_width=True)

if manual_trigger or st.session_state.last_scan is None or auto_scan:
    st.session_state.last_scan = run_six_coin_scan(margin=margin, leverage=leverage)

scan_data = st.session_state.last_scan
btc_info = scan_data["btc_status"]
best_sig = scan_data["best_signal"]

# Top Status Bar
m1, m2, m3, m4 = st.columns(4)
m1.metric("PKT Clock", guard["time_str"])
m2.metric("Session Guard", "OPEN" if guard["allowed"] else "SHIELD ACTIVE")
m3.metric("BTC Master Filter", f"${btc_info['btc_price']:,.1f}", btc_info["reason"])
m4.metric("7-Layer Scan Speed", f"{scan_data['scan_seconds']}s", "6 Coins + BTC")

if enforce_pkt_guard and not guard["allowed"]:
    st.warning(f"🛡️ **{guard['status']}** — Signal firing is temporarily paused to protect your 30x isolated margin.")
    best_sig = None

st.divider()

# ==========================================================
# 6. #1 BEST SIGNAL SPOTLIGHT CARD
# ==========================================================
if best_sig:
    dir_color = "🟢" if best_sig["direction"] == "LONG" else "🔴"
    st.subheader(f"{dir_color} #1 BEST SIGNAL DETECTED: {best_sig['symbol']} — {best_sig['direction']}")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Entry Price", format_price(best_sig["entry"]), f"Score: {best_sig['score']}/100")
    c2.metric(
        "Take Profit (100%)",
        format_price(best_sig["tp"]),
        f"+{best_sig['tp_pct']:.2f}% (+${best_sig['tp_usd']:.2f} | +{best_sig['tp_roe']:.0f}% ROE)",
    )
    c3.metric(
        "Stop Loss (Isolated)",
        format_price(best_sig["sl"]),
        f"-{best_sig['sl_pct']:.2f}% (-${abs(best_sig['sl_usd']):.2f} | {best_sig['sl_roe']:.0f}% ROE)",
        delta_color="inverse",
    )
    c4.metric("Expected Move Tier", best_sig["move_tier"], f"R:R 1:{best_sig['rr_ratio']:.2f}")
    c5.metric("Est. Target Time", f"~{best_sig['est_minutes']} mins", f"RVOL {best_sig['rvol']:.2f}x")

    # Deduplicated Telegram Alert Trigger (1 alert per coin + direction + 15-min bucket)
    time_bucket = int(time.time() // 900)
    alert_key = f"{best_sig['symbol']}_{best_sig['direction']}_{time_bucket}"

    if enable_telegram and alert_key != st.session_state.last_alert_key:
        tg_text = build_signal_telegram_text(best_sig, margin, leverage, guard["time_str"])
        ok, tg_msg = send_telegram_message(tg_text)
        if ok:
            st.session_state.last_alert_key = alert_key
            st.toast(f"📲 Telegram alert sent for {best_sig['symbol']} {best_sig['direction']}!")
            st.session_state.signal_history.insert(
                0,
                {
                    "Time (PKT)": guard["time_str"],
                    "Pair": best_sig["symbol"],
                    "Side": best_sig["direction"],
                    "Tier": best_sig["move_tier"],
                    "Entry": format_price(best_sig["entry"]),
                    "TP": f"{format_price(best_sig['tp'])} (+${best_sig['tp_usd']:.2f})",
                    "SL": f"{format_price(best_sig['sl'])} (-${abs(best_sig['sl_usd']):.2f})",
                    "Score": best_sig["score"],
                },
            )
        else:
            st.error(f"Telegram Error: {tg_msg}")
else:
    st.info("⏳ **No High-Probability Setup Right Now.** Waiting for all 7 institutional data layers to align on at least one of the 6 coins.")

st.divider()

# ==========================================================
# 7. LIVE 6-COIN DIAGNOSTIC MATRIX
# ==========================================================
st.subheader("📊 Live 6-Coin 7-Layer Filter Status")
rows = []
for item in scan_data["all_results"]:
    rows.append(
        {
            "Pair": item["symbol"],
            "Status": "✅ READY" if item["passed"] else "⛔ FILTERED",
            "Side": item.get("direction", "—"),
            "Move Tier": item.get("move_tier", "—"),
            "Dynamic TP %": f"+{item['tp_pct']:.2f}%" if item["passed"] else "—",
            "Dynamic SL %": f"-{item['sl_pct']:.2f}%" if item["passed"] else "—",
            "Score": item.get("score", 0.0),
            "Filter Reason": item["reason"],
        }
    )

st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

if st.session_state.signal_history:
    st.subheader("📜 Session Fired Signals")
    st.dataframe(pd.DataFrame(st.session_state.signal_history[:15]), use_container_width=True, hide_index=True)

if auto_scan:
    time.sleep(15)
    st.rerun()
