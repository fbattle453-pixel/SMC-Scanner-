import time
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from engine import run_six_coin_scan, SYMBOLS, DEFAULT_MARGIN, DEFAULT_LEVERAGE

# ==========================================================
# 1. PAGE CONFIG & STYLING
# ==========================================================
st.set_page_config(
    page_title="Pro 6-Coin 30x Scalp Scanner",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
    .signal-box {
        padding: 1.1rem 1.3rem;
        border-radius: 10px;
        border-left: 6px solid #00c853;
        background-color: #111827;
        color: #f9fafb;
        margin-bottom: 1rem;
    }
    .signal-box.short { border-left-color: #ff1744; }
    .candle-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 6px;
        background-color: #1f2937;
        border: 1px solid #374151;
        color: #fbbf24;
        font-weight: 600;
        font-size: 0.90rem;
        margin-top: 0.35rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# 2. PKT TIMEZONE, SESSION & WHIPSAW GUARDS
# ==========================================================
PKT = timezone(timedelta(hours=5))

def get_pkt_now() -> datetime:
    return datetime.now(PKT)

def check_pkt_guards(now_pkt: datetime) -> dict:
    minute = now_pkt.minute
    hour = now_pkt.hour

    # Hourly rollover guard (:58 to :02)
    if minute >= 58 or minute <= 2:
        return {
            "blocked": True,
            "badge": "⏳ HOURLY ROLLOVER PAUSE (:58–:02)",
            "reason": "Hourly candle close & funding tick volatility window.",
        }

    # US-Open whipsaw guard (07:15 PM – 07:45 PM PKT / 19:15–19:45)
    if hour == 19 and 15 <= minute <= 45:
        return {
            "blocked": True,
            "badge": "🛑 US-OPEN WHIPSAW PAUSE (07:15–07:45 PM PKT)",
            "reason": "NY equity open liquidity sweep window — pausing new 30x entries.",
        }

    # Peak vs Off-Peak label
    if (13 <= hour <= 17) or (19 <= hour <= 23) or (hour == 0):
        session_label = "🟢 PEAK LIQUIDITY (London / NY Overlap)"
    else:
        session_label = "🟡 OFF-PEAK SESSION (Selective Entries Only)"

    return {"blocked": False, "badge": session_label, "reason": ""}

# ==========================================================
# 3. TELEGRAM & BROWSER CHIME HELPERS
# ==========================================================
def get_telegram_creds():
    token = st.secrets.get("TELEGRAM_BOT_TOKEN", "") or st.secrets.get("TELEGRAM_TOKEN", "")
    chat_id = st.secrets.get("TELEGRAM_CHAT_ID", "")
    return str(token).strip(), str(chat_id).strip()

def send_telegram_message(text: str) -> tuple:
    token, chat_id = get_telegram_creds()
    if not token or not chat_id:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in Streamlit Secrets."
    tg_host = "https://" + "api." + "telegram" + ".org"
    tg_path = "/" + "bot" + token + "/sendMessage"
    url = tg_host + tg_path
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
            timeout=6,
        )
        if resp.status_code == 200:
            return True, "Sent"
        return False, f"Telegram HTTP {resp.status_code}: {resp.text[:120]}"
    except Exception as e:
        return False, str(e)

def play_chime():
    st.markdown(
        """
        <audio autoplay>
            <source src="https://google.com" type="audio/ogg">
        </audio>
        """,
        unsafe_allow_html=True,
    )

# ==========================================================
# 4. SESSION STATE & SIDEBAR CONTROLS
# ==========================================================
if "last_alert_key" not in st.session_state:
    st.session_state.last_alert_key = ""
if "signal_history" not in st.session_state:
    st.session_state.signal_history = []

with st.sidebar:
    st.header("⚙️ 30x Scalp Settings")
    margin = st.selectbox("Margin per Trade ($)", [20.0, 30.0, 50.0], index=0)
    leverage = st.selectbox("Isolated Leverage", [20, 30], index=1)
    refresh_sec = st.selectbox("Auto-Scan Interval (sec)", [15, 20, 30, 45], index=1)
    auto_scan = st.toggle("Enable Auto-Scanner", value=True)
    enable_sound = st.toggle("Browser Audio Chime", value=True)
    enable_tg = st.toggle("Telegram Signal Alerts", value=True)

    st.divider()
    st.subheader("📡 Telegram Status")
    tg_token, tg_chat = get_telegram_creds()
    if tg_token and tg_chat:
        st.success("Telegram Secrets Loaded")
    else:
        st.warning("Add TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID in Secrets")

    if st.button("🔔 Send Test Telegram Alert", use_container_width=True):
        ok, msg = send_telegram_message(
            "✅ <b>Pro 6-Coin 30x Scalp Bot</b>\n"
            "Candlestick Pattern + 4-TF Trend + Volume scanner is online."
        )
        if ok:
            st.success("Test alert delivered to Telegram!")
        else:
            st.error(msg)

    st.divider()
    st.caption(f"Tracked Pairs ({len(SYMBOLS)}): " + ", ".join(s.replace("USDT", "") for s in SYMBOLS))

if auto_scan:
    st_autorefresh(interval=refresh_sec * 1000, key="six_coin_autorefresh")
# ==========================================================
# 5. MAIN DASHBOARD HEADER & GUARD STATUS
# ==========================================================
now_pkt = get_pkt_now()
guard = check_pkt_guards(now_pkt)

col_title, col_clock = st.columns([3, 1])
with col_title:
    st.title("⚡ 6-Coin 30x Futures Scalp Scanner")
    st.caption("4-TF Alignment (5m/15m/1h/4h) • RVOL & Taker Flow • 5m/15m Candlestick Triggers")
with col_clock:
    st.metric("PKT Time", now_pkt.strftime("%I:%M:%S %p"), guard["badge"])

if guard["blocked"]:
    st.warning(f"{guard['badge']} — {guard['reason']}")

# ==========================================================
# 6. RUN SCAN & RENDER ACTIVE SIGNAL
# ==========================================================
scan_data = run_six_coin_scan(margin=float(margin), leverage=int(leverage))
btc_info = scan_data["btc_status"]
best = scan_data["best_signal"]
all_results = scan_data["all_results"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("BTCUSDT Price", f"${btc_info['btc_price']:,.2f}")
m2.metric("BTC 15m ADX", f"{btc_info['btc_adx']:.1f}", "Safe" if btc_info["safe"] else "Paused")
m3.metric("Position Size", f"${margin * leverage:,.0f}", f"${margin:.0f} @ {leverage}x")
m4.metric("Scan Speed", f"{scan_data['scan_seconds']}s", f"{len(SYMBOLS)} Pairs")

st.divider()

if best and not guard["blocked"]:
    is_short = best["direction"] == "SHORT"
    box_cls = "signal-box short" if is_short else "signal-box"
    dir_emoji = "🔴 SHORT" if is_short else "🟢 LONG"

    st.markdown(
        f"""
        <div class="{box_cls}">
            <div style="font-size:1.35rem; font-weight:700;">
                {dir_emoji} — {best['symbol']} &nbsp;|&nbsp; Score: {best['score']} &nbsp;({best['move_tier']})
            </div>
            <div class="candle-pill">🕯️ Candle Trigger: {best.get('pattern', '—')}</div>
            <div style="margin-top:0.65rem; font-size:1.05rem;">
                <b>Entry:</b> ${best['entry']:.5g} &nbsp;&nbsp;|&nbsp;&nbsp;
                <b>100% TP:</b> ${best['tp']:.5g} (+{best['tp_pct']:.2f}% / +{best['tp_roe']:.1f}% ROE / +${best['tp_usd']:.2f}) &nbsp;&nbsp;|&nbsp;&nbsp;
                <b>Stop Loss:</b> ${best['sl']:.5g} (-{best['sl_pct']:.2f}% / {best['sl_roe']:.1f}% ROE / -${abs(best['sl_usd']):.2f})
            </div>
            <div style="margin-top:0.4rem; font-size:0.92rem; color:#d1d5db;">
                <b>R:R:</b> 1:{best['rr_ratio']:.2f} &nbsp;•&nbsp;
                <b>Est. Duration:</b> ~{best['est_minutes']} min &nbsp;•&nbsp;
                <b>5m/15m ADX:</b> {best['adx_5m']:.1f}/{best['adx_15m']:.1f} &nbsp;•&nbsp;
                <b>RVOL:</b> {best['rvol']:.2f}x &nbsp;•&nbsp;
                <b>Taker Flow:</b> {best['taker_pct']:.1f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Deduplicated alert key per symbol + direction + 5m candle bucket
    bucket_5m = now_pkt.strftime("%Y-%m-%d %H:") + f"{(now_pkt.minute // 5) * 5:02d}"
    alert_key = f"{best['symbol']}_{best['direction']}_{bucket_5m}"

    if alert_key != st.session_state.last_alert_key:
        st.session_state.last_alert_key = alert_key
        st.session_state.signal_history.insert(0, {
            "Time (PKT)": now_pkt.strftime("%I:%M %p"),
            "Pair": best["symbol"],
            "Side": best["direction"],
            "Candle Trigger": best.get("pattern", "—"),
            "Entry": f"{best['entry']:.5g}",
            "TP (100%)": f"{best['tp']:.5g} (+{best['tp_pct']:.2f}%)",
            "SL": f"{best['sl']:.5g} (-{best['sl_pct']:.2f}%)",
            "Score": best["score"],
        })
        st.session_state.signal_history = st.session_state.signal_history[:15]

        if enable_sound:
            play_chime()

        if enable_tg:
            tg_msg = (
                f"⚡ <b>{best['direction']} SIGNAL — {best['symbol']}</b>\n"
                f"🕯️ <b>Candle Trigger:</b> {best.get('pattern', '—')}\n"
                f"📊 <b>Score:</b> {best['score']} ({best['move_tier']})\n\n"
                f"🎯 <b>Entry:</b> <code>{best['entry']:.5g}</code>\n"
                f"✅ <b>100% TP:</b> <code>{best['tp']:.5g}</code> (+{best['tp_pct']:.2f}% | +{best['tp_roe']:.0f}% ROE | +${best['tp_usd']:.2f})\n"
                f"🛑 <b>Stop Loss:</b> <code>{best['sl']:.5g}</code> (-{best['sl_pct']:.2f}% | {best['sl_roe']:.0f}% ROE | -${abs(best['sl_usd']):.2f})\n\n"
                f"⏱️ <b>Est. Time:</b> ~{best['est_minutes']} min | <b>R:R:</b> 1:{best['rr_ratio']:.2f}\n"
                f"📈 <b>ADX:</b> {best['adx_5m']:.1f}/{best['adx_15m']:.1f} | <b>RVOL:</b> {best['rvol']:.2f}x | <b>Taker:</b> {best['taker_pct']:.1f}%"
            )
            send_telegram_message(tg_msg)
else:
    st.info("🔍 Scanning all 6 pairs — waiting for 4-TF trend + volume + 5m/15m candlestick confirmation.")

# ==========================================================
# 7. LIVE 6-COIN MATRIX TABLE & RECENT SIGNAL LOG
# ==========================================================
st.subheader("📊 Live 6-Coin Scanner Matrix")

rows = []
for r in all_results:
    rows.append({
        "Pair": r["symbol"],
        "Status": "✅ ACTIVE" if r.get("passed") else "⏳ FILTERED",
        "Trend": r.get("direction", "—"),
        "Candle Trigger": r.get("pattern", "—"),
        "Score": r.get("score", 0.0),
        "Reason / Gate": r.get("reason", ""),
    })

st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

if st.session_state.signal_history:
    st.subheader("📜 Session Signal Log")
    st.dataframe(pd.DataFrame(st.session_state.signal_history), use_container_width=True, hide_index=True)
