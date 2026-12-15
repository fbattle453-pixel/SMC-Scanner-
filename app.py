import time
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import streamlit as st
from engine import (
    SYMBOLS,
    DEFAULT_MARGIN,
    DEFAULT_LEVERAGE,
    run_six_coin_scan,
)

# ==========================================================
# 1. PAGE CONFIG & SESSION STATE
# ==========================================================
st.set_page_config(
    page_title="6-Coin 30x Isolated Pro Scanner",
    page_icon="⚡",
    layout="wide",
)

PKT_TZ = timezone(timedelta(hours=5))

if "scanner_active" not in st.session_state:
    st.session_state.scanner_active = True
if "last_alert_key" not in st.session_state:
    st.session_state.last_alert_key = ""
if "last_scan_data" not in st.session_state:
    st.session_state.last_scan_data = None

# ==========================================================
# 2. TELEGRAM ALERT HELPER
# ==========================================================
def send_telegram_message(text: str) -> tuple[bool, str]:
    token = st.secrets.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = st.secrets.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in Streamlit Secrets."
    url = f"https://telegram.org{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
            timeout=6,
        )
        if resp.status_code == 200:
            return True, "Telegram alert delivered!"
        return False, f"Telegram HTTP {resp.status_code}: {resp.text[:120]}"
    except Exception as exc:
        return False, f"Telegram error: {exc}"

def format_signal_telegram(sig: dict, margin: float, leverage: int, pkt_str: str) -> str:
    side_emoji = "🟢" if sig["direction"] == "LONG" else "🔴"
    return (
        f"{side_emoji} <b>#1 BEST SIGNAL: {sig['symbol']} — {sig['direction']}</b>\n"
        f"⚡ <b>Mode:</b> {leverage}x Isolated (${margin:.0f} Margin)\n"
        f"📊 <b>Move Tier:</b> {sig['move_tier']} (Score: {sig['score']}/100)\n\n"
        f"🎯 <b>Entry:</b> <code>{sig['entry']:.4f}</code>\n"
        f"✅ <b>Take Profit (100%):</b> <code>{sig['tp']:.4f}</code> (+{sig['tp_pct']:.2f}% | +${sig['tp_usd']:.2f} | +{sig['tp_roe']:.0f}% ROE)\n"
        f"🛑 <b>Stop Loss (Isolated):</b> <code>{sig['sl']:.4f}</code> (-{sig['sl_pct']:.2f}% | -${abs(sig['sl_usd']):.2f} | {sig['sl_roe']:.0f}% ROE)\n\n"
        f"⚖️ <b>R:R Ratio:</b> 1:{sig['rr_ratio']:.2f} | ⏱ <b>Est. Time:</b> ~{sig['est_minutes']} mins\n"
        f"📈 <b>ADX (5m/15m):</b> {sig['adx_5m']:.1f}/{sig['adx_15m']:.1f} | <b>RVOL:</b> {sig['rvol']:.2f}x | <b>Taker:</b> {sig['taker_pct']:.1f}%\n"
        f"🕒 <b>PKT Time:</b> {pkt_str}"
    )

# ==========================================================
# 3. SIDEBAR: 30X ISOLATED CONTROLS, STOP BUTTON & SCHEDULE
# ==========================================================
with st.sidebar:
    st.markdown("## ⚙️ 30x Isolated Controls")

    # Prominent Start / Stop Scanner Control
    if st.session_state.scanner_active:
        st.success("🟢 **Scanner Status: RUNNING (Every 15s)**")
        if st.button("⏹️ Stop Scanner", use_container_width=True, type="primary"):
            st.session_state.scanner_active = False
            st.rerun()
    else:
        st.error("🔴 **Scanner Status: STOPPED / PAUSED**")
        if st.button("▶️ Start Live Scanner", use_container_width=True, type="primary"):
            st.session_state.scanner_active = True
            st.rerun()

    st.divider()

    margin = st.number_input(
        "Isolated Margin ($ USDT)",
        min_value=5.0,
        max_value=5000.0,
        value=float(DEFAULT_MARGIN),
        step=5.0,
    )
    leverage = st.selectbox(
        "Leverage (Isolated)",
        options=[20, 30],
        index=1,
    )
    pos_size = margin * leverage
    liq_dist = (1.0 / leverage) * 100.0
    st.caption(f"Position Size: **${pos_size:,.0f} USDT** | Est. Liq Distance: **~{liq_dist:.2f}%**")

    st.divider()

    use_shield = st.toggle("🛡️ PKT Whipsaw & Rollover Shield", value=True)
    send_tg = st.toggle("📲 Send #1 Signal to Telegram", value=True)

    if st.button("🔔 Send Test Telegram Alert", use_container_width=True):
        now_test = datetime.now(PKT_TZ).strftime("%I:%M:%S %p PKT")
        ok, msg = send_telegram_message(
            f"✅ <b>6-Coin 30x Isolated Scanner Connected!</b>\n"
            f"Preset: <b>${margin:.0f} Isolated @ {leverage}x</b>\n"
            f"Time: {now_test}"
        )
        if ok:
            st.success(msg)
        else:
            st.error(msg)

    st.divider()

    # Bold Best Practical Routine Box in Sidebar
    st.markdown("### 🕒 Best Practical Routine")
    st.info(
        "• **Prime Window to Watch:** Focus on **01:00 PM – 07:10 PM PKT** and **07:50 PM – 12:00 AM PKT**—that is when **80%+** of your high-probability 30x setups will trigger.\n\n"
        "• **Best Day of the Week:** **Tuesday through Friday** produce significantly more signals than Saturday–Monday morning due to institutional futures volume."
    )
# ==========================================================
# 4. PKT CLOCK & SESSION SHIELD CHECK
# ==========================================================
now_pkt = datetime.now(PKT_TZ)
pkt_time_str = now_pkt.strftime("%I:%M:%S %p PKT")
pkt_day_str = now_pkt.strftime("%A")
hhmm = now_pkt.hour * 100 + now_pkt.minute

in_us_open_whipsaw = 1915 <= hhmm <= 1945      # 07:15 PM - 07:45 PM PKT
in_daily_rollover = 450 <= hhmm <= 515        # 04:50 AM - 05:15 AM PKT
shield_blocked = use_shield and (in_us_open_whipsaw or in_daily_rollover)

# ==========================================================
# 5. MAIN HEADER & BOLD ROUTINE BANNER
# ==========================================================
st.title("⚡ 6-Coin 30x Isolated Institutional Scanner")
st.caption(f"Scanning: **{', '.join(SYMBOLS)}** | Mode: **${margin:.0f} Isolated @ {leverage}x** | Only #1 Best Setup Fires")

st.markdown(
    "> **Best Practical Routine for Your Setup:**  \n"
    "> • **Prime Window to Watch:** Focus on **01:00 PM – 07:10 PM PKT** and **07:50 PM – 12:00 AM PKT**—that is when **80%+** of your high-probability 30x setups will trigger.  \n"
    "> • **Best Day of the Week:** **Tuesday through Friday** produce significantly more signals than Saturday–Monday morning due to institutional futures volume."
)

# ==========================================================
# 6. RUN SCAN OR SHOW PAUSED STATE
# ==========================================================
if not st.session_state.scanner_active:
    st.warning("⏹️ **Scanner is currently STOPPED.** Click **▶️ Start Live Scanner** in the left sidebar whenever you want to resume live 15-second scanning.")
    scan_data = st.session_state.last_scan_data
elif shield_blocked:
    reason_txt = "US-Open Whipsaw Window (07:15 PM – 07:45 PM PKT)" if in_us_open_whipsaw else "Daily Funding/Rollover Window (04:50 AM – 05:15 AM PKT)"
    st.warning(f"🛡️ **PKT Shield Active ({pkt_time_str}):** Pausing new 30x entries during **{reason_txt}**.")
    scan_data = st.session_state.last_scan_data
else:
    with st.spinner("Scanning 6 pairs across 7 institutional data layers..."):
        scan_data = run_six_coin_scan(margin=margin, leverage=leverage)
        st.session_state.last_scan_data = scan_data

if scan_data:
    btc = scan_data["btc_status"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("PKT Clock", pkt_time_str, pkt_day_str)
    m2.metric("BTC Master Filter", f"${btc['btc_price']:,.1f}", btc["reason"])
    m3.metric("Scanner State", "ACTIVE (15s)" if st.session_state.scanner_active else "STOPPED", f"{scan_data['scan_seconds']}s scan")
    m4.metric("Risk Preset", f"${margin:.0f} @ {leverage}x", f"${pos_size:,.0f} Notional")

    st.divider()

    best = scan_data["best_signal"]
    if best and st.session_state.scanner_active and not shield_blocked:
        side_icon = "🟢" if best["direction"] == "LONG" else "🔴"
        st.subheader(f"{side_icon} #1 BEST SIGNAL DETECTED: {best['symbol']} — {best['direction']}")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Entry Price", f"{best['entry']:.4f}", f"Score: {best['score']}/100")
        c2.metric("Take Profit (100%)", f"{best['tp']:.4f}", f"+{best['tp_pct']:.2f}% (+${best['tp_usd']:.2f} | +{best['tp_roe']:.0f}% ROE)")
        c3.metric("Stop Loss (Isolated)", f"{best['sl']:.4f}", f"-{best['sl_pct']:.2f}% (-${abs(best['sl_usd']):.2f} | {best['sl_roe']:.0f}% ROE)")
        c4.metric("Expected Move Tier", best["move_tier"], f"R:R 1:{best['rr_ratio']:.2f}")
        c5.metric("Est. Target Time", f"~{best['est_minutes']} mins", f"RVOL {best['rvol']:.2f}x")

        alert_key = f"{best['symbol']}_{best['direction']}_{round(best['entry'], 3)}"
        if send_tg and alert_key != st.session_state.last_alert_key:
            ok, tg_status = send_telegram_message(format_signal_telegram(best, margin, leverage, pkt_time_str))
            if ok:
                st.session_state.last_alert_key = alert_key
                st.toast(f"📲 Sent #1 Signal ({best['symbol']} {best['direction']}) to Telegram!")
            else:
                st.warning(tg_status)
    else:
        st.info("⏳ **No High-Probability Setup Right Now.** Waiting for all 7 institutional data layers to align on at least one of the 6 coins.")

    st.divider()
    st.subheader("📊 Live 6-Coin 7-Layer Filter Status")

    rows = []
    for r in scan_data["all_results"]:
        rows.append({
            "Pair": r["symbol"],
            "Status": "🟢 READY" if r["passed"] else "🔴 FILTERED",
            "Side": r.get("direction", "—"),
            "Move Tier": r.get("move_tier", "—"),
            "Dynamic TP %": f"+{r['tp_pct']:.2f}%" if r["passed"] else "—",
            "Dynamic SL %": f"-{r['sl_pct']:.2f}%" if r["passed"] else "—",
            "Score": r["score"],
            "Filter Reason": r["reason"],
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ==========================================================
# 7. AUTO-REFRESH LOOP (ONLY WHEN SCANNER IS ACTIVE)
# ==========================================================
if st.session_state.scanner_active:
    time.sleep(15)
    st.rerun()
