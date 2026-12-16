# ==============================================================================
# APP.PY — PART 1 OF 2
# 1H-4H SWING SCANNER DASHBOARD (20X ISOLATED | 1.8% - 4.5% TARGETS)
# ==============================================================================

import time
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
import pandas as pd
import streamlit as st

from engine import DEFAULT_SWING_COINS, run_swing_scanner

st.set_page_config(
    page_title="1H-4H Swing Scanner (20x Isolated)",
    page_icon="📈",
    layout="wide",
)

PKT_TZ = ZoneInfo("Asia/Karachi")


def get_pkt_now() -> datetime:
    return datetime.now(PKT_TZ)


def get_telegram_creds() -> tuple[str, str]:
    token = st.secrets.get("TELEGRAM_BOT_TOKEN", "") or st.secrets.get("TELEGRAM_TOKEN", "")
    chat_id = st.secrets.get("TELEGRAM_CHAT_ID", "")
    return str(token).strip(), str(chat_id).strip()


def send_telegram_message(text: str) -> tuple[bool, str]:
    token, chat_id = get_telegram_creds()
    if not token or not chat_id:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in secrets."
    url = f"https://telegram.org{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML"}
    try:
        resp = requests.post(url, json=payload, timeout=8)
        if resp.status_code == 200:
            return True, "Sent"
        return False, f"HTTP {resp.status_code}: {resp.text[:120]}"
    except Exception as exc:
        return False, str(exc)


def play_chime():
    st.markdown(
        """
        <audio autoplay>
          <source src="https://google.com" type="audio/ogg">
        </audio>
        """,
        unsafe_allow_html=True,
    )


# Session state defaults
if "alerted_keys" not in st.session_state:
    st.session_state.alerted_keys = set()
if "last_scan_df" not in st.session_state:
    st.session_state.last_scan_df = pd.DataFrame()
if "last_btc_regime" not in st.session_state:
    st.session_state.last_btc_regime = {"summary": "Not scanned yet", "bias": "NEUTRAL"}
if "last_scan_time" not in st.session_state:
    st.session_state.last_scan_time = "Never"


# ==============================================================================
# SIDEBAR CONFIGURATION
# ==============================================================================
with st.sidebar:
    st.header("⚙️ 1H–4H Swing Settings")

    selected_coins = st.multiselect(
        "Watchlist (12 High-Movement Coins)",
        options=DEFAULT_SWING_COINS,
        default=DEFAULT_SWING_COINS,
    )

    leverage = st.selectbox(
        "Isolated Leverage",
        options=[10, 15, 20],
        index=2,  # Default 20x
    )

    margin_preset = st.radio(
        "Margin per Trade (USDT)",
        options=["$20", "$50", "Custom"],
        horizontal=True,
        index=0,
    )
    if margin_preset == "$20":
        margin_usd = 20.0
    elif margin_preset == "$50":
        margin_usd = 50.0
    else:
        margin_usd = float(st.number_input("Custom Margin ($)", min_value=5.0, max_value=5000.0, value=25.0, step=5.0))

    min_score = st.slider(
        "Minimum Signal Score",
        min_value=70,
        max_value=95,
        value=75,
        step=1,
        help="75 catches daily 1H+4H+1D setups; 82+ requires pattern or high-volume confirmation.",
    )

    auto_refresh = st.toggle("Auto-Scan Every 5 Minutes (24/7 Swing)", value=True)
    enable_tg = st.toggle("Send Telegram Alerts", value=True)
    enable_sound = st.toggle("Browser Audio Chime", value=True)

    st.divider()
    if st.button("🔔 Send Test Telegram Alert", use_container_width=True):
        ok, msg = send_telegram_message(
            f"✅ <b>1H–4H Swing Bot Connected</b>\n"
            f"Time (PKT): {get_pkt_now().strftime('%I:%M %p')}\n"
            f"Mode: {leverage}x Isolated | Margin: ${margin_usd:.0f}"
        )
        if ok:
            st.success("Test alert delivered to Telegram!")
        else:
            st.error(f"Telegram failed: {msg}")

    if st.button("🔄 Reset Alert Memory", use_container_width=True):
        st.session_state.alerted_keys = set()
        st.info("Alert memory cleared.")

# ==============================================================================
# APP.PY — PART 2 OF 2
# DASHBOARD HEADER, ACTIVE SIGNAL CARDS, TELEGRAM ALERTS & 12-COIN MATRIX
# ==============================================================================


def fmt_price(val: float) -> str:
    if val >= 100:
        return f"{val:.2f}"
    if val >= 1:
        return f"{val:.4f}"
    if val >= 0.01:
        return f"{val:.5f}"
    return f"{val:.7f}"


def trigger_scan():
    if not selected_coins:
        st.warning("Select at least one coin in the sidebar.")
        return
    with st.spinner("Scanning 1H, 4H & 1D timeframes across selected coins..."):
        df_res, btc_info = run_swing_scanner(
            coins=selected_coins,
            leverage=leverage,
            margin_usd=margin_usd,
            min_score=min_score,
        )
    st.session_state.last_scan_df = df_res
    st.session_state.last_btc_regime = btc_info
    st.session_state.last_scan_time = get_pkt_now().strftime("%Y-%m-%d %I:%M:%S %p PKT")

    # Dispatch Telegram alerts for newly detected active signals
    if not df_res.empty:
        active_df = df_res[df_res["status"] == "ACTIVE SIGNAL"]
        new_alert_fired = False
        hour_bucket = get_pkt_now().strftime("%Y%m%d_%H")

        for _, row in active_df.iterrows():
            dedup_key = f"{row['symbol']}_{row['side']}_{row['setup']}_{hour_bucket}"
            if dedup_key not in st.session_state.alerted_keys:
                st.session_state.alerted_keys.add(dedup_key)
                new_alert_fired = True

                if enable_tg:
                    side_icon = "🟢 LONG" if row["side"] == "LONG" else "🔴 SHORT"
                    tg_msg = (
                        f"🚨 <b>1H–4H SWING SIGNAL ({leverage}x ISOLATED)</b>\n"
                        f"<b>Pair:</b> {row['symbol']} | {side_icon}\n"
                        f"<b>Setup:</b> [{row['setup']}] | Score: <b>{row['score']}/100</b>\n"
                        f"<b>Patterns:</b> {row['patterns']}\n"
                        f"━━━━━━━━━━━━━━━\n"
                        f"<b>Entry:</b> <code>{fmt_price(row['price'])}</code>\n"
                        f"<b>Take Profit (100%):</b> <code>{fmt_price(row['tp'])}</code> (+{row['tp_pct']}% | +${row['est_profit']})\n"
                        f"<b>Stop Loss:</b> <code>{fmt_price(row['sl'])}</code> (-{row['sl_pct']}% | -${row['est_loss']})\n"
                        f"<b>R:R:</b> {row['rr']}x | <b>Est. Hold:</b> {row['est_time']}\n"
                        f"━━━━━━━━━━━━━━━\n"
                        f"<i>{row['note']}</i>\n"
                        f"🕒 {get_pkt_now().strftime('%I:%M %p PKT')}"
                    )
                    send_telegram_message(tg_msg)

        if new_alert_fired and enable_sound:
            play_chime()


# ==============================================================================
# MAIN DASHBOARD LAYOUT
# ==============================================================================
pkt_now = get_pkt_now()
st.title("📈 1H–4H Multi-Setup Swing Scanner")
st.caption(
    f"Mode: **{leverage}x Isolated** | Margin: **${margin_usd:.0f}** | "
    f"Target: **1.8% – 4.5%** | Local Time: **{pkt_now.strftime('%I:%M:%S %p PKT')}**"
)

col_btn, col_btc, col_time = st.columns([1.2, 2.2, 1.6])
with col_btn:
    if st.button("🔍 Scan Now", type="primary", use_container_width=True):
        trigger_scan()

if st.session_state.last_scan_df.empty and selected_coins:
    trigger_scan()

btc_reg = st.session_state.last_btc_regime
with col_btc:
    st.info(f"**Macro Guard:** {btc_reg.get('summary', 'Ready')}")
with col_time:
    st.write(f"**Last Scan:** {st.session_state.last_scan_time}")

df_display = st.session_state.last_scan_df

if not df_display.empty:
    active_signals = df_display[df_display["status"] == "ACTIVE SIGNAL"]

    st.subheader(f"🔥 Active Swing Signals ({len(active_signals)})")
    if active_signals.empty:
        st.info("No coins meet the 1H–4H swing criteria right now. Watching Pullbacks, Break-Retests, Squeezes, Sweeps & Reversals...")
    else:
        for _, sig in active_signals.iterrows():
            border_color = "#16a34a" if sig["side"] == "LONG" else "#dc2626"
            side_badge = "🟢 LONG" if sig["side"] == "LONG" else "🔴 SHORT"
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([1.4, 1.4, 1.4, 1.8])
                with c1:
                    st.markdown(f"### {sig['symbol']} — {side_badge}")
                    st.markdown(f"**Setup:** `{sig['setup']}` | **Score:** `{sig['score']}/100`")
                    st.caption(f"Patterns: {sig['patterns']}")
                with c2:
                    st.metric("Entry Price", fmt_price(sig["price"]))
                    st.caption(f"1H RVOL: {sig['rvol']}x | 1H OI: {sig['oi_delta']:+.2f}%")
                with c3:
                    st.metric(
                        f"Take Profit (+{sig['tp_pct']}%)",
                        fmt_price(sig["tp"]),
                        delta=f"+${sig['est_profit']} ({leverage}x)",
                    )
                    st.caption(f"Est. Hold: {sig['est_time']} | R:R {sig['rr']}x")
                with c4:
                    st.metric(
                        f"Stop Loss (-{sig['sl_pct']}%)",
                        fmt_price(sig["sl"]),
                        delta=f"-${sig['est_loss']} Max Risk",
                        delta_color="inverse",
                    )
                    st.caption(sig["note"])

    st.divider()
    st.subheader("📊 Full 12-Coin 1H–4H Market Matrix")

    table_df = df_display.copy()
    table_df["price"] = table_df["price"].apply(lambda x: fmt_price(x) if x > 0 else "-")
    table_df["tp"] = table_df["tp"].apply(lambda x: fmt_price(x) if x > 0 else "-")
    table_df["sl"] = table_df["sl"].apply(lambda x: fmt_price(x) if x > 0 else "-")
    table_df["tp_pct"] = table_df["tp_pct"].apply(lambda x: f"+{x:.2f}%" if x > 0 else "-")
    table_df["sl_pct"] = table_df["sl_pct"].apply(lambda x: f"-{x:.2f}%" if x > 0 else "-")

    show_cols = [
        "symbol", "status", "side", "setup", "score",
        "price", "tp", "tp_pct", "sl", "sl_pct", "rr",
        "est_time", "patterns", "rvol", "note"
    ]
    st.dataframe(table_df[show_cols], use_container_width=True, hide_index=True)

# 5-minute auto-refresh loop for 1H-4H swing scanning
if auto_refresh:
    time.sleep(300)
    st.rerun()
