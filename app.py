# ==============================================================================
# APP.PY — PART 1 OF 2
# 1H-4H SWING SCANNER DASHBOARD (NON-BLOCKING COUNTDOWN & INSTANT SIDEBAR)
# ==============================================================================

from datetime import datetime, timedelta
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
TG_API_HOST = "https://" + "api." + "telegram.org"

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
    url = f"{TG_API_HOST}/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML"}
    try:
        resp = requests.post(url, json=payload, timeout=8)
        if resp.status_code == 200:
            return True, "Sent"
        return False, f"HTTP {resp.status_code}: {resp.text[:120]}"
    except Exception as exc:
        return False, str(exc)

def play_chime():
    sound_url = "https://" + "https://google.com"
    st.markdown(
        f"""
        <audio autoplay>
          <source src="{sound_url}" type="audio/ogg">
        </audio>
        """,
        unsafe_allow_html=True,
    )

# Session state defaults
defaults = {
    "alerted_keys": set(),
    "last_scan_df": pd.DataFrame(),
    "last_btc_regime": {"summary": "Not scanned yet", "bias": "NEUTRAL"},
    "last_scan_time": "Never",
    "next_scan_dt": None,
    "force_rescan": False,
    "last_scanned_coins": [],
    "last_min_score": 75,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ==============================================================================
# SIDEBAR CONFIGURATION
# ==============================================================================
with st.sidebar:
    st.header("⚙️ 1H–4H Swing Settings")

    base_selected = st.multiselect(
        "Default Watchlist",
        options=DEFAULT_SWING_COINS,
        default=DEFAULT_SWING_COINS,
    )

    custom_coins_raw = st.text_input(
        "➕ Add Custom Coins (press Enter to scan)",
        value="",
        placeholder="e.g. LINK, TONUSDT, AAVE",
        help="Type symbols like LINK or LINKUSDT separated by commas and press Enter.",
    )

    custom_list = []
    if custom_coins_raw.strip():
        for raw_item in custom_coins_raw.split(","):
            sym = raw_item.strip().upper()
            if sym:
                if not sym.endswith("USDT"):
                    sym = f"{sym}USDT"
                if sym not in base_selected and sym not in custom_list:
                    custom_list.append(sym)

    selected_coins = list(base_selected) + custom_list
    if custom_list:
        st.caption(f"✅ Active Custom Coins: **{', '.join(custom_list)}**")

    leverage = st.selectbox(
        "Isolated Leverage",
        options=[10, 15, 20],
        index=2,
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
        margin_usd = float(
            st.number_input("Custom Margin ($)", min_value=5.0, max_value=5000.0, value=25.0, step=5.0)
        )

    min_score = st.slider(
        "Minimum Signal Score",
        min_value=70,
        max_value=95,
        value=75,
        step=1,
        help="75 catches daily 1H+4H+1D setups; 80+ requires pattern or high-volume confirmation.",
    )

    auto_refresh = st.toggle("Auto-Scan Every 5 Minutes (24/7 Swing)", value=True)
    enable_tg = st.toggle("Send Telegram Alerts", value=True)
    enable_sound = st.toggle("Browser Audio Chime", value=True)

    st.divider()
    if st.button("🔔 Send Test Telegram Alert", width="stretch"):
        ok, msg = send_telegram_message(
            f"✅ <b>1H–4H Swing Bot Connected</b>\n"
            f"Time (PKT): {get_pkt_now().strftime('%I:%M %p')}\n"
            f"Mode: {leverage}x Isolated | Margin: ${margin_usd:.0f}"
        )
        if ok:
            st.success("Test alert delivered to Telegram!")
        else:
            st.error(f"Telegram failed: {msg}")

    if st.button("🔄 Reset Alert Memory", width="stretch"):
        st.session_state.alerted_keys = set()
        st.info("Alert memory cleared.")
# ==============================================================================
# ==============================================================================
# ==============================================================================
# APP.PY — PART 2 OF 2
# CONTINUOUS HUNTING WHEN 0 SIGNALS | 5-MIN REST ONLY AFTER SIGNAL CAUGHT
# ==============================================================================

HUNT_INTERVAL_SEC = 15       # Fast continuous scan interval when 0 signals
SIGNAL_REST_MINUTES = 5      # 5-minute cooldown rest after catching a signal

def fmt_price(val: float) -> str:
    if val >= 100:
        return f"{val:.2f}"
    if val >= 1:
        return f"{val:.4f}"
    if val >= 0.01:
        return f"{val:.5f}"
    return f"{val:.7f}"

def trigger_scan(status_box=None):
    if not selected_coins:
        st.warning("Select at least one coin or add a custom symbol in the sidebar.")
        return

    if status_box is not None:
        status_box.warning(
            f"🔄 **SCANNING NOW...** Fetching live 1H, 4H & 1D candles across {len(selected_coins)} coins..."
        )

    df_res, btc_info = run_swing_scanner(
        coins=selected_coins,
        leverage=leverage,
        margin_usd=margin_usd,
        min_score=min_score,
    )

    now_pkt = get_pkt_now()
    st.session_state.last_scan_df = df_res
    st.session_state.last_btc_regime = btc_info
    st.session_state.last_scan_time = now_pkt.strftime("%I:%M:%S %p PKT")
    st.session_state.last_scanned_coins = list(selected_coins)
    st.session_state.last_min_score = int(min_score)

    active_df = df_res[df_res["status"] == "ACTIVE SIGNAL"] if not df_res.empty else pd.DataFrame()
    has_signal = not active_df.empty
    st.session_state.has_active_signal = has_signal

    # Rest 5 minutes ONLY if a signal was caught; otherwise keep hunting every 15s
    if has_signal:
        st.session_state.next_scan_dt = now_pkt + timedelta(minutes=SIGNAL_REST_MINUTES)
    else:
        st.session_state.next_scan_dt = now_pkt + timedelta(seconds=HUNT_INTERVAL_SEC)

    if status_box is not None:
        status_box.empty()

    if has_signal:
        new_alert_fired = False
        hour_bucket = now_pkt.strftime("%Y%m%d_%H")

        for _, row in active_df.iterrows():
            dedup_key = f"{row['symbol']}_{row['side']}_{row['setup']}_{hour_bucket}"
            if dedup_key not in st.session_state.alerted_keys:
                st.session_state.alerted_keys.add(dedup_key)
                new_alert_fired = True

                if enable_tg:
                    side_icon = "🟢 LONG" if row["side"] == "LONG" else "🔴 SHORT"
                    tg_msg = (
                        f"🚨 <b>1H DATA-DRIVEN SIGNAL ({leverage}x ISOLATED)</b>\n"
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
                        f"🕒 {now_pkt.strftime('%I:%M %p PKT')}"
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
    f"Target: **Dynamic Data-Driven (~1H)** | Local Time: **{pkt_now.strftime('%I:%M:%S %p PKT')}**"
)

col_btn, col_btc, col_status = st.columns([1.1, 1.5, 2.2])
with col_btn:
    scan_clicked = st.button("🔍 Scan Now", type="primary", width="stretch")

with col_status:
    status_placeholder = st.empty()

coins_changed = selected_coins != st.session_state.last_scanned_coins
score_changed = int(min_score) != int(st.session_state.last_min_score)

if (
    scan_clicked
    or st.session_state.force_rescan
    or coins_changed
    or score_changed
    or (st.session_state.last_scan_df.empty and selected_coins)
):
    st.session_state.force_rescan = False
    trigger_scan(status_placeholder)

btc_reg = st.session_state.last_btc_regime
with col_btc:
    st.info(f"**Macro Guard:** {btc_reg.get('summary', 'Ready')}")

@st.fragment(run_every=1 if auto_refresh else None)
def render_live_timer():
    if not auto_refresh:
        st.error(f"⏸️ **AUTO-SCAN PAUSED** | Last Scan: `{st.session_state.last_scan_time}`")
        return

    if st.session_state.next_scan_dt is None:
        st.session_state.next_scan_dt = get_pkt_now() + timedelta(seconds=HUNT_INTERVAL_SEC)

    remaining = int((st.session_state.next_scan_dt - get_pkt_now()).total_seconds())
    if remaining <= 0:
        st.session_state.force_rescan = True
        st.warning("🔄 **SCANNING NOW...** Fetching fresh market data...")
        st.rerun(scope="app")

    mins, secs = divmod(remaining, 60)
    next_str = st.session_state.next_scan_dt.strftime("%I:%M:%S %p PKT")

    if st.session_state.get("has_active_signal", False):
        st.success(
            f"✅ **SIGNAL CAUGHT — 5-MIN REST:** `{mins}m {secs:02d}s` left | Last: `{st.session_state.last_scan_time}` → Next: **{next_str}**"
        )
    else:
        st.info(
            f"🔎 **HUNTING (0 Signals):** Next scan in `{secs}s` | Last: `{st.session_state.last_scan_time}` → Next: **{next_str}**"
        )

with col_status:
    render_live_timer()

df_display = st.session_state.last_scan_df

if not df_display.empty:
    active_signals = df_display[df_display["status"] == "ACTIVE SIGNAL"]

    st.subheader(f"🔥 Active Swing Signals ({len(active_signals)})")
    if active_signals.empty:
        st.info("No coins meet the 1H–4H swing criteria right now. Continuously hunting Pullbacks, Break-Retests, Squeezes, Sweeps & Reversals...")
    else:
        for _, sig in active_signals.iterrows():
            side_badge = "🟢 LONG" if sig["side"] == "LONG" else "🔴 SHORT"
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([1.3, 1.0, 1.2, 1.2])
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
    st.subheader(f"📊 Full {len(df_display)}-Coin 1H–4H Market Matrix")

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
    st.dataframe(table_df[show_cols], width="stretch", hide_index=True)
