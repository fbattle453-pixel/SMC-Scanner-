import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import requests
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from engine import (
    DEFAULT_SWING_COINS,
    get_pkt_window_status,
    run_swing_scanner,
)

# ==============================================================================
# PAGE CONFIG & SESSION STATE
# ==============================================================================
st.set_page_config(
    page_title="1H–4H Swing & Breakout Scanner",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

PKT_TZ = ZoneInfo("Asia/Karachi")


def get_pkt_now() -> datetime:
    return datetime.now(PKT_TZ)


if "last_scan_df" not in st.session_state:
    st.session_state.last_scan_df = pd.DataFrame()
if "last_btc_regime" not in st.session_state:
    st.session_state.last_btc_regime = {
        "bias": "NEUTRAL",
        "live_surge": "NONE",
        "summary": "Waiting for first scan...",
    }
if "last_scan_time" not in st.session_state:
    st.session_state.last_scan_time = "Never"
if "next_scan_dt" not in st.session_state:
    st.session_state.next_scan_dt = get_pkt_now()
if "alerted_keys" not in st.session_state:
    st.session_state.alerted_keys = set()
if "custom_coins" not in st.session_state:
    st.session_state.custom_coins = []
if "last_scanned_coins" not in st.session_state:
    st.session_state.last_scanned_coins = []
if "last_min_score" not in st.session_state:
    st.session_state.last_min_score = 68
if "force_rescan" not in st.session_state:
    st.session_state.force_rescan = False
if "has_active_signal" not in st.session_state:
    st.session_state.has_active_signal = False


# ==============================================================================
# TELEGRAM & SOUND ALERT HELPERS
# ==============================================================================
def get_telegram_credentials():
    token = ""
    chat_id = ""
    try:
        token = st.secrets.get("TELEGRAM_BOT_TOKEN", "") or st.secrets.get("TELEGRAM_TOKEN", "")
        chat_id = st.secrets.get("TELEGRAM_CHAT_ID", "")
    except Exception:
        pass
    return str(token).strip(), str(chat_id).strip()


def send_telegram_message(text: str) -> tuple[bool, str]:
    token, chat_id = get_telegram_credentials()
    if not token or not chat_id:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in Streamlit Secrets."
    base = "https://api." + "telegram.org/bot"
    url = base + token + "/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        r = requests.post(url, json=payload, timeout=8)
        if r.status_code == 200:
            return True, "Sent!"
        return False, f"Telegram API {r.status_code}: {r.text[:120]}"
    except Exception as e:
        return False, f"Request error: {e}"


def play_chime():
    components.html(
        """
        <script>
        try {
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const notes = [587.33, 880.00, 1174.66];
            notes.forEach((freq, idx) => {
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = 'triangle';
                osc.frequency.setValueAtTime(freq, ctx.currentTime + idx * 0.14);
                gain.gain.setValueAtTime(0.18, ctx.currentTime + idx * 0.14);
                gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + idx * 0.14 + 0.35);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(ctx.currentTime + idx * 0.14);
                osc.stop(ctx.currentTime + idx * 0.14 + 0.36);
            });
        } catch(e) {}
        </script>
        """,
        height=0,
    )


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Swing & Breakout Settings")

    st.markdown("### 🕒 PKT Trading Windows")
    st.info(
        "**Favorable High-Trust Windows:**\n"
        "• **02:05 PM – 03:15 PM PKT** (Post-London Open)\n"
        "• **08:05 PM – 09:30 PM PKT** (Post-US Open)\n"
        "• **Hourly Pause:** `:58` to `:04` (Candle Rollover)"
    )

    strict_pkt_lock = st.toggle(
        "Enforce Favorable PKT Windows Only",
        value=True,
        help="Automatically pauses auto-hunting outside favorable PKT windows and during :58–:04 hourly candle rollover.",
    )
    auto_refresh = st.toggle(
        "Live Auto-Hunt Engine",
        value=True,
        help="Hunts every 15s inside favorable PKT windows until a valid signal triggers, then rests 5m.",
    )

    st.divider()
    leverage = st.slider("Isolated Leverage", min_value=2, max_value=20, value=8, step=1)
    margin_usd = st.number_input("Margin per Trade ($)", min_value=10.0, max_value=50000.0, value=100.0, step=10.0)
    min_score = st.slider(
        "Min Signal Score",
        min_value=50,
        max_value=85,
        value=68,
        step=2,
        help="68+ recommended for high-probability 1H/4H swings & breakouts.",
    )

    st.divider()
    st.subheader("🪙 Watchlist Coins")
    new_coin = st.text_input("Add Pair (e.g. NEARUSDT)", "").strip().upper()
    if st.button("➕ Add Coin", width="stretch") and new_coin:
        if not new_coin.endswith("USDT"):
            new_coin += "USDT"
        if new_coin not in DEFAULT_SWING_COINS and new_coin not in st.session_state.custom_coins:
            st.session_state.custom_coins.append(new_coin)
            st.session_state.force_rescan = True

    all_coins = DEFAULT_SWING_COINS + st.session_state.custom_coins
    selected_coins = st.multiselect("Active Pairs to Scan", options=all_coins, default=all_coins)

    st.divider()
    st.subheader("🔔 Alerts")
    enable_tg = st.toggle("Send Telegram Alerts", value=True)
    enable_sound = st.toggle("Play Browser Sound", value=True)

    if st.button("📨 Send Test Telegram Alert", width="stretch"):
        now_str = get_pkt_now().strftime("%I:%M:%S %p PKT")
        ok, msg = send_telegram_message(
            f"✅ <b>1H–4H Swing Scanner Connected!</b>\n"
            f"Favorable Windows: 02:05–03:15 PM & 08:05–09:30 PM PKT\n"
            f"Time: {now_str}"
        )
        if ok:
            st.success("Test alert sent to Telegram!")
        else:
            st.error(msg)
# ==============================================================================
# SCANNER EXECUTION & TELEGRAM DISPATCH
# ==============================================================================
HUNT_INTERVAL_SEC = 15
SIGNAL_REST_MINUTES = 5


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
            f"🔄 **SCANNING NOW...** Evaluating closed 1H, 4H & 1D structure across {len(selected_coins)} coins..."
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
                        f"<b>Data-Driven TP:</b> <code>{fmt_price(row['tp'])}</code> (+{row['tp_pct']}% | +${row['est_profit']})\n"
                        f"<b>Data-Driven SL:</b> <code>{fmt_price(row['sl'])}</code> (-{row['sl_pct']}% | -${row['est_loss']})\n"
                        f"<b>Dynamic R:R:</b> {row['rr']}x | <b>Est. Hold:</b> {row['est_time']}\n"
                        f"<b>What's Next:</b> {row['forecast']}\n"
                        f"━━━━━━━━━━━━━━━\n"
                        f"<i>{row['note']}</i>\n"
                        f"🕒 {now_pkt.strftime('%I:%M %p PKT')}"
                    )
                    send_telegram_message(tg_msg)

        if new_alert_fired and enable_sound:
            play_chime()


# ==============================================================================
# MAIN DASHBOARD HEADER & PKT WINDOW STATUS
# ==============================================================================
pkt_now = get_pkt_now()
win_info = get_pkt_window_status(pkt_now)

st.title("📈 1H–4H Multi-Setup Swing Scanner")
st.caption(
    f"Mode: **{leverage}x Isolated** | Margin: **${margin_usd:.0f}** | "
    f"Favorable Windows: **{win_info['windows_text']}** | Local Time: **{pkt_now.strftime('%I:%M:%S %p PKT')}**"
)

if win_info["is_favorable"]:
    st.success(f"🟢 **{win_info['status_label']}:** {win_info['message']}")
elif win_info["is_rollover"]:
    st.warning(f"⏳ **{win_info['status_label']}:** {win_info['message']}")
else:
    st.error(f"🛑 **{win_info['status_label']}:** {win_info['message']}")

col_btn, col_btc, col_status = st.columns([1.1, 2.2, 1.7])
with col_btn:
    scan_clicked = st.button("🔍 Scan Now", type="primary", width="stretch")

with col_status:
    status_placeholder = st.empty()

coins_changed = selected_coins != st.session_state.last_scanned_coins
score_changed = int(min_score) != int(st.session_state.last_min_score)
can_auto_scan = win_info["is_favorable"] or (not strict_pkt_lock)

if (
    scan_clicked
    or (can_auto_scan and (st.session_state.force_rescan or coins_changed or score_changed))
    or (can_auto_scan and st.session_state.last_scan_df.empty and selected_coins)
):
    st.session_state.force_rescan = False
    trigger_scan(status_placeholder)

btc_reg = st.session_state.last_btc_regime
with col_btc:
    st.info(f"**Macro Guard:** {btc_reg.get('summary', 'Ready')}")


@st.fragment(run_every=1 if auto_refresh else None)
def render_live_timer():
    now_tick = get_pkt_now()
    w_tick = get_pkt_window_status(now_tick)

    if not auto_refresh:
        st.error(f"⏸️ **AUTO-SCAN PAUSED** | Last Scan: `{st.session_state.last_scan_time}`")
        return

    if strict_pkt_lock and not w_tick["is_favorable"]:
        st.warning(
            f"🔒 **AUTO-HUNT LOCKED ({w_tick['status_label']})** | "
            f"Click 'Scan Now' to override or toggle off lock in sidebar | Last: `{st.session_state.last_scan_time}`"
        )
        return

    remaining = int((st.session_state.next_scan_dt - now_tick).total_seconds())
    if remaining <= 0:
        st.session_state.force_rescan = True
        st.rerun(scope="app")

    if st.session_state.has_active_signal:
        mins, secs = divmod(remaining, 60)
        st.success(
            f"✅ **SIGNAL ACTIVE** — Resting `{mins:02d}:{secs:02d}` before re-check | "
            f"Last: `{st.session_state.last_scan_time}`"
        )
    else:
        st.info(
            f"🎯 **HUNTING IN WINDOW** — Next scan in `{remaining}s` | "
            f"Last: `{st.session_state.last_scan_time}`"
        )


render_live_timer()
st.divider()
# ==============================================================================
# ACTIVE SIGNAL CARDS (DATA-DRIVEN TARGETS & NEXT-MOVE FORECAST)
# ==============================================================================
df_display = st.session_state.last_scan_df

if df_display.empty:
    st.info(
        "No scan results yet. Auto-hunt will run automatically during favorable PKT windows "
        "(**02:05 PM – 03:15 PM** and **08:05 PM – 09:30 PM PKT**), or click **🔍 Scan Now** to test immediately."
    )
else:
    active_signals = df_display[df_display["status"] == "ACTIVE SIGNAL"]
    watchlist_signals = df_display[df_display["status"] == "WATCHLIST"]

    st.subheader(f"🚨 High-Probability Active Signals ({len(active_signals)})")

    if active_signals.empty:
        st.caption(
            f"No coin currently meets the **{min_score}+** score threshold on closed 1H/4H candles. "
            "Check Near-Miss Watchlist or Market Matrix below."
        )
    else:
        cols = st.columns(min(len(active_signals), 2))
        for idx, (_, row) in enumerate(active_signals.iterrows()):
            card_col = cols[idx % 2]
            is_long = row["side"] == "LONG"
            badge = "🟢 LONG" if is_long else "🔴 SHORT"

            with card_col:
                with st.container(border=True):
                    c1, c2 = st.columns([2.2, 1.3])
                    with c1:
                        st.markdown(f"### {row['symbol']} — {badge}")
                        st.caption(f"Setup: **{row['setup']}** | Patterns: **{row['patterns']}**")
                    with c2:
                        st.metric("Signal Score", f"{row['score']}/100", f"{row['rr']}x R:R")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Entry Price", fmt_price(row["price"]))
                    m2.metric(
                        "Data-Driven TP",
                        fmt_price(row["tp"]),
                        f"+{row['tp_pct']}% (+${row['est_profit']})",
                    )
                    m3.metric(
                        "Data-Driven SL",
                        fmt_price(row["sl"]),
                        f"-{row['sl_pct']}% (-${row['est_loss']})",
                        delta_color="inverse",
                    )

                    st.info(f"🔮 **What's Possible Next:** {row['forecast']}")
                    st.caption(
                        f"Est. Hold: **{row['est_time']}** | RVOL: **{row['rvol']}x** | "
                        f"ADX: **{row['adx']}** | RSI: **{row['rsi']}**  \n"
                        f"_{row['note']}_"
                    )

    if not watchlist_signals.empty:
        with st.expander(f"👀 Near-Miss Watchlist (Forming Setups Below {min_score} Score — {len(watchlist_signals)})", expanded=False):
            for _, wrow in watchlist_signals.iterrows():
                st.markdown(
                    f"**{wrow['symbol']}** ({wrow['side']} | `{wrow['setup']}` | Score: **{wrow['score']}**) — "
                    f"Patterns: `{wrow['patterns']}` | {wrow['forecast']}"
                )

    st.divider()
    st.subheader("📊 Full Market Matrix & Next-Move Outlook")

    table_df = df_display.copy()
    table_df["Entry"] = table_df["price"].apply(lambda x: fmt_price(x) if x > 0 else "-")
    table_df["TP (Target)"] = table_df.apply(
        lambda r: f"{fmt_price(r['tp'])} (+{r['tp_pct']}%)" if r["tp"] > 0 else "-", axis=1
    )
    table_df["SL (Stop)"] = table_df.apply(
        lambda r: f"{fmt_price(r['sl'])} (-{r['sl_pct']}%)" if r["sl"] > 0 else "-", axis=1
    )
    table_df["R:R"] = table_df["rr"].apply(lambda x: f"{x}x" if x > 0 else "-")

    show_cols = [
        "symbol",
        "status",
        "side",
        "setup",
        "patterns",
        "score",
        "Entry",
        "TP (Target)",
        "SL (Stop)",
        "R:R",
        "est_time",
        "forecast",
    ]
    rename_map = {
        "symbol": "Pair",
        "status": "Status",
        "side": "Side",
        "setup": "Setup",
        "patterns": "Candle Patterns",
        "score": "Score",
        "est_time": "Est. Hold",
        "forecast": "Possible Next Move (Data Analysis)",
    }

    st.dataframe(
        table_df[show_cols].rename(columns=rename_map),
        width="stretch",
        hide_index=True,
    )
