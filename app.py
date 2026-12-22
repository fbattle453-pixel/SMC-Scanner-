import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.graph_objects as go
import requests
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from engine import (
    DEFAULT_COINS,
    fetch_all_market_coins,
    fmt_price,
    run_smc_scanner,
)

# ==============================================================================
# PAGE CONFIG & COMPACT METRIC STYLING (SHOWS ALL DIGITS WITHOUT TRUNCATION)
# ==============================================================================
st.set_page_config(
    page_title="SMC Institutional Liquidity Scanner",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetricValue"] {
        font-size: 1.08rem !important;
        line-height: 1.28 !important;
        overflow-wrap: anywhere !important;
        white-space: normal !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.76rem !important;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.74rem !important;
        white-space: normal !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PKT_TZ = ZoneInfo("Asia/Karachi")

def get_pkt_now() -> datetime:
    return datetime.now(PKT_TZ)

if "smc_results" not in st.session_state:
    st.session_state.smc_results = []
if "last_scan_time" not in st.session_state:
    st.session_state.last_scan_time = "Never"
if "next_scan_dt" not in st.session_state:
    st.session_state.next_scan_dt = get_pkt_now()
if "alerted_keys" not in st.session_state:
    st.session_state.alerted_keys = set()
if "custom_coins" not in st.session_state:
    st.session_state.custom_coins = []
if "force_rescan" not in st.session_state:
    st.session_state.force_rescan = False
if "market_coins_cache" not in st.session_state:
    st.session_state.market_coins_cache = []
if "is_scanning_active" not in st.session_state:
    st.session_state.is_scanning_active = True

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
    url = "https://api." + f"telegram.org/bot{token}/sendMessage"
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
# SIDEBAR CONTROLS (SCALP / LONG-TERM MODE + FULL MARKET SCOPE)
# ==============================================================================
with st.sidebar:
    st.header("🏦 SMC Scanner Settings")

    trade_style = st.radio(
        "Trading Style Mode",
        options=[
            "⚡ Scalp Trading (15m)",
            "📊 Intraday SMC (1h)",
            "🌊 Swing / Long-Term (4h)",
        ],
        index=1,
    )

    if "Scalp" in trade_style:
        default_tf_idx, default_pivot, default_dist, default_rr = 1, 2, 1.5, 2.0
    elif "Swing" in trade_style:
        default_tf_idx, default_pivot, default_dist, default_rr = 2, 3, 3.0, 2.5
    else:
        default_tf_idx, default_pivot, default_dist, default_rr = 0, 2, 2.0, 2.0

    timeframe = st.selectbox("Execution Timeframe", options=["1h", "15m", "4h"], index=default_tf_idx)
    dir_choice = st.selectbox("Trade Direction Filter", options=["ALL (Long & Short)", "LONG Only", "SHORT Only"], index=0)
    direction_filter = "LONG" if "LONG Only" in dir_choice else ("SHORT" if "SHORT Only" in dir_choice else "ALL")

    pivot_lr = st.slider("Fractal Pivot Sensitivity", min_value=2, max_value=5, value=default_pivot)
    require_4h = st.toggle("Require 4H HTF Bias Alignment", value=True)
    min_rr = st.slider("Minimum R:R Ratio", min_value=1.5, max_value=4.0, value=default_rr, step=0.25)
    max_dist_pct = st.slider("Max Distance from Entry Zone (%)", min_value=0.5, max_value=5.0, value=default_dist, step=0.25)

    st.divider()
    st.subheader("🌐 Market Coverage")
    market_scope = st.selectbox(
        "Coins to Scan",
        options=[
            "Starter Watchlist (30 Coins — Fast)",
            "Top 100 Market Coins (24h Vol)",
            "Top 200 Market Coins (24h Vol)",
            "ALL Active Market Coins (~350+ Pairs)",
        ],
        index=1,
    )

    if "Starter" in market_scope:
        all_coins = DEFAULT_COINS + st.session_state.custom_coins
        selected_coins = st.multiselect("Active Watchlist", options=all_coins, default=all_coins)
    else:
        if not st.session_state.market_coins_cache:
            with st.spinner("Loading live market pairs..."):
                st.session_state.market_coins_cache = fetch_all_market_coins(limit=0)
        full_list = st.session_state.market_coins_cache
        if "Top 100" in market_scope:
            selected_coins = full_list[:100]
        elif "Top 200" in market_scope:
            selected_coins = full_list[:200]
        else:
            selected_coins = full_list
        st.caption(f"Scanning **{len(selected_coins)}** live USDT pairs across the market.")
        if st.button("🔄 Refresh Market Pair List", width="stretch"):
            st.session_state.market_coins_cache = fetch_all_market_coins(limit=0)
            st.rerun()

    st.divider()
    st.subheader("💰 Position & Risk Sizing")
    account_balance = st.number_input("Account Balance ($)", min_value=50.0, max_value=500000.0, value=500.0, step=50.0)
    risk_pct = st.slider("Max Risk per Trade (%)", min_value=0.5, max_value=5.0, value=2.0, step=0.5)
    margin_usd = st.number_input("Target Margin ($)", min_value=5.0, max_value=50000.0, value=20.0, step=5.0)
    leverage = st.slider("Leverage (x)", min_value=2, max_value=25, value=10, step=1)

        st.divider()
    st.subheader("⏱️ Auto-Scan & Alerts")
    auto_refresh = st.toggle("Live Auto-Scan", value=st.session_state.is_scanning_active)
    if auto_refresh != st.session_state.is_scanning_active:
        st.session_state.is_scanning_active = auto_refresh
        st.rerun()
    enable_tg = st.toggle("Send Telegram Alerts", value=True)
    alert_only_enter_now = st.toggle("Telegram Only on 'ENTER NOW'", value=False)
    enable_sound = st.toggle("Play Sound on New Setup", value=True)


    if st.button("📨 Send Test Telegram Alert", width="stretch"):
        ok, msg = send_telegram_message(
            f"✅ <b>SMC Liquidity Scanner Connected!</b>\n"
            f"Mode: {trade_style} | Scope: {len(selected_coins)} pairs\n"
            f"Time: {get_pkt_now().strftime('%I:%M:%S %p PKT')}"
        )
        if ok:
            st.success("Test alert sent!")
        else:
            st.error(msg)
# ==============================================================================
# SMC SCANNER EXECUTION & TELEGRAM DISPATCH
# ==============================================================================
SCAN_INTERVAL_SEC = 120 if len(selected_coins) > 120 else 60

def trigger_smc_scan(status_box=None):
    if not selected_coins:
        st.warning("Select at least one coin in the sidebar.")
        return

    if status_box is not None:
        status_box.warning(
            f"🔄 **SCANNING {len(selected_coins)} MARKET COINS ({timeframe.upper()})...** "
            "Analyzing BOS, Golden Pocket, FVG, OB, Vol PoC & Liquidity Sweeps..."
        )

    results = run_smc_scanner(
        coins=selected_coins,
        timeframe=timeframe,
        pivot_left_right=pivot_lr,
        require_4h_align=require_4h,
        min_rr=min_rr,
        max_dist_pct=max_dist_pct,
        margin_usd=margin_usd,
        leverage=leverage,
        risk_pct_balance=risk_pct,
        account_balance=account_balance,
        direction_filter=direction_filter,
    )

    now_pkt = get_pkt_now()
    st.session_state.smc_results = results
    st.session_state.last_scan_time = now_pkt.strftime("%I:%M:%S %p PKT")
    st.session_state.next_scan_dt = now_pkt + timedelta(seconds=SCAN_INTERVAL_SEC)

    if status_box is not None:
        status_box.empty()

    if results:
        new_alert = False
        bucket = now_pkt.strftime("%Y%m%d_%H")
        for item in results:
            is_enter_now = "ENTER NOW" in item["entry_status"]
            if alert_only_enter_now and not is_enter_now:
                continue

            dedup_key = f"{item['symbol']}_{item['timeframe']}_{item['direction']}_{round(item['entry'], 5)}_{bucket}"
            if dedup_key not in st.session_state.alerted_keys:
                st.session_state.alerted_keys.add(dedup_key)
                new_alert = True

                if enable_tg:
                    side_icon = "🟢 LONG" if item["direction"] == "LONG" else "🔴 SHORT"
                    tg_msg = (
                        f"🏦 <b>SMC LIQUIDITY SETUP ({item['timeframe']})</b>\n"
                        f"<b>Pair:</b> {item['symbol']} | {side_icon}\n"
                        f"<b>Status:</b> {item['entry_status']}\n"
                        f"<b>Confluences:</b> {item['confluences']} (Score: <b>{item['score']}/100</b>)\n"
                        f"<b>4H Bias:</b> {item['bias_4h']}\n"
                        f"━━━━━━━━━━━━━━━\n"
                        f"<b>Live Price:</b> <code>{fmt_price(item['live_price'])}</code>\n"
                        f"<b>SMC Entry:</b> <code>{fmt_price(item['entry'])}</code>\n"
                        f"<b>Stop Loss:</b> <code>{fmt_price(item['sl'])}</code> (-${item['est_loss']})\n"
                        f"<b>Take Profit:</b> <code>{fmt_price(item['tp'])}</code> (+{item['tp_move_pct']}% | +${item['est_profit']})\n"
                        f"<b>Target Liquidity:</b> {item['tp_label']}\n"
                        f"<b>R:R:</b> {item['rr']}x | <b>Est. Time:</b> {item['est_time']}\n"
                        f"━━━━━━━━━━━━━━━\n"
                        f"<i>{item['when_to_enter']}</i>\n"
                        f"🕒 {now_pkt.strftime('%I:%M %p PKT')}"
                    )
                    send_telegram_message(tg_msg)

        if new_alert and enable_sound:
            play_chime()

# ==============================================================================
# HEADER, START/STOP BUTTONS & AUTO-SCAN TIMER
# ==============================================================================
pkt_now = get_pkt_now()
st.title("🏦 SMC Institutional Liquidity & Golden Pocket Scanner")
st.caption(
    f"Mode: **{trade_style}** | Scope: **{len(selected_coins)} Coins** | "
    f"Filter: **{dir_choice}** | Local Time: **{pkt_now.strftime('%I:%M:%S %p PKT')}**"
)

col_btn, col_stop, col_summary, col_status = st.columns([1.15, 1.15, 2.1, 2.4])
with col_btn:
    scan_clicked = st.button("🔍 Scan SMC Now", type="primary", width="stretch")
with col_stop:
    if st.session_state.is_scanning_active:
        if st.button("⏹️ Stop Scan", width="stretch"):
            st.session_state.is_scanning_active = False
            st.session_state.force_rescan = False
            st.rerun()
    else:
        if st.button("▶️ Resume Scan", width="stretch"):
            st.session_state.is_scanning_active = True
            st.session_state.next_scan_dt = get_pkt_now() + timedelta(seconds=SCAN_INTERVAL_SEC)
            st.rerun()
with col_status:
    status_placeholder = st.empty()

if (
    scan_clicked
    or st.session_state.force_rescan
    or (not st.session_state.smc_results and selected_coins and st.session_state.is_scanning_active)
):
    st.session_state.force_rescan = False
    trigger_smc_scan(status_placeholder)

res_list = st.session_state.smc_results
enter_now_cnt = sum(1 for x in res_list if "ENTER NOW" in x.get("entry_status", ""))
with col_summary:
    st.info(f"**Active Setups:** {len(res_list)} Found ({enter_now_cnt} Ready Now)")

@st.fragment(run_every=1 if st.session_state.is_scanning_active else None)
def render_smc_timer():
    if not st.session_state.is_scanning_active:
        st.warning(f"⏸️ **AUTO-SCAN STOPPED** | Last Scan: `{st.session_state.last_scan_time}`")
        return

    now_tick = get_pkt_now()
    remaining = int((st.session_state.next_scan_dt - now_tick).total_seconds())
    if remaining <= 0:
        st.session_state.force_rescan = True
        st.rerun(scope="app")

    st.info(
        f"📡 **LIVE SMC MONITOR** — Next scan in `{remaining}s` | "
        f"Last Scan: `{st.session_state.last_scan_time}`"
    )

render_smc_timer()
st.divider()
# ==============================================================================
# INTERACTIVE SMC CANDLESTICK CHART BUILDER
# ==============================================================================
def build_smc_chart(item: dict) -> go.Figure:
    df = item["df"]
    direction = item["direction"]
    fig = go.Figure()

    # 1. Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=df["open_time"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=item["symbol"],
            increasing_line_color="#00e676",
            decreasing_line_color="#ff5252",
        )
    )

    proj = item["projected"]

    # 2. Golden Pocket Zone (0.618 - 0.786)
    fig.add_hrect(
        y0=item["zone_low"],
        y1=item["zone_high"],
        fillcolor="rgba(255, 215, 0, 0.16)",
        line_width=1,
        line_dash="dot",
        line_color="rgba(255, 215, 0, 0.75)",
        annotation_text="Golden Pocket (0.618–0.786)",
        annotation_position="top left",
        annotation_font_color="#ffd54f",
    )

    # 3. Fair Value Gaps (FVG)
    for fvg in item.get("fvgs", []):
        fig.add_hrect(
            y0=fvg["low"],
            y1=fvg["high"],
            fillcolor="rgba(41, 182, 246, 0.18)",
            line_width=1,
            line_color="rgba(41, 182, 246, 0.6)",
            annotation_text="FVG",
            annotation_position="bottom left",
            annotation_font_color="#4fc3f7",
        )

    # 4. Order Block (OB)
    ob = item.get("ob_zone")
    if ob:
        fig.add_hrect(
            y0=ob["low"],
            y1=ob["high"],
            fillcolor="rgba(171, 71, 188, 0.22)",
            line_width=1,
            line_color="rgba(186, 104, 200, 0.75)",
            annotation_text="Order Block",
            annotation_position="top right",
            annotation_font_color="#ce93d8",
        )

    # 5. Volume PoC & BOS Lines
    if item.get("vol_poc") is not None:
        fig.add_hline(
            y=item["vol_poc"],
            line_dash="dashdot",
            line_color="#ff9800",
            line_width=1.2,
            annotation_text=f"Vol PoC ({fmt_price(item['vol_poc'])})",
            annotation_position="bottom right",
            annotation_font_color="#ffb74d",
        )

    fig.add_hline(
        y=item["bos_level"],
        line_dash="dot",
        line_color="#90caf9",
        line_width=1.2,
        annotation_text=f"BOS ({fmt_price(item['bos_level'])})",
        annotation_position="top left",
        annotation_font_color="#90caf9",
    )

    # 6. Entry, Stop Loss & Take Profit Lines
    fig.add_hline(
        y=item["entry"],
        line_dash="solid",
        line_color="#00e5ff",
        line_width=1.8,
        annotation_text=f"ENTRY: {fmt_price(item['entry'])}",
        annotation_position="top right",
        annotation_font_color="#00e5ff",
    )
    fig.add_hline(
        y=item["sl"],
        line_dash="dash",
        line_color="#ff5252",
        line_width=1.6,
        annotation_text=f"SL: {fmt_price(item['sl'])}",
        annotation_position="bottom right",
        annotation_font_color="#ff5252",
    )
    fig.add_hline(
        y=item["tp"],
        line_dash="dash",
        line_color="#00e676",
        line_width=1.8,
        annotation_text=f"TP ({item['tp_label']}): {fmt_price(item['tp'])}",
        annotation_position="top right",
        annotation_font_color="#00e676",
    )

    # 7. Projected Institutional Price Trajectory
    fig.add_trace(
        go.Scatter(
            x=proj["times"],
            y=proj["prices"],
            mode="lines+markers",
            name="Projected SMC Path",
            line=dict(color="#ffd740" if direction == "LONG" else "#ff80ab", width=2.4, dash="dot"),
            marker=dict(size=7, symbol="diamond"),
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=440,
        margin=dict(l=12, r=18, t=36, b=12),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        title=dict(
            text=f"{item['symbol']} ({item['timeframe']}) — {item['direction']} | {item['setup_title']}",
            font=dict(size=15),
        ),
    )
    return fig

# ==============================================================================
# DISPLAY SMC SETUP CARDS & SUMMARY TABLE
# ==============================================================================
if not res_list:
    st.warning(
        "No high-probability SMC Golden Pocket + Liquidity setups passed your filters right now. "
        "Try widening **Max Distance from Entry Zone (%)**, changing **Trade Direction Filter** to **ALL**, "
        "or toggling **4H HTF Bias Alignment** off in the sidebar."
    )
else:
    st.subheader("🎯 High-Probability Institutional SMC Setups")

    for item in res_list:
        is_long = item["direction"] == "LONG"
        is_ready = "ENTER NOW" in item["entry_status"]
        dir_badge = "🟢 LONG" if is_long else "🔴 SHORT"
        status_badge = f"🚨 {item['entry_status']}" if is_ready else f"⏳ {item['entry_status']}"

        with st.container(border=True):
            top_l, top_r = st.columns([3, 1.2])
            with top_l:
                st.markdown(
                    f"### {item['symbol']} ({item['timeframe']}) — {dir_badge} | "
                    f"Score: `{item['score']}/100` | 4H Bias: `{item['bias_4h']}`"
                )
                st.caption(f"**Confluences:** {item['confluences']} | **Target:** {item['tp_label']}")
            with top_r:
                if is_ready:
                    st.success(status_badge)
                else:
                    st.info(status_badge)

            if is_ready:
                st.success(f"**Action Plan:** {item['when_to_enter']}")
            else:
                st.warning(f"**Action Plan:** {item['when_to_enter']}")

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Live Price", fmt_price(item["live_price"]), f"{item['dist_pct']}% away")
            m2.metric("SMC Entry", fmt_price(item["entry"]))
            m3.metric("Stop Loss", fmt_price(item["sl"]), f"-${item['est_loss']}", delta_color="inverse")
            m4.metric("Take Profit", fmt_price(item["tp"]), f"+{item['tp_move_pct']}% (+${item['est_profit']})")
            m5.metric("R:R & Duration", f"{item['rr']}x", item["est_time"])
            m6.metric("Rec. Margin", f"${item['rec_margin']}", f"{item['leverage']}x Lev")

            with st.expander(f"📊 Open Interactive SMC Chart — {item['symbol']} ({item['timeframe']})", expanded=is_ready):
                fig = build_smc_chart(item)
                st.plotly_chart(fig, width="stretch")

    st.divider()
    st.subheader("📋 All Active SMC Setups Summary")
    summary_rows = [
        {
            "Pair": x["symbol"],
            "TF": x["timeframe"],
            "Side": x["direction"],
            "Status": x["entry_status"],
            "Score": f"{x['score']}/100",
            "4H Bias": x["bias_4h"],
            "Live": fmt_price(x["live_price"]),
            "Entry": fmt_price(x["entry"]),
            "Stop Loss": fmt_price(x["sl"]),
            "Take Profit": fmt_price(x["tp"]),
            "TP Move": f"+{x['tp_move_pct']}%",
            "Est. Time": x["est_time"],
            "R:R": f"{x['rr']}x",
            "Est. Profit": f"+${x['est_profit']}",
            "Confluences": x["confluences"],
        }
        for x in res_list
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
