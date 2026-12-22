from datetime import datetime, timedelta
import time
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import (
    DEFAULT_SMC_COINS,
    fetch_top_liquid_usdt_pairs,
    fmt_price,
    run_smc_scanner,
    send_telegram_smc_alert,
)

PKT_TZ = ZoneInfo("Asia/Karachi")

st.set_page_config(
    page_title="Institutional SMC Multi-TF Bot",
    page_icon="📐",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.1rem; padding-bottom: 2rem; }
    .smc-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
        color: #ffffff;
    }
    .metric-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 10px 12px;
    }
    .metric-lbl {
        font-size: 0.78rem;
        color: #475569;
        font-weight: 600;
        margin-bottom: 2px;
    }
    .metric-val {
        font-size: 1.12rem;
        color: #0f172a;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        word-break: break-all;
    }
    .metric-sub {
        font-size: 0.75rem;
        font-weight: 700;
        margin-top: 2px;
    }
    .badge-now {
        background: #065f46; color: #6ee7b7; padding: 3px 9px;
        border-radius: 6px; font-weight: 700; font-size: 0.82rem;
    }
    .badge-limit {
        background: #1e3a8a; color: #93c5fd; padding: 3px 9px;
        border-radius: 6px; font-weight: 700; font-size: 0.82rem;
    }
    .badge-deep {
        background: #78350f; color: #fcd34d; padding: 3px 9px;
        border-radius: 6px; font-weight: 700; font-size: 0.82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

def _tf_delta(tf: str) -> timedelta:
    return {
        "15m": timedelta(minutes=15),
        "1h": timedelta(hours=1),
        "4h": timedelta(hours=4),
        "1d": timedelta(days=1),
    }.get(tf, timedelta(hours=1))

def _get_telegram_secrets() -> tuple[str, str]:
    token = ""
    chat_id = ""
    try:
        token = str(st.secrets.get("TELEGRAM_BOT_TOKEN", st.secrets.get("TELEGRAM_TOKEN", ""))).strip()
        chat_id = str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
    except Exception:
        pass
    return token, chat_id

def build_smc_chart(item: dict) -> go.Figure:
    timeframe = str(item.get("timeframe", "1h"))
    df: pd.DataFrame = item["df"].tail(95).copy().reset_index(drop=True)
    smc: dict = item["smc"]
    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=df["open_time"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price",
            increasing_line_color="#10b981",
            decreasing_line_color="#ef4444",
        )
    )

    if not smc or not smc.get("valid"):
        fig.update_layout(
            template="plotly_dark",
            height=480,
            xaxis_rangeslider_visible=False,
            title=f"{item['symbol']} ({timeframe}) — No Active Institutional Setup",
        )
        return fig

    step = _tf_delta(timeframe)
    t_start = df["open_time"].iloc[0]
    t_last = df["open_time"].iloc[-1]
    t_future_1 = t_last + step
    t_future_mid = t_last + step * 4
    t_future_end = t_last + step * 10

    entry = float(smc["entry"])
    sl = float(smc["sl"])
    tp = float(smc["tp"])
    tp_label = str(smc.get("tp_label", "External Liquidity"))
    fib_618 = float(smc["fib_618"])
    fib_786 = float(smc["fib_786"])
    choch_lvl = float(smc["choch_level"])
    bos_lvl = float(smc["bos_level"])
    live_price = float(smc["live_price"])
    direction = smc["direction"]
    model_name = str(smc.get("model", "SMC"))

    # Golden Pocket / AMD Zone Band
    fig.add_hrect(
        y0=min(fib_618, fib_786),
        y1=max(fib_618, fib_786),
        fillcolor="rgba(245, 158, 11, 0.13)",
        line_width=1,
        line_dash="dot",
        line_color="rgba(245, 158, 11, 0.65)",
        annotation_text="Fib 0.618–0.786 Golden Pocket" if "BOS" in model_name else "AMD Reclaim Zone",
        annotation_position="top left",
    )

    # FVG / IFVG Box
    if smc.get("fvg"):
        fvg = smc["fvg"]
        fvg_lbl = "IFVG" if "AMD" in model_name else "Deep FVG"
        fig.add_shape(
            type="rect",
            x0=t_start,
            x1=t_future_end,
            y0=fvg["low"],
            y1=fvg["high"],
            fillcolor="rgba(59, 130, 246, 0.16)",
            line=dict(color="rgba(96, 165, 250, 0.75)", width=1, dash="dash"),
        )
        fig.add_annotation(
            x=t_last,
            y=fvg["high"],
            text=fvg_lbl,
            showarrow=False,
            font=dict(color="#93c5fd", size=11),
            xanchor="right",
            yanchor="bottom",
        )

    # Order Block (OB) Box
    if smc.get("ob"):
        ob = smc["ob"]
        fig.add_shape(
            type="rect",
            x0=t_start,
            x1=t_future_end,
            y0=ob["low"],
            y1=ob["high"],
            fillcolor="rgba(168, 85, 247, 0.15)",
            line=dict(color="rgba(192, 132, 252, 0.7)", width=1, dash="dot"),
        )

    # Volume Profile Point of Control (PoC) Line
    if smc.get("poc") is not None:
        poc_val = float(smc["poc"])
        fig.add_hline(
            y=poc_val,
            line_dash="dashdot",
            line_color="#fb7185",
            line_width=1.4,
            annotation_text=f"Volume PoC ({fmt_price(poc_val)})",
            annotation_position="bottom right",
        )

    # CHoCH / Range Low & BOS / Range High Lines
    lbl_c = "CHoCH" if "BOS" in model_name else "Range Boundary"
    lbl_b = "BOS" if "BOS" in model_name else "Range Expansion"
    fig.add_hline(
        y=choch_lvl,
        line_dash="dash",
        line_color="#a855f7",
        line_width=1.2,
        annotation_text=f"{lbl_c} ({fmt_price(choch_lvl)})",
        annotation_position="bottom left",
    )
    fig.add_hline(
        y=bos_lvl,
        line_dash="dash",
        line_color="#38bdf8",
        line_width=1.2,
        annotation_text=f"{lbl_b} ({fmt_price(bos_lvl)})",
        annotation_position="top left",
    )

    # Large GREEN Reward Zone & Tight RED Risk Zone
    fig.add_shape(
        type="rect",
        x0=t_last,
        x1=t_future_end,
        y0=min(entry, tp),
        y1=max(entry, tp),
        fillcolor="rgba(16, 185, 129, 0.24)",
        line=dict(color="#10b981", width=1.5),
    )
    fig.add_shape(
        type="rect",
        x0=t_last,
        x1=t_future_end,
        y0=min(entry, sl),
        y1=max(entry, sl),
        fillcolor="rgba(239, 68, 68, 0.24)",
        line=dict(color="#ef4444", width=1.5),
    )

    for lvl, label, clr in [
        (entry, f"ENTRY {fmt_price(entry)}", "#facc15"),
        (sl, f"SL {fmt_price(sl)}", "#f87171"),
        (tp, f"TP ({tp_label}) {fmt_price(tp)}", "#34d399"),
    ]:
        fig.add_shape(
            type="line",
            x0=t_last,
            x1=t_future_end,
            y0=lvl,
            y1=lvl,
            line=dict(color=clr, width=2 if "ENTRY" in label else 1.6, dash="solid" if "ENTRY" in label else "dot"),
        )
        fig.add_annotation(
            x=t_future_end,
            y=lvl,
            text=label,
            showarrow=False,
            font=dict(color=clr, size=11),
            xanchor="left",
        )

    in_zone = item["status"] == "ENTER NOW (IN ZONE)"
    if in_zone:
        next_open = live_price
        next_close = live_price + (tp - live_price) * 0.28
        path_x = [t_last, t_future_1, t_future_end]
        path_y = [live_price, next_close, tp]
    else:
        next_open = live_price
        next_close = live_price + (entry - live_price) * 0.45
        path_x = [t_last, t_future_1, t_future_mid, t_future_end]
        path_y = [live_price, next_close, entry, tp]

    fig.add_trace(
        go.Candlestick(
            x=[t_future_1],
            open=[next_open],
            high=[max(next_open, next_close) * 1.0015],
            low=[min(next_open, next_close) * 0.9985],
            close=[next_close],
            name="Projected Next Candle",
            increasing_line_color="rgba(52, 211, 153, 0.65)",
            decreasing_line_color="rgba(251, 191, 36, 0.75)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=path_x,
            y=path_y,
            mode="lines+markers",
            name="Projected SMC Path",
            line=dict(color="#facc15", width=2, dash="dash"),
            marker=dict(size=7, color="#facc15"),
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=560,
        margin=dict(l=12, r=155, t=65, b=20),
        xaxis_rangeslider_visible=False,
        title=dict(
            text=f"{item['symbol']} ({timeframe.upper()}) — {direction} | {model_name} | {item['status']} | R:R 1:{item['rr']}",
            y=0.97,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig
def _render_metric_box(col, label: str, value: str, sub: str = "", sub_color: str = "#475569") -> None:
    sub_html = f'<div class="metric-sub" style="color:{sub_color};">{sub}</div>' if sub else ""
    col.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-lbl">{label}</div>
            <div class="metric-val">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

@st.cache_data(ttl=900, show_spinner=False)
def _load_market_coins(limit: int) -> list[str]:
    return fetch_top_liquid_usdt_pairs(limit=limit)

def main() -> None:
    now_pkt = datetime.now(PKT_TZ).strftime("%I:%M:%S %p PKT")
    st.title("📐 Institutional SMC Multi-TF Bot — BOS + Inducement + PoC & AMD/IFVG")
    st.caption(f"Scanning Top Liquid USDT Perpetuals • Updated {now_pkt}")

    secret_token, secret_chat_id = _get_telegram_secrets()

    # ---------------- SIDEBAR CONTROLS ----------------
    with st.sidebar:
        st.header("⚙️ SMC Scanner Settings")
        auto_scan = st.checkbox(
            "🔄 Auto-Scan Until Signal Found",
            value=True,
            help="Continuously re-scans every X seconds until a near-entry setup qualifies, then pauses.",
        )
        scan_interval = st.select_slider(
            "Scan Interval (Seconds)",
            options=[30, 60, 120, 300],
            value=60,
        )

        universe_choice = st.selectbox(
            "Market Universe (Auto-Sorted by 24h Volume)",
            options=[
                "Top 120 Liquid USDT Pairs (Wide Market)",
                "Top 80 Liquid USDT Pairs (Balanced)",
                "Top 30 Major Pairs (Fast)",
                "Custom Symbol List",
            ],
            index=0,
            help="Scanning 120 liquid pairs finds clean setups without needing noisy 15m charts.",
        )

        include_15m = st.toggle(
            "⚡ Include 15m Fast Scalp Timeframe",
            value=False,
            help="OFF by default (scans cleaner 1H + 4H setups with fewer wick stop-outs). Turn ON for fast 15m setups.",
        )
        selected_tfs = ["15m", "1h", "4h"] if include_15m else ["1h", "4h"]
        st.caption(f"Active Timeframes: **{', '.join(t.upper() for t in selected_tfs)}**")

        pivot_mode = st.selectbox(
            "Pivot Sensitivity (Swing Detection)",
            options=["2 (Fast / Intraday)", "3 (Strict / Swing)"],
            index=0,
        )
        pivot_bars = 2 if pivot_mode.startswith("2") else 3

        st.subheader("🛡️ Quality & Proximity Filters")
        use_4h_filter = st.checkbox(
            "Align with 4H Trend (EMA 50/200)",
            value=True,
            help="Only allow LONGs in a 4H bullish trend and SHORTs in a 4H bearish trend.",
        )
        min_rr = st.slider(
            "Minimum Risk : Reward (1 : X)",
            min_value=1.5,
            max_value=5.0,
            value=2.0,
            step=0.1,
        )
        max_entry_dist = st.slider(
            "Max Distance to Entry (%)",
            min_value=0.5,
            max_value=8.0,
            value=2.0,
            step=0.5,
            help="Only show setups already inside the entry zone or within X% of entry.",
        )
        only_top_one = st.checkbox(
            "Focus on #1 Near-Entry Signal Only",
            value=True,
            help="Displays and alerts only the single closest/highest-scoring ready setup.",
        )

        st.subheader("💰 Risk, Margin & Leverage (Isolated)")
        account_balance = st.number_input(
            "Account Balance ($ USDT)",
            min_value=10.0,
            max_value=1_000_000.0,
            value=500.0,
            step=50.0,
        )
        risk_pct = st.slider(
            "Risk Per Trade (%)",
            min_value=0.5,
            max_value=10.0,
            value=2.0,
            step=0.5,
        )
        leverage = st.select_slider(
            "Leverage (x)",
            options=[3, 5, 10, 15, 20, 25, 30],
            value=10,
        )

        st.subheader("📲 Telegram Entry Alerts")
        enable_tg = st.checkbox("Auto-send Telegram Alerts", value=bool(secret_token and secret_chat_id))
        tg_scope = st.radio(
            "Alert Trigger",
            options=["Only ENTER NOW (In Zone)", "ENTER NOW + Near Limit (<= Max %)"],
            index=0,
        )
        tg_token = st.text_input("Bot Token", value=secret_token, type="password")
        tg_chat_id = st.text_input("Chat ID", value=secret_chat_id)

        if st.button("🔔 Send Test Telegram Alert", use_container_width=True):
            sample = {
                "symbol": "BTCUSDT",
                "timeframe": "1h",
                "model": "BOS + Fib + FVG/OB",
                "side": "LONG",
                "status": "ENTER NOW (IN ZONE)",
                "trend_4h": "BULLISH",
                "score": 95,
                "dist_pct": 0.12,
                "entry_timing": "Test alert from Institutional Multi-TF SMC Bot.",
                "live_price": 95000.0,
                "entry": 94880.0,
                "sl": 94250.0,
                "tp": 97800.0,
                "tp_label": "4H External Liquidity High",
                "rr": 4.63,
                "margin_usd": 150.60,
                "leverage": leverage,
                "risk_usd": 10.0,
                "reward_usd": 46.35,
            }
            if send_telegram_smc_alert(tg_token, tg_chat_id, sample, "1h"):
                st.success("Telegram test alert sent!")
            else:
                st.error("Failed to send. Check Bot Token and Chat ID.")

        if universe_choice.startswith("Top 120"):
            coins = _load_market_coins(120)
            st.caption(f"Loaded **{len(coins)}** highest-volume USDT perpetual pairs.")
        elif universe_choice.startswith("Top 80"):
            coins = _load_market_coins(80)
            st.caption(f"Loaded **{len(coins)}** highest-volume USDT perpetual pairs.")
        elif universe_choice.startswith("Top 30"):
            coins = DEFAULT_SMC_COINS
        else:
            custom_coins_raw = st.text_area(
                "Custom Symbols (comma-separated)",
                value=", ".join(DEFAULT_SMC_COINS),
                height=110,
            )
            coins = [c.strip().upper() for c in custom_coins_raw.split(",") if c.strip()] or DEFAULT_SMC_COINS

        show_all = st.checkbox("Show all / filtered scans in table", value=False)
        scan_clicked = st.button("🔍 Scan Market Now", type="primary", use_container_width=True)

    scan_sig = (tuple(selected_tfs), pivot_bars, use_4h_filter, min_rr, tuple(coins))
    auto_triggered = st.session_state.pop("auto_rescan_now", False)

    if "smc_results" not in st.session_state or st.session_state.get("smc_sig") != scan_sig or scan_clicked or auto_triggered:
        with st.spinner(
            f"Scanning {len(coins)} liquid pairs across {', '.join(t.upper() for t in selected_tfs)} "
            f"(Models: BOS+IDM+FVG/OB/PoC & AMD+IFVG+PoC)..."
        ):
            st.session_state["smc_results"] = run_smc_scanner(
                coins=coins,
                timeframes=selected_tfs,
                account_balance=float(account_balance),
                risk_pct=float(risk_pct),
                leverage=int(leverage),
                pivot_bars=pivot_bars,
                use_4h_filter=use_4h_filter,
                min_rr=float(min_rr),
            )
            st.session_state["smc_sig"] = scan_sig

    results = st.session_state.get("smc_results", [])

    all_valid = [r for r in results if r.get("smc") and r["smc"].get("valid")]
    valid_setups = [
        r for r in all_valid
        if r.get("status") == "ENTER NOW (IN ZONE)" or r.get("dist_pct", 999.0) <= max_entry_dist
    ]
    valid_setups.sort(
        key=lambda r: (
            0 if r.get("status") == "ENTER NOW (IN ZONE)" else 1,
            r.get("dist_pct", 999.0),
            -r.get("score", 0),
        )
    )

    display_setups = valid_setups[:1] if (only_top_one and valid_setups) else valid_setups
    in_zone_count = sum(1 for r in all_valid if r.get("status") == "ENTER NOW (IN ZONE)")

    # ---------------- AUTOMATIC TELEGRAM ALERT DISPATCH ----------------
    if enable_tg and tg_token and tg_chat_id and display_setups:
        sent_keys = st.session_state.setdefault("tg_sent_keys", set())
        allowed_statuses = (
            {"ENTER NOW (IN ZONE)"}
            if tg_scope.startswith("Only")
            else {"ENTER NOW (IN ZONE)", "LIMIT ORDER READY"}
        )
        newly_sent = []
        for item in display_setups:
            if item.get("status") in allowed_statuses:
                tf_item = str(item.get("timeframe", "1h"))
                alert_key = f"{item['symbol']}_{tf_item}_{item['side']}_{item['status']}_{round(item['entry'], 6)}"
                if alert_key not in sent_keys:
                    if send_telegram_smc_alert(tg_token, tg_chat_id, item, tf_item):
                        sent_keys.add(alert_key)
                        newly_sent.append(f"{item['symbol']} ({tf_item.upper()})")
        if newly_sent:
            st.toast(f"📲 Telegram alert sent for: {', '.join(newly_sent)}")

    # ---------------- TOP SUMMARY METRICS ----------------
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Charts Scanned", len(results))
    m2.metric(f"Near Entry (<= {max_entry_dist}%)", len(valid_setups))
    m3.metric("Enter Now (In Zone)", in_zone_count)
    m4.metric(
        "Top Pick",
        f"{display_setups[0]['symbol']} ({display_setups[0]['timeframe'].upper()} • {display_setups[0]['dist_pct']:.2f}%)"
        if display_setups
        else "-",
    )
    st.divider()

    if not display_setups:
        closest_msg = ""
        if all_valid:
            all_valid.sort(key=lambda r: r.get("dist_pct", 999.0))
            nearest = all_valid[0]
            closest_msg = (
                f" Closest qualified setup right now is **{nearest['symbol']} ({nearest['timeframe'].upper()} • {nearest['side']})** "
                f"at **{nearest.get('dist_pct', 0):.2f}%** from entry — slide **Max Distance to Entry (%)** "
                f"up to **{nearest.get('dist_pct', 0) + 0.5:.1f}%** to view it."
            )
        st.info(
            f"No institutional SMC setups are within **{max_entry_dist}%** of entry across **{', '.join(t.upper() for t in selected_tfs)}** "
            f"(4H Trend Filter: **{'ON' if use_4h_filter else 'OFF'}**, Min R:R: **1:{min_rr}**).{closest_msg}"
        )
    else:
        header_title = (
            "🏆 #1 Near-Entry Qualified Institutional Signal"
            if only_top_one
            else "🎯 Near-Entry Qualified Institutional SMC Plans"
        )
        st.subheader(header_title)

        for item in display_setups:
            status = item.get("status", "-")
            if status == "ENTER NOW (IN ZONE)":
                badge_cls = "badge-now"
            elif status == "LIMIT ORDER READY":
                badge_cls = "badge-limit"
            else:
                badge_cls = "badge-deep"

            side_emoji = "🟢 LONG" if item.get("side") == "LONG" else "🔴 SHORT"
            trend_4h = item.get("trend_4h", "-")
            tp_label = item.get("tp_label", "External Liquidity")
            tf_badge = str(item.get("timeframe", "1h")).upper()
            model_badge = str(item.get("model", "SMC"))

            st.markdown(
                f"""
                <div class="smc-card" style="color:#ffffff;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <span style="font-size:1.15rem; font-weight:800; color:#ffffff;">
                            {item.get('symbol')} ({tf_badge}) &nbsp;|&nbsp; {side_emoji} &nbsp;|&nbsp;
                            <span style="color:#38bdf8; font-size:0.98rem;">{model_badge}</span>
                        </span>
                        <span style="color:#ffffff;">
                            <span class="{badge_cls}">{status}</span>
                            &nbsp; <strong style="color:#fcd34d;">Dist: {item.get('dist_pct', 0):.2f}%</strong>
                            &nbsp;|&nbsp; <strong style="color:#ffffff;">Score: {item.get('score', 0)}/100</strong>
                            &nbsp;|&nbsp; <strong style="color:#38bdf8;">4H: {trend_4h}</strong>
                            &nbsp;|&nbsp; <code style="color:#93c5fd; background:#1f2937; padding:2px 6px; border-radius:4px;">{item.get('fvg_status', '-')}</code>
                        </span>
                    </div>
                    <p style="margin:8px 0 2px 0; color:#f3f4f6; font-size:0.95rem;">
                        ⏰ <strong style="color:#ffffff;">When to Enter:</strong> {item.get('entry_timing', '')}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            c1, c2, c3, c4, c5, c6 = st.columns(6)
            _render_metric_box(c1, "Live Price", fmt_price(item["live_price"]), f"{item.get('dist_pct', 0):.2f}% from entry")
            _render_metric_box(c2, "Entry Price", fmt_price(item["entry"]), model_badge, "#0369a1")
            _render_metric_box(c3, "Stop Loss (SL)", fmt_price(item["sl"]), "Tight Structural SL", "#dc2626")
            _render_metric_box(c4, "Take Profit (TP)", fmt_price(item["tp"]), f"R:R 1:{item['rr']} • {tp_label}", "#059669")
            _render_metric_box(c5, "Isolated Margin", f"${item['margin_usd']:.2f}", f"{item['leverage']}x Leverage")
            _render_metric_box(c6, "Est. Profit / Risk", f"+${item['reward_usd']:.2f}", f"-${item['risk_usd']:.2f} max risk", "#059669")

        st.divider()

        # ---------------- INTERACTIVE CHART ----------------
        st.subheader("📊 Institutional SMC Chart (Inducement + FVG/OB + Volume PoC + External Liquidity TP)")
        if len(display_setups) > 1:
            chart_labels = [f"{r['symbol']} ({r['timeframe'].upper()} • {r['model']})" for r in display_setups]
            selected_lbl = st.selectbox("Select Setup to Visualize", options=chart_labels, index=0)
            chosen_item = display_setups[chart_labels.index(selected_lbl)]
        else:
            chosen_item = display_setups[0]

        fig = build_smc_chart(chosen_item)
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("📐 Exact Structural Levels, Volume PoC & External Liquidity Target"):
            smc = chosen_item["smc"]
            rows_lvl = [
                {"Level": "Strategy Model", "Price": str(chosen_item.get("model", "-"))},
                {"Level": "Confluences Detected", "Price": str(chosen_item.get("fvg_status", "-"))},
                {"Level": "CHoCH / Range Boundary", "Price": fmt_price(smc["choch_level"])},
                {"Level": "BOS / Range Expansion", "Price": fmt_price(smc["bos_level"])},
                {"Level": "Fib 0.618 Golden Pocket Top", "Price": fmt_price(smc["fib_618"])},
                {"Level": "Fib 0.786 Deep Discount", "Price": fmt_price(smc["fib_786"])},
            ]
            if smc.get("poc") is not None:
                rows_lvl.append({"Level": "Volume Profile Point of Control (PoC)", "Price": fmt_price(smc["poc"])})
            rows_lvl.extend([
                {"Level": "Calculated Entry Price", "Price": fmt_price(chosen_item["entry"])},
                {"Level": "Tight Structural Stop Loss (SL)", "Price": fmt_price(chosen_item["sl"])},
                {"Level": f"External Liquidity TP ({chosen_item.get('tp_label', 'Target')})", "Price": fmt_price(chosen_item["tp"])},
            ])
            st.table(pd.DataFrame(rows_lvl))

    # ---------------- FULL SCANNER SUMMARY TABLE ----------------
    st.subheader("📋 Full Multi-TF Market Scan Overview")
    table_rows = results if show_all else (all_valid if all_valid else results)
    df_table = pd.DataFrame(
        [
            {
                "Symbol": r.get("symbol", "-"),
                "TF": str(r.get("timeframe", "-")).upper(),
                "Model": r.get("model", "-"),
                "Status": r.get("status", "-"),
                "Dist (%)": f"{r['dist_pct']:.2f}%" if r.get("dist_pct", 999.0) < 900 else "-",
                "Side": r.get("side", "-"),
                "4H Trend": r.get("trend_4h", "-"),
                "Live Price": fmt_price(r["live_price"]) if r.get("live_price") else "-",
                "Entry Price": fmt_price(r["entry"]) if r.get("entry") else "-",
                "Stop Loss": fmt_price(r["sl"]) if r.get("sl") else "-",
                "Take Profit": fmt_price(r["tp"]) if r.get("tp") else "-",
                "Target Source": r.get("tp_label", "-"),
                "R:R": f"1:{r['rr']}" if r.get("rr") else "-",
                "Margin ($)": f"${r['margin_usd']:.2f}" if r.get("margin_usd") else "-",
                "Confluences": r.get("fvg_status", "-"),
                "Score": r.get("score", 0),
            }
            for r in table_rows
        ]
    )
    st.dataframe(df_table, use_container_width=True, hide_index=True)

    # ---------------- AUTO-SCAN UNTIL SIGNAL FOUND ----------------
    if auto_scan:
        if display_setups:
            top = display_setups[0]
            st.success(
                f"✅ **Signal Found ({top['symbol']} {top['timeframe'].upper()} — {top['model']} — {top['status']})!** "
                "Auto-scan paused so you can review and execute your trade. Click **🔍 Scan Market Now** anytime to resume."
            )
        else:
            st.warning(
                f"⏳ **Auto-Scanning Active:** No near-entry signal within **{max_entry_dist}%** yet. "
                f"Automatically re-scanning {len(coins)} pairs across {', '.join(t.upper() for t in selected_tfs)} in **{scan_interval} seconds**..."
            )
            time.sleep(int(scan_interval))
            st.session_state["auto_rescan_now"] = True
            st.rerun()

if __name__ == "__main__":
    main()
