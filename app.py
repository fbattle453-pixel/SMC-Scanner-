from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import DEFAULT_SMC_COINS, run_smc_scanner, send_telegram_smc_alert

PKT_TZ = ZoneInfo("Asia/Karachi")

st.set_page_config(
    page_title="SMC CHoCH + BOS + Fib Bot",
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

def build_smc_chart(item: dict, timeframe: str) -> go.Figure:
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
            title=f"{item['symbol']} ({timeframe}) — No Active CHoCH + BOS + Fib Setup",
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
    tp2 = float(smc["tp2"])
    fib_618 = float(smc["fib_618"])
    fib_786 = float(smc["fib_786"])
    choch_lvl = float(smc["choch_level"])
    bos_lvl = float(smc["bos_level"])
    live_price = float(smc["live_price"])
    direction = smc["direction"]

    # Fibonacci 0.618 - 0.786 Golden Pocket Band
    fig.add_hrect(
        y0=min(fib_618, fib_786),
        y1=max(fib_618, fib_786),
        fillcolor="rgba(245, 158, 11, 0.14)",
        line_width=1,
        line_dash="dot",
        line_color="rgba(245, 158, 11, 0.7)",
        annotation_text="Fib 0.618–0.786 Golden Pocket",
        annotation_position="top left",
    )

    # Deep Discount / Premium FVG Box
    if smc.get("fvg"):
        fvg = smc["fvg"]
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
            text="Deep FVG",
            showarrow=False,
            font=dict(color="#93c5fd", size=11),
            xanchor="right",
            yanchor="bottom",
        )

    # CHoCH & BOS Structure Lines
    fig.add_hline(
        y=choch_lvl,
        line_dash="dash",
        line_color="#a855f7",
        line_width=1.4,
        annotation_text=f"CHoCH ({choch_lvl:.5g})",
        annotation_position="bottom left",
    )
    fig.add_hline(
        y=bos_lvl,
        line_dash="dash",
        line_color="#38bdf8",
        line_width=1.4,
        annotation_text=f"BOS ({bos_lvl:.5g})",
        annotation_position="top left",
    )

    # Shaded GREEN Reward Zone (Entry -> TP) & RED Risk Zone (Entry -> SL)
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
        (entry, f"ENTRY {entry:.5g}", "#facc15"),
        (sl, f"SL {sl:.5g}", "#f87171"),
        (tp, f"TP1 {tp:.5g}", "#34d399"),
        (tp2, f"TP2 {tp2:.5g}", "#6ee7b7"),
    ]:
        fig.add_shape(
            type="line",
            x0=t_last,
            x1=t_future_end,
            y0=lvl,
            y1=lvl,
            line=dict(color=clr, width=2 if "ENTRY" in label else 1.5, dash="solid" if "ENTRY" in label else "dot"),
        )
        fig.add_annotation(
            x=t_future_end,
            y=lvl,
            text=label,
            showarrow=False,
            font=dict(color=clr, size=11),
            xanchor="left",
        )

    # Projected Next-Candle & Pullback-to-Target Path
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

    nc_high = max(next_open, next_close) * 1.0015
    nc_low = min(next_open, next_close) * 0.9985
    fig.add_trace(
        go.Candlestick(
            x=[t_future_1],
            open=[next_open],
            high=[nc_high],
            low=[nc_low],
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
        height=540,
        margin=dict(l=12, r=95, t=42, b=18),
        xaxis_rangeslider_visible=False,
        title=f"{item['symbol']} ({timeframe}) — {direction} | {item['status']} | 4H: {item.get('trend_4h', '-')} | R:R 1:{item['rr']}",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
def main() -> None:
    now_pkt = datetime.now(PKT_TZ).strftime("%I:%M:%S %p PKT")
    st.title("📐 SMC Trading Bot — CHoCH + BOS + Fib (0.618–0.786) & Deep FVG")
    st.caption(f"Live Structure & Limit-Zone Scanner • Updated {now_pkt}")

    secret_token, secret_chat_id = _get_telegram_secrets()

    # ---------------- SIDEBAR CONTROLS ----------------
    with st.sidebar:
        st.header("⚙️ SMC Scanner Settings")
        timeframe = st.selectbox(
            "Chart Timeframe",
            options=["15m", "1h", "4h"],
            index=1,
            help="1H and 4H produce cleaner CHoCH + BOS structures with fewer fakeouts.",
        )

        pivot_mode = st.selectbox(
            "Pivot Sensitivity (Swing Detection)",
            options=["2 (Fast / Intraday)", "3 (Strict / Swing)"],
            index=0,
            help="2-bar pivots catch fresher intraday structures; 3-bar pivots filter out minor noise.",
        )
        pivot_bars = 2 if pivot_mode.startswith("2") else 3

        st.subheader("🛡️ Quality & Trend Filters")
        use_4h_filter = st.checkbox(
            "Align with 4H Trend (EMA 50/200)",
            value=True,
            help="Only allow LONGs in a 4H bullish trend and SHORTs in a 4H bearish trend.",
        )
        min_rr = st.slider(
            "Minimum Risk : Reward (1 : X)",
            min_value=1.0,
            max_value=4.0,
            value=2.0,
            step=0.2,
            help="Hides low-R:R setups below your minimum target ratio.",
        )

        st.subheader("💰 Risk, Margin & Leverage")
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

        st.subheader("📲 Telegram Golden Pocket Alerts")
        enable_tg = st.checkbox("Auto-send Telegram Alerts", value=bool(secret_token and secret_chat_id))
        tg_scope = st.radio(
            "Alert Trigger",
            options=["Only ENTER NOW (In Zone)", "ENTER NOW + LIMIT READY"],
            index=0,
        )
        tg_token = st.text_input("Bot Token", value=secret_token, type="password")
        tg_chat_id = st.text_input("Chat ID", value=secret_chat_id)

        if st.button("🔔 Send Test Telegram Alert", use_container_width=True):
            sample = {
                "symbol": "BTCUSDT",
                "side": "LONG",
                "status": "ENTER NOW (IN ZONE)",
                "trend_4h": "BULLISH",
                "score": 92,
                "entry_timing": "Test alert from SMC CHoCH + BOS + Fib Bot.",
                "live_price": 95000.0,
                "entry": 94850.0,
                "sl": 93900.0,
                "tp": 97200.0,
                "tp2": 98100.0,
                "rr": 2.47,
                "margin_usd": 100.0,
                "leverage": leverage,
                "risk_usd": 10.0,
            }
            if send_telegram_smc_alert(tg_token, tg_chat_id, sample, timeframe):
                st.success("Telegram test alert sent!")
            else:
                st.error("Failed to send. Check Bot Token and Chat ID.")

        st.subheader("🪙 Top 30 Liquid Pairs")
        custom_coins_raw = st.text_area(
            "Symbols (comma-separated)",
            value=", ".join(DEFAULT_SMC_COINS),
            height=120,
        )
        coins = [c.strip().upper() for c in custom_coins_raw.split(",") if c.strip()]
        if not coins:
            coins = DEFAULT_SMC_COINS

        show_all = st.checkbox("Show filtered / no-structure coins in table", value=False)
        scan_clicked = st.button("🔍 Scan SMC Structures", type="primary", use_container_width=True)

    scan_sig = (timeframe, pivot_bars, use_4h_filter, min_rr, tuple(coins))
    if "smc_results" not in st.session_state or st.session_state.get("smc_sig") != scan_sig or scan_clicked:
        with st.spinner(
            f"Scanning {len(coins)} pairs on {timeframe} (4H Filter={'ON' if use_4h_filter else 'OFF'}, Min R:R=1:{min_rr})..."
        ):
            st.session_state["smc_results"] = run_smc_scanner(
                coins=coins,
                timeframe=timeframe,
                account_balance=float(account_balance),
                risk_pct=float(risk_pct),
                leverage=int(leverage),
                pivot_bars=pivot_bars,
                use_4h_filter=use_4h_filter,
                min_rr=float(min_rr),
            )
            st.session_state["smc_sig"] = scan_sig
            st.session_state["smc_tf"] = timeframe

    results = st.session_state.get("smc_results", [])
    active_tf = st.session_state.get("smc_tf", timeframe)

    valid_setups = [r for r in results if r.get("smc") and r["smc"].get("valid")]
    in_zone_count = sum(1 for r in valid_setups if r.get("status") == "ENTER NOW (IN ZONE)")
    limit_count = sum(1 for r in valid_setups if r.get("status") == "LIMIT ORDER READY")

    # ---------------- AUTOMATIC TELEGRAM ALERT DISPATCH ----------------
    if enable_tg and tg_token and tg_chat_id and valid_setups:
        sent_keys = st.session_state.setdefault("tg_sent_keys", set())
        allowed_statuses = (
            {"ENTER NOW (IN ZONE)"}
            if tg_scope.startswith("Only")
            else {"ENTER NOW (IN ZONE)", "LIMIT ORDER READY"}
        )
        newly_sent = []
        for item in valid_setups:
            if item.get("status") in allowed_statuses:
                alert_key = f"{item['symbol']}_{active_tf}_{item['side']}_{item['status']}_{round(item['entry'], 6)}"
                if alert_key not in sent_keys:
                    if send_telegram_smc_alert(tg_token, tg_chat_id, item, active_tf):
                        sent_keys.add(alert_key)
                        newly_sent.append(item["symbol"])
        if newly_sent:
            st.toast(f"📲 Telegram alert sent for: {', '.join(newly_sent)}")

    # ---------------- TOP SUMMARY METRICS ----------------
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pairs Scanned", len(results))
    m2.metric("Filtered Valid Setups", len(valid_setups))
    m3.metric("Enter Now (In Zone)", in_zone_count)
    m4.metric("Limit Orders Ready", limit_count)

    st.divider()

    if not valid_setups:
        st.info(
            f"No CHoCH + BOS + Fib setups passed your filters on **{active_tf}** "
            f"(4H Trend Filter: **{'ON' if use_4h_filter else 'OFF'}**, Min R:R: **1:{min_rr}**). "
            "Check 'Show filtered / no-structure coins in table' below to see which setups were filtered out."
        )
    else:
        st.subheader("🎯 Actionable SMC Trade Plans & Entry Timing")

        for item in valid_setups:
            status = item.get("status", "-")
            if status == "ENTER NOW (IN ZONE)":
                badge_cls = "badge-now"
            elif status == "LIMIT ORDER READY":
                badge_cls = "badge-limit"
            else:
                badge_cls = "badge-deep"

            side_emoji = "🟢 LONG" if item.get("side") == "LONG" else "🔴 SHORT"
            trend_4h = item.get("trend_4h", "-")

            st.markdown(
                f"""
                <div class="smc-card" style="color:#ffffff;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <span style="font-size:1.15rem; font-weight:800; color:#ffffff;">
                            {item.get('symbol')} &nbsp;|&nbsp; {side_emoji}
                        </span>
                        <span style="color:#ffffff;">
                            <span class="{badge_cls}">{status}</span>
                            &nbsp; <strong style="color:#ffffff;">Score: {item.get('score', 0)}/100</strong>
                            &nbsp;|&nbsp; <strong style="color:#38bdf8;">4H: {trend_4h}</strong>
                            &nbsp;|&nbsp; <code style="color:#93c5fd; background:#1f2937; padding:2px 6px; border-radius:4px;">{item.get('fvg_status', '-')}</code>
                        </span>
                    </div>
                    <p style="margin:8px 0 2px 0; color:#f3f4f6; font-size:0.96rem;">
                        ⏰ <strong style="color:#ffffff;">When to Enter:</strong> {item.get('entry_timing', '')}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Live Price", f"{item['live_price']:.5g}")
            c2.metric("Entry Price", f"{item['entry']:.5g}")
            c3.metric("Stop Loss (SL)", f"{item['sl']:.5g}")
            c4.metric("Take Profit (TP1)", f"{item['tp']:.5g}", delta=f"R:R 1:{item['rr']}")
            c5.metric("Margin Required", f"${item['margin_usd']:.2f}", delta=f"{item['leverage']}x Lev")
            c6.metric("Est. Profit / Risk", f"+${item['reward_usd']:.2f}", delta=f"-${item['risk_usd']:.2f} risk")
        st.divider()

        # ---------------- INTERACTIVE CHART WITH GREEN TP & RED SL ZONES ----------------
        st.subheader("📊 SMC Structure, Golden Pocket & Projected Next-Candle Chart")
        chart_symbols = [r["symbol"] for r in valid_setups]
        selected_sym = st.selectbox("Select Setup to Visualize", options=chart_symbols, index=0)
        chosen_item = next(r for r in valid_setups if r["symbol"] == selected_sym)

        fig = build_smc_chart(chosen_item, active_tf)
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("📐 Exact Fibonacci & Structure Levels"):
            smc = chosen_item["smc"]
            lvl_df = pd.DataFrame(
                [
                    {"Level": "CHoCH (Change of Character)", "Price": f"{smc['choch_level']:.6g}"},
                    {"Level": "BOS (Break of Structure)", "Price": f"{smc['bos_level']:.6g}"},
                    {"Level": "Fib 0.500 Equilibrium", "Price": f"{smc['fib_500']:.6g}"},
                    {"Level": "Fib 0.618 Golden Pocket Top", "Price": f"{smc['fib_618']:.6g}"},
                    {"Level": "Fib 0.705 OTE Midpoint", "Price": f"{smc['fib_705']:.6g}"},
                    {"Level": "Fib 0.786 Deep Discount", "Price": f"{smc['fib_786']:.6g}"},
                    {"Level": "Calculated Entry Price", "Price": f"{chosen_item['entry']:.6g}"},
                    {"Level": "Structural Stop Loss (SL)", "Price": f"{chosen_item['sl']:.6g}"},
                    {"Level": "Target 1 (TP1 - Swing High/Low)", "Price": f"{chosen_item['tp']:.6g}"},
                    {"Level": "Target 2 (TP2 - -0.272 Fib Ext)", "Price": f"{chosen_item['tp2']:.6g}"},
                ]
            )
            st.table(lvl_df)

    # ---------------- FULL SCANNER SUMMARY TABLE ----------------
    st.subheader("📋 Full Watchlist Scan Overview")
    table_rows = results if show_all else (valid_setups if valid_setups else results)
    df_table = pd.DataFrame(
        [
            {
                "Symbol": r.get("symbol", "-"),
                "Status": r.get("status", "-"),
                "Side": r.get("side", "-"),
                "4H Trend": r.get("trend_4h", "-"),
                "Live Price": round(r["live_price"], 6) if r.get("live_price") else None,
                "Entry Price": round(r["entry"], 6) if r.get("entry") else None,
                "Stop Loss": round(r["sl"], 6) if r.get("sl") else None,
                "Take Profit": round(r["tp"], 6) if r.get("tp") else None,
                "R:R": f"1:{r['rr']}" if r.get("rr") else "-",
                "Margin ($)": r.get("margin_usd") if r.get("margin_usd") else None,
                "Leverage": f"{r.get('leverage', leverage)}x",
                "Zone Type": r.get("fvg_status", "-"),
                "Score": r.get("score", 0),
            }
            for r in table_rows
        ]
    )
    st.dataframe(df_table, use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()
