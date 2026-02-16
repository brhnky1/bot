import os
import sys
import json
import time
from datetime import datetime, timedelta

import streamlit as st
import pandas as pd

# ================= PATH FIX =================
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C  # noqa

RUNTIME_DIR = getattr(C, "RUNTIME_DIR", "runtime")
STATE_PATH = os.path.join(RUNTIME_DIR, "state.json")
SIGNALS_PATH = os.path.join(RUNTIME_DIR, "signal_evals.jsonl")
TRADES_PATH = os.path.join(RUNTIME_DIR, "trades.jsonl")


# ================= IO HELPERS =================
def _safe_read_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _safe_read_jsonl(path: str, limit: int = 2000) -> list:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if limit and len(lines) > limit:
            lines = lines[-limit:]
        out = []
        for ln in reversed(lines):  # newest first
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
        return out
    except Exception:
        return []


def _fmt_dt(ts: int) -> str:
    try:
        return datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return "-"


# ================= STYLE HELPERS =================
def _pnl_cell_style(v):
    try:
        x = float(v)
    except Exception:
        return ""
    if x > 0:
        return "background-color: rgba(0,180,90,0.25); color: #0b3; font-weight: 700;"
    if x < 0:
        return "background-color: rgba(220,50,50,0.25); color: #c22; font-weight: 700;"
    return "color: #666;"


def _to_float(x):
    try:
        return float(x)
    except Exception:
        return 0.0


# ================= COMPUTATIONS =================
def trades_to_df(trades: list) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()

    df = pd.DataFrame(trades).copy()

    # normalize strings
    for col in ["symbol", "type", "side", "reason", "regime"]:
        if col in df.columns:
            df[col] = df[col].fillna("-").astype(str)

    # numeric candidate columns
    for col in ["qty", "entry", "exit", "score", "roi", "pnl_est", "pnl"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # datetime
    if "ts" in df.columns:
        df["dt"] = pd.to_datetime(df["ts"], unit="s", errors="coerce")
    else:
        df["ts"] = 0
        df["dt"] = pd.NaT

    # ✅ PnL compute fallback:
    # prefer pnl_est -> pnl -> compute from entry/exit/qty
    if "pnl_est" not in df.columns:
        df["pnl_est"] = 0.0
    if "pnl" in df.columns:
        df["pnl_est"] = df["pnl_est"].where(df["pnl_est"] != 0.0, df["pnl"])

    # compute if still 0 but has data
    # side: LONG/SHORT or BUY/SELL mixes; normalize to LONG/SHORT
    if "side" in df.columns:
        side_norm = df["side"].str.upper()
    else:
        side_norm = pd.Series(["-"] * len(df))

    has_cols = all(c in df.columns for c in ["entry", "exit", "qty"])
    if has_cols:
        entry = df["entry"].fillna(0.0)
        exitp = df["exit"].fillna(0.0)
        qty = df["qty"].fillna(0.0)

        long_mask = side_norm.isin(["LONG", "BUY"])
        short_mask = side_norm.isin(["SHORT", "SELL"])

        pnl_calc = pd.Series([0.0] * len(df), dtype="float64")
        pnl_calc[long_mask] = (exitp[long_mask] - entry[long_mask]) * qty[long_mask]
        pnl_calc[short_mask] = (entry[short_mask] - exitp[short_mask]) * qty[short_mask]

        # only fill where pnl_est is 0 and exit>0 and entry>0 and qty>0
        ok_mask = (df["pnl_est"] == 0.0) & (entry > 0) & (exitp > 0) & (qty > 0)
        df.loc[ok_mask, "pnl_est"] = pnl_calc[ok_mask]

    return df


def equity_curve_from_trades(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    if "type" not in df.columns:
        return pd.DataFrame()

    dfx = df[df["type"] == "EXIT"].copy()
    if dfx.empty:
        return pd.DataFrame()

    dfx = dfx.sort_values("dt")
    dfx["cum_pnl"] = dfx["pnl_est"].cumsum()
    return dfx[["dt", "pnl_est", "cum_pnl", "symbol", "side", "reason", "score"]]


def kpi_from_trades(df: pd.DataFrame, since_dt: datetime) -> dict:
    if df.empty or "type" not in df.columns:
        return {"trades": 0, "wins": 0, "losses": 0, "winrate": 0.0, "sum_pnl": 0.0, "avg_pnl": 0.0}

    dfx = df[(df["type"] == "EXIT") & (df["dt"] >= since_dt)].copy()
    if dfx.empty:
        return {"trades": 0, "wins": 0, "losses": 0, "winrate": 0.0, "sum_pnl": 0.0, "avg_pnl": 0.0}

    wins = int((dfx["pnl_est"] > 0).sum())
    losses = int((dfx["pnl_est"] < 0).sum())
    total = int(len(dfx))
    winrate = (wins / total) * 100.0 if total else 0.0
    sum_pnl = float(dfx["pnl_est"].sum())
    avg_pnl = float(dfx["pnl_est"].mean()) if total else 0.0
    return {"trades": total, "wins": wins, "losses": losses, "winrate": winrate, "sum_pnl": sum_pnl, "avg_pnl": avg_pnl}


# ================= STREAMLIT UI =================
st.set_page_config(page_title="ULTRA Futures Dashboard", layout="wide")
st.title("⚡ ULTRA AI Futures Dashboard")

st.sidebar.header("Controls")
auto = st.sidebar.checkbox("Auto Refresh", value=True)
refresh_sec = st.sidebar.slider("Refresh (sec)", 1, 10, 2)

signal_limit = st.sidebar.slider("Signal rows", 50, 500, 150, step=10)
trade_limit = st.sidebar.slider("Trade rows", 50, 3000, int(getattr(C, "DASHBOARD_TRADES_LIMIT", 30) * 30), step=50)

time_window = st.sidebar.selectbox("KPIs window", ["1h", "6h", "24h", "7d", "30d", "All"], index=2)

state = _safe_read_json(STATE_PATH)
signals = _safe_read_jsonl(SIGNALS_PATH, limit=int(signal_limit))
trades = _safe_read_jsonl(TRADES_PATH, limit=int(trade_limit))

df_trades = trades_to_df(trades)
df_equity = equity_curve_from_trades(df_trades)

now = datetime.now()
if time_window == "1h":
    since = now - timedelta(hours=1)
elif time_window == "6h":
    since = now - timedelta(hours=6)
elif time_window == "24h":
    since = now - timedelta(hours=24)
elif time_window == "7d":
    since = now - timedelta(days=7)
elif time_window == "30d":
    since = now - timedelta(days=30)
else:
    since = datetime.fromtimestamp(0)

kpi = kpi_from_trades(df_trades, since)

# ===== TOP METRICS =====
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Mode", state.get("mode", "-"))
c2.metric("Wallet", f"{_to_float(state.get('wallet', 0.0)):.2f}")
c3.metric("Available", f"{_to_float(state.get('available', 0.0)):.2f}")
c4.metric("Unreal", f"{_to_float(state.get('unreal', 0.0)):.2f}")
c5.metric(f"Winrate ({time_window})", f"{kpi['winrate']:.1f}%")
c6.metric(f"PnL ({time_window})", f"{kpi['sum_pnl']:.2f}")

st.caption(f"Last update: {_fmt_dt(state.get('ts', 0))} | runtime: {RUNTIME_DIR}")
st.divider()

tab_overview, tab_signals, tab_trades, tab_equity = st.tabs(["📌 Overview", "🧠 Signals", "🧾 Trades", "📈 Equity"])

# ================= OVERVIEW =================
with tab_overview:
    left, right = st.columns([1.15, 0.85])

    with left:
        st.subheader("🟢 Open Positions (Live)")
        positions = state.get("positions", []) or []
        if not positions:
            st.info("Şu an açık pozisyon yok.")
        else:
            rows = []
            for p in positions:
                loc = p.get("local", {}) or {}
                rows.append({
                    "Symbol": p.get("symbol", "-"),
                    "Side": p.get("side", "-"),
                    "Entry": _to_float(p.get("entry", 0.0)),
                    "Mark": _to_float(p.get("mark", 0.0)),
                    "PnL$ (Unreal)": _to_float(p.get("unreal", 0.0)),
                    "Score": _to_float(loc.get("score", 0.0)),
                    "Regime": str(loc.get("regime", "-")),
                    "Hard SL": _to_float(loc.get("hard_stop", 0.0)),
                    "Opened": _fmt_dt(int(loc.get("t_open", 0) or 0)),
                })

            dfp = pd.DataFrame(rows)
            sty = dfp.style.map(_pnl_cell_style, subset=["PnL$ (Unreal)"])
            st.dataframe(sty, width="stretch", hide_index=True)

    with right:
        st.subheader("🧩 Risk / Engine")
        halted = bool(state.get("halted", False))
        st.write(f"**Halted:** {'✅ YES' if halted else '❌ NO'}")
        st.write(f"**Loss streak:** {state.get('loss_streak', 0)}")
        pu = int(state.get("pause_until", 0) or 0)
        if pu > 0:
            st.write(f"**Pause until:** {_fmt_dt(pu)}")
        st.write(f"**Open count:** {state.get('open_count', 0)} / {state.get('max_positions', getattr(C, 'MAX_POSITIONS', 0))}")

        st.divider()
        st.subheader("📌 Quick Stats")
        st.write(f"**Trades ({time_window})**: {kpi['trades']} | **Wins**: {kpi['wins']} | **Losses**: {kpi['losses']}")
        st.write(f"**Avg PnL ({time_window})**: {kpi['avg_pnl']:.4f}")

# ================= SIGNALS =================
with tab_signals:
    st.subheader("🧠 Live Signal Engine")
    if not signals:
        st.warning("Henüz signal_evals.jsonl yok. Bot çalışınca oluşur.")
    else:
        df_sig = pd.DataFrame(signals).copy()
        for col in ["symbol", "regime", "bias_1h", "bias_15m", "signal", "reason"]:
            if col in df_sig.columns:
                df_sig[col] = df_sig[col].fillna("-").astype(str)
        for col in ["adx15", "atrp1m", "score", "time"]:
            if col in df_sig.columns:
                df_sig[col] = pd.to_numeric(df_sig[col], errors="coerce").fillna(0.0)

        sym_opts = sorted(df_sig["symbol"].unique().tolist()) if "symbol" in df_sig.columns else []
        sym_sel = st.multiselect("Filter symbol", options=sym_opts, default=sym_opts[:])
        show_only_none = st.checkbox("Only signal=NONE (why no trade)", value=False)

        dff = df_sig.copy()
        if sym_sel:
            dff = dff[dff["symbol"].isin(sym_sel)]
        if show_only_none and "signal" in dff.columns:
            dff = dff[dff["signal"] == "NONE"]

        cA, cB = st.columns([1.2, 0.8])

        with cA:
            st.write("### Latest signals")
            if "time" in dff.columns:
                dff2 = dff.copy()
                dff2["Time"] = dff2["time"].apply(lambda x: _fmt_dt(int(x)))
                cols = ["Time", "symbol", "regime", "bias_1h", "bias_15m", "adx15", "atrp1m", "score", "signal", "reason"]
                cols = [c for c in cols if c in dff2.columns]
                st.dataframe(dff2[cols].head(30), width="stretch", hide_index=True)
            else:
                st.dataframe(dff.head(30), width="stretch", hide_index=True)

        with cB:
            st.write("### Distributions")
            if "reason" in dff.columns and len(dff) > 0:
                st.bar_chart(dff["reason"].value_counts().head(12))
            if "regime" in dff.columns and len(dff) > 0:
                st.bar_chart(dff["regime"].value_counts())

# ================= TRADES =================
with tab_trades:
    st.subheader("🧾 Trades (History)")
    if df_trades.empty:
        st.info("Henüz trades.jsonl yok. İlk ENTRY/EXIT sonrası oluşur.")
    else:
        sym_opts = sorted(df_trades["symbol"].unique().tolist())
        type_opts = sorted(df_trades["type"].unique().tolist()) if "type" in df_trades.columns else []

        c1, c2, c3 = st.columns([0.5, 0.5, 0.7])
        with c1:
            sym_sel = st.multiselect("Symbol", sym_opts, default=sym_opts)
        with c2:
            type_sel = st.multiselect("Type", type_opts, default=type_opts)
        with c3:
            last_n = st.slider("Show last N rows", 20, 500, 150, step=10)

        dff = df_trades.copy()
        if sym_sel:
            dff = dff[dff["symbol"].isin(sym_sel)]
        if type_sel and "type" in dff.columns:
            dff = dff[dff["type"].isin(type_sel)]

        dff = dff.sort_values("dt", ascending=False).head(int(last_n)).copy()
        dff["Time"] = dff["ts"].apply(_fmt_dt)
        dff["PnL$"] = dff["pnl_est"]

        cols = ["Time", "type", "symbol", "side", "qty", "entry", "exit", "PnL$", "score", "regime", "reason"]
        cols = [c for c in cols if c in dff.columns]
        dff_show = dff[cols].copy()

        sty = dff_show.style.map(_pnl_cell_style, subset=["PnL$"])
        st.dataframe(sty, width="stretch", hide_index=True)

# ================= EQUITY =================
with tab_equity:
    st.subheader("📈 Equity Curve (from EXIT pnl)")
    if df_equity.empty:
        st.info("Equity curve için EXIT trade lazım. (En az 1 kapalı trade)")
    else:
        sym_opts = sorted(df_equity["symbol"].unique().tolist())
        sym_sel = st.multiselect("Symbols in equity", sym_opts, default=sym_opts)
        dfe = df_equity.copy()
        if sym_sel:
            dfe = dfe[dfe["symbol"].isin(sym_sel)]
        dfe = dfe.sort_values("dt")

        st.write("### Cumulative PnL")
        st.line_chart(dfe.set_index("dt")["cum_pnl"])

        st.write("### Trade PnL (per exit)")
        st.bar_chart(dfe.set_index("dt")["pnl_est"])

# ================= AUTO REFRESH =================
if auto:
    time.sleep(int(refresh_sec))
    st.rerun()
