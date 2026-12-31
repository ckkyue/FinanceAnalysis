"""Shared consolidated result files for Program/momentum scripts."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Result" / "momentum"
METRICS_FILE = OUT_DIR / "metrics.csv"
EQUITY_FILE = OUT_DIR / "equity_curves.csv"
HOLDINGS_FILE = OUT_DIR / "holdings.csv"
DIAGNOSTICS_FILE = OUT_DIR / "data_diagnostics.csv"
FIGURE_FILE = OUT_DIR / "monthly_performance.png"

HOLDING_COLS = [
    "Strategy", "Side", "Ticker", "Bloomberg Name", "Company Name",
    "ISIN", "Weight", "Momentum", "Rebalance Date",
]


def upsert_results(metrics_df=None, equity_df=None, holdings_df=None, diagnostics_df=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if metrics_df is not None and not metrics_df.empty:
        m = metrics_df.copy()
        if "Portfolio" not in m.columns:
            m = m.rename(columns={m.columns[0]: "Portfolio"})
        if METRICS_FILE.exists():
            old = pd.read_csv(METRICS_FILE)
            old = old[~old["Portfolio"].isin(m["Portfolio"])]
            m = pd.concat([old, m], ignore_index=True)
        m.to_csv(METRICS_FILE, index=False)

    if equity_df is not None and not equity_df.empty:
        eq = equity_df.copy()
        if EQUITY_FILE.exists():
            old = pd.read_csv(EQUITY_FILE, index_col=0, parse_dates=True)
            old = old.drop(columns=[c for c in eq.columns if c in old.columns], errors="ignore")
            eq = old.join(eq, how="outer")
        eq = eq.sort_index()
        eq.index.name = "Date"
        eq.to_csv(EQUITY_FILE)

    if holdings_df is not None and not holdings_df.empty:
        h = holdings_df.copy()
        for col in HOLDING_COLS:
            if col not in h.columns:
                h[col] = ""
        h = h[HOLDING_COLS]
        if HOLDINGS_FILE.exists():
            old = pd.read_csv(HOLDINGS_FILE)
            old = old[~old["Strategy"].isin(h["Strategy"])]
            h = pd.concat([old, h], ignore_index=True)
        h.to_csv(HOLDINGS_FILE, index=False)

    if diagnostics_df is not None and not diagnostics_df.empty:
        d = diagnostics_df.copy()
        if DIAGNOSTICS_FILE.exists():
            old = pd.read_csv(DIAGNOSTICS_FILE)
            key_cols = [c for c in ["Ticker", "Source", "File", "Reason"] if c in old.columns and c in d.columns]
            if key_cols:
                keys = set(map(tuple, d[key_cols].astype(str).to_numpy()))
                mask = ~old[key_cols].astype(str).apply(tuple, axis=1).isin(keys)
                d = pd.concat([old[mask], d], ignore_index=True)
            else:
                d = pd.concat([old, d], ignore_index=True)
        d.sort_values(["Reason", "Ticker"]).to_csv(DIAGNOSTICS_FILE, index=False)

    _save_combined_figure()


def _save_combined_figure():
    if not EQUITY_FILE.exists():
        return
    eq = pd.read_csv(EQUITY_FILE, index_col=0, parse_dates=True).sort_index()
    if eq.empty:
        return
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    for col in eq.columns:
        lw = 1.6 if col in {"SPY", "QQQ"} else 1.1
        ax1.plot(eq.index, eq[col], label=col, lw=lw)
        dd = eq[col] / eq[col].cummax() - 1.0
        ax2.plot(eq.index, dd, lw=1.0, label=col)
    ax1.set_title("SP1500 momentum / filter strategies")
    ax1.set_ylabel("Growth of $1")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7, ncol=2)
    ax2.set_title("Drawdowns")
    ax2.set_ylabel("Drawdown")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_FILE, dpi=150)
    plt.close(fig)
