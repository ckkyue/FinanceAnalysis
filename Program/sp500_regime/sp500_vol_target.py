"""
Volatility targeting on the S&P 500 index, monthly rebalance.

Strategy:
- Asset: ^GSPC (S&P 500 price index) with uninvested capital in cash (3% rf).
- At the first trading day of each month, estimate S&P 500 annualised vol from
  daily returns through that close using either EWMA (lambda=0.94) or a rolling
  window (20 / 60 / 252 trading days).
- Exposure = min(target_vol / estimated_vol, 1.0): capped at 100%, no leverage.
- Rebalance monthly; weights drift daily between rebalances.
- Fee: 0.1% per trade leg (cost = 0.1% * 2 * one-way half-L1 turnover).

Comparison: buy-and-hold ^GSPC over the same backtest window.

Outputs in "Result/sp500_regime/":
- sp500_vol_target_results.csv  (EWMA target-vol table + buy-and-hold)
- sp500_vol_target_grid.csv     (estimator x target-vol sensitivity grid)
- sp500_vol_target_nav.png

Run from anywhere (the script resolves the repository root itself):

    MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sp500_regime/sp500_vol_target.py
"""

# ==============================================================================
# 0. ENVIRONMENT BOOTSTRAP
# ==============================================================================
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
for p in (str(ROOT), str(ROOT / "Program")):
    if p not in sys.path:
        sys.path.insert(0, p)

# ==============================================================================
# 1. IMPORTS
# ==============================================================================
import numpy as np
import pandas as pd

from core.data.calendar import MarketClock
from core.data.factory import build_price_provider

import sector_rotation as sr

# ==============================================================================
# 2. CONSTANTS
# ==============================================================================
RESULT_DIR = "Result/sp500_regime"
OUTPUT_RESULTS = f"{RESULT_DIR}/sp500_vol_target_results.csv"
OUTPUT_GRID = f"{RESULT_DIR}/sp500_vol_target_grid.csv"
OUTPUT_FIG = f"{RESULT_DIR}/sp500_vol_target_nav.png"

TICKER = "^GSPC"
TRADING_DAYS = 252
FEE_RATE = 0.001                # 0.1% per trade leg
EWMA_LAMBDA = sr.EWMA_LAMBDA    # 0.94
WARMUP_DAYS = 252

TARGET_VOLS = [0.10, 0.15, 0.20, 0.25]
EWMA_TARGET = 0.15
ESTIMATORS = [
    ("EWMA λ=0.94", "ewma", EWMA_LAMBDA),
    ("Rolling 20d", "rolling", 20),
    ("Rolling 60d", "rolling", 60),
    ("Rolling 252d", "rolling", 252),
]


# ==============================================================================
# 3. VOL ESTIMATION & BACKTEST
# ==============================================================================
def estimate_annual_vol(
    daily_rets: pd.Series,
    d: pd.Timestamp,
    method: str,
    param: float,
) -> float:
    """Annualised volatility estimate using daily returns up to and including d."""
    hist = daily_rets.loc[:d]
    if method == "ewma":
        if len(hist) < 21:
            return float("nan")
        ewma_var = hist.pow(2).ewm(alpha=1.0 - param, adjust=False).mean().iloc[-1]
        return float(np.sqrt(ewma_var) * np.sqrt(TRADING_DAYS))
    if method == "rolling":
        window = int(param)
        if len(hist) < window:
            return float("nan")
        return float(hist.tail(window).std() * np.sqrt(TRADING_DAYS))
    raise ValueError(f"Unknown vol method: {method}")


def run_vol_target(
    prices: pd.Series,
    target_vol: float,
    method: str = "ewma",
    param: float = EWMA_LAMBDA,
    max_scale: float = 1.0,
    fee_rate: float = FEE_RATE,
    warmup_days: int = WARMUP_DAYS,
    margin_rate: float = sr.MARGIN_RATE,
) -> dict:
    """Vectorised monthly vol-targeting backtest on a single price series.

    When max_scale > 1, the excess risky exposure is funded by borrowing at
    margin_rate (5% p.a.); idle cash still earns the 3% risk-free rate.
    """
    daily_rets = prices.pct_change(fill_method=None).dropna()
    borrow_daily = (1.0 + margin_rate) ** (1.0 / TRADING_DAYS) - 1.0
    rebalance_dates = sr.get_rebalance_dates(
        prices.index, rebalance_freq="monthly", min_history_days=warmup_days
    )
    if len(rebalance_dates) < 2:
        raise ValueError("Not enough history for monthly backtest.")
    t0 = rebalance_dates[0]

    def target_exposure(d: pd.Timestamp) -> float:
        vol = estimate_annual_vol(daily_rets, d, method, param)
        if not np.isfinite(vol) or vol <= 0:
            return 0.0
        return float(min(target_vol / vol, max_scale))

    exposure = target_exposure(t0)
    risky_w = exposure
    cash_w = 1.0 - exposure
    nav_level = 1.0
    nav_records = [(t0, nav_level)]
    turnovers: list[float] = []
    exposures = [exposure]

    n_reb = len(rebalance_dates)
    for k, reb_date in enumerate(rebalance_dates):
        next_reb = rebalance_dates[k + 1] if k + 1 < n_reb else None
        if next_reb is None:
            idx = daily_rets.index[daily_rets.index > reb_date]
        else:
            idx = daily_rets.index[(daily_rets.index > reb_date) & (daily_rets.index <= next_reb)]
        if len(idx) == 0:
            continue
        r = daily_rets.loc[idx]
        cum = (1.0 + r).cumprod()
        risky_part = (cum * risky_w).to_numpy()
        cash_ret_daily = sr.DAILY_RF_RET if cash_w >= 0 else borrow_daily
        cash_factor = (1.0 + cash_ret_daily) ** np.arange(1, len(idx) + 1)
        port_factor = risky_part + cash_w * cash_factor
        path = nav_level * port_factor
        for date, level in zip(idx, path):
            nav_records.append((date, float(level)))

        total_end = float(port_factor[-1])
        risk_drift = risky_w * float(cum.iloc[-1]) / total_end if total_end > 0 else 0.0
        cash_drift = cash_w * float(cash_factor[-1]) / total_end if total_end > 0 else 1.0
        nav_level = float(path[-1])

        if next_reb is not None:
            new_exposure = target_exposure(next_reb)
            turnover = 0.5 * (abs(new_exposure - risk_drift) + abs((1.0 - new_exposure) - cash_drift))
            turnovers.append(turnover)
            if fee_rate > 0.0:
                nav_level *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (next_reb, nav_level)
            risky_w = new_exposure
            cash_w = 1.0 - new_exposure
            exposures.append(new_exposure)

    nav = pd.Series(
        [v for _, v in nav_records],
        index=pd.DatetimeIndex([d for d, _ in nav_records]),
    )
    avg_turnover_pct = float(np.mean(turnovers)) * 100.0 if turnovers else 0.0
    return {
        "nav": nav,
        "annual_turnover_pct": avg_turnover_pct * 12.0,
        "avg_exposure_pct": float(np.mean(exposures)) * 100.0,
        "min_exposure_pct": float(np.min(exposures)) * 100.0,
        "max_exposure_pct": float(np.max(exposures)) * 100.0,
        "inception": t0,
        "n_rebalances": len(rebalance_dates),
    }


def metrics_row(label: str, res: dict, **meta) -> dict:
    s = sr.summarize_series(res["nav"], res["annual_turnover_pct"])
    row = {"Strategy": label, **meta}
    row.update({
        "CAGR (%)": s["CAGR (%)"],
        "Ann Vol (%)": s["Ann Vol (%)"],
        "Sharpe": s["Sharpe"],
        "Sortino": s["Sortino"],
        "MDD (%)": s["MDD (%)"],
        "Calmar": s["Calmar"],
        "Turnover (%/yr)": s["Turnover (%/yr)"],
        "Avg Exposure (%)": round(res["avg_exposure_pct"], 2),
        "Min Exposure (%)": round(res["min_exposure_pct"], 2),
        "Max Exposure (%)": round(res["max_exposure_pct"], 2),
    })
    return row


# ==============================================================================
# 4. MAIN
# ==============================================================================
def main() -> None:
    provider = build_price_provider()
    end_date = MarketClock(TICKER).latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    prices = sr._extract_price_series(
        provider.get_prices(TICKER, sr.PRICE_HISTORY_START, request_end), TICKER
    ).sort_index()
    print(f"{TICKER}: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d} ({len(prices)} rows)")

    # ---- EWMA table across target vols ----
    rows = []
    navs = {}
    baseline_res = None
    for target in TARGET_VOLS:
        res = run_vol_target(prices, target_vol=target, method="ewma", param=EWMA_LAMBDA)
        rows.append(metrics_row(
            f"Vol target {target:.0%} (EWMA λ=0.94)",
            res, Target_Vol=target, Estimator="EWMA 0.94",
        ))
        navs[target] = res["nav"]
        if abs(target - EWMA_TARGET) < 1e-12:
            baseline_res = res

    t0 = baseline_res["inception"]
    bench = prices.loc[t0:]
    bench_nav = bench / bench.iloc[0]
    bh = sr.summarize_series(bench_nav)
    benchmark_row = {
        "Strategy": "Buy & hold ^GSPC",
        "Target_Vol": np.nan,
        "Estimator": "buy-and-hold",
        "CAGR (%)": bh["CAGR (%)"],
        "Ann Vol (%)": bh["Ann Vol (%)"],
        "Sharpe": bh["Sharpe"],
        "Sortino": bh["Sortino"],
        "MDD (%)": bh["MDD (%)"],
        "Calmar": bh["Calmar"],
        "Turnover (%/yr)": bh["Turnover (%/yr)"],
        "Avg Exposure (%)": 100.0,
        "Min Exposure (%)": 100.0,
        "Max Exposure (%)": 100.0,
    }
    rows.append(benchmark_row)

    results = pd.DataFrame(rows)
    print(f"\n=== S&P 500 vol targeting (monthly, net of 0.1%/leg fee) ===")
    print(f"Backtest window: {t0:%Y-%m-%d} to {baseline_res['nav'].index[-1]:%Y-%m-%d} "
          f"({baseline_res['n_rebalances']} monthly rebalances)")
    print(results.to_string(index=False))
    os.makedirs(RESULT_DIR, exist_ok=True)
    results.to_csv(OUTPUT_RESULTS, index=False)

    # ---- Estimator x target-vol sensitivity grid ----
    grid_rows = []
    for est_label, method, param in ESTIMATORS:
        for target in TARGET_VOLS:
            res = run_vol_target(prices, target_vol=target, method=method, param=param)
            grid_rows.append(metrics_row(
                f"{est_label} @ {target:.0%}",
                res, Target_Vol=target, Estimator=est_label,
            ))
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(OUTPUT_GRID, index=False)
    print("\n=== Estimator sensitivity (vol target 15%) ===")
    print(grid[grid["Target_Vol"] == EWMA_TARGET].to_string(index=False))

    # ---- Leverage comparison: exposure cap 1x / 2x / 3x / unlimited ----
    lev_rows = []
    for cap in (1.0, 2.0, 3.0, float("inf")):
        for target in TARGET_VOLS:
            res = run_vol_target(
                prices, target_vol=target, method="ewma", param=EWMA_LAMBDA,
                max_scale=cap, margin_rate=sr.MARGIN_RATE,
            )
            cap_label = "uncapped" if not np.isfinite(cap) else f"{cap:.0f}x"
            lev_rows.append(metrics_row(
                f"Cap {cap_label} @ {target:.0%}",
                res, Target_Vol=target, Max_Scale=cap_label,
            ))
    lev = pd.DataFrame(lev_rows)
    OUTPUT_LEVERAGE = f"{RESULT_DIR}/sp500_vol_target_leverage.csv"
    lev.to_csv(OUTPUT_LEVERAGE, index=False)
    print("\n=== Leverage comparison (EWMA, financing cost 5% on borrowed exposure) ===")
    print(lev[lev["Target_Vol"] == EWMA_TARGET].to_string(index=False))

    # ---- NAV plot ----
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.plot(bench_nav.index, bench_nav, label="Buy & hold ^GSPC", color="black", linewidth=1.6)
    colors = {0.10: "tab:blue", 0.15: "tab:green", 0.20: "tab:orange", 0.25: "tab:red"}
    for target in TARGET_VOLS:
        nav = navs[target]
        ax.plot(nav.index, nav, label=f"Vol target {target:.0%} (EWMA)", color=colors[target], linewidth=1.4)
    ax.set_title("S&P 500: volatility targeting vs buy-and-hold (monthly, net of 0.1%/leg fee)")
    ax.set_ylabel("NAV (start = 1.0)")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG, dpi=150)
    plt.close(fig)
    print(f"\nSaved outputs: {OUTPUT_RESULTS}, {OUTPUT_GRID}, {OUTPUT_FIG}")


if __name__ == "__main__":
    main()
