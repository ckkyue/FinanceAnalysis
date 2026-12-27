"""
Extended 15-asset rotation: baseline, stability scan, extra-ETF tests, HRP, and TSMOM.

Consolidated script replacing extended_15.py, extended_15.py,
extended_15.py, and extended_15.py.

Universe: 9 Select Sector SPDRs + GLD, TLT, AAXJ, VGK + return-chained spliced
Communication Services (IYZ before XLC) and Real Estate (IYR before XLRE).
Backtest history starts after 252-day warmup (2009-09-01).

Tasks:
- stability: baseline extended 15-asset performance + parameter stability grid
- extra    : add TQQQ / TECL / IEF / SHY to the 15-asset universe (common window)
- hrp      : inverse-vol vs HRP weighting on the extended 15-asset universe
- tsmom    : time-series momentum on the extended 15-asset universe
- all      : run all four tasks (default)

All backtests use a 0.1% fee per trade leg (cost = 0.1% * 2 * one-way turnover).

Run from anywhere (the script resolves the repository root itself):

    MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/extended_15.py [stability|extra|hrp|tsmom|all]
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
OUTPUT_DIR = f"{sr.RESULT_ROOT}/extended_15"
OUTPUT_PERF = f"{OUTPUT_DIR}/ext15_performance_full.csv"
OUTPUT_STABILITY = f"{OUTPUT_DIR}/ext15_stability_results.csv"
OUTPUT_FIG_NAV = f"{OUTPUT_DIR}/ext15_nav.png"
OUTPUT_FIG_STABILITY = f"{OUTPUT_DIR}/ext15_stability_heatmaps.png"

FEE_RATE = 0.001
RISK_FREE_RATE = sr.RISK_FREE_RATE
DAILY_RF_RET = sr.DAILY_RF_RET

BASE_SYMBOLS = ["XLE", "XLB", "XLI", "XLY", "XLP", "XLV", "XLF", "XLK", "XLU",
                "GLD", "TLT", "AAXJ", "VGK", "IYZ", "IYR"]
SECTOR_ORDER = ["XLE", "XLB", "XLI", "XLY", "XLP", "XLV", "XLF", "XLK", "XLU",
                "XLC", "XLRE", "GLD", "TLT", "AAXJ", "VGK"]

TOP_NS = [1, 2, 3, 4]
MOM_LOOKBACKS = [126, 252, 504]
VOL_WINDOWS = [30, 60, 120]
VOL_TARGETS = [None, 0.20]
TOP_SKIP = 21


# ==============================================================================
# 3. DATA BUILD & SPLICING
# ==============================================================================
def _series_from_provider(provider, ticker: str, start: str, end: str) -> pd.Series:
    df = provider.get_prices(ticker, start, end)
    if df is None or df.empty:
        raise ValueError(f"Failed to retrieve {ticker}.")
    return sr._extract_price_series(df, ticker)


def splice_returns(
    proxy: pd.Series,
    actual: pd.Series,
    base_index: pd.DatetimeIndex,
    label: str,
) -> pd.Series:
    """
    Return-chain a spliced price series on base_index.

    Uses proxy daily returns through the actual fund's first trading day, then
    actual daily returns from the following day onward. The splice point is the
    first date where actual has a valid previous close, so there is no jump.
    """
    actual_on_base = actual.reindex(base_index)
    missing_after_start = actual_on_base.loc[actual.index[0]:].isna().sum()
    actual_ret = actual_on_base.ffill().pct_change()

    proxy_ret = proxy.pct_change().reindex(base_index)
    ret = proxy_ret.copy()
    mask_after = base_index > actual.index[0]
    ret.loc[mask_after] = actual_ret.loc[mask_after]
    ret = ret.fillna(0.0)

    price = (1.0 + ret).cumprod() * 100.0
    price.name = label

    # Diagnostic: overlap correlation of proxy and actual daily returns
    overlap = pd.concat([proxy_ret.rename("proxy"), actual_ret.rename("actual")], axis=1).dropna()
    corr = overlap.corr().iloc[0, 1] if len(overlap) > 5 else np.nan
    print(
        f"[splice] {label}: proxy through {actual.index[0]:%Y-%m-%d}, "
        f"actual after; overlap days={len(overlap)}, daily-return corr={corr:.3f}; "
        f"missing actual days after start={missing_after_start}"
    )
    return price


def build_extended_prices(provider, end: str) -> pd.DataFrame:
    """Fetch all required series and build the 15-asset spliced price panel."""
    raw = {t: _series_from_provider(provider, t, sr.PRICE_HISTORY_START, end) for t in BASE_SYMBOLS}
    raw["XLC"] = _series_from_provider(provider, "XLC", sr.PRICE_HISTORY_START, end)
    raw["XLRE"] = _series_from_provider(provider, "XLRE", sr.PRICE_HISTORY_START, end)

    base = pd.concat([raw[t] for t in BASE_SYMBOLS], axis=1, join="inner").dropna()
    base.columns = BASE_SYMBOLS

    xlc_spliced = splice_returns(raw["IYZ"], raw["XLC"], base.index, "XLC (IYZ pre-2018)")
    xlre_spliced = splice_returns(raw["IYR"], raw["XLRE"], base.index, "XLRE (IYR pre-2015)")

    prices = base.drop(columns=["IYZ", "IYR"]).copy()
    prices["XLC"] = xlc_spliced
    prices["XLRE"] = xlre_spliced
    prices = prices[SECTOR_ORDER].sort_index()
    print(f"Extended 15-asset data: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d} "
          f"({len(prices)} rows)")
    print("Common start limited by: AAXJ (2008-08-15), GLD (2004), VGK (2005), TLT (2002)")
    return prices


# ==============================================================================
# 4. PRECOMPUTE & BACKTEST ENGINE
# ==============================================================================
def prepare_data(prices: pd.DataFrame) -> dict:
    daily_rets = prices.pct_change(fill_method=None).dropna()
    return {"prices": prices.sort_index(), "daily_rets": daily_rets, "score_cache": {}}


def get_scores(data: dict, lookback: int, skip: int = TOP_SKIP) -> pd.DataFrame:
    key = (lookback, skip)
    if key not in data["score_cache"]:
        prices = data["prices"]
        daily_rets = data["daily_rets"]
        vol = daily_rets.rolling(lookback).std()
        # matches sr.calc_vol_adj_momentum when lookback=252, skip=21
        scores = (prices.shift(skip - 1) / prices.shift(lookback - 1) - 1.0) / vol.reindex(prices.index)
        data["score_cache"][key] = scores
    return data["score_cache"][key]


def run_backtest(
    data: dict,
    top_n: int = 2,
    mom_lookback: int = 252,
    vol_window: int = 60,
    vol_target: float | None = None,
    rebalance_freq: str = "monthly",
    fee_rate: float = FEE_RATE,
) -> dict:
    """Vectorised top-N inverse-vol rotation backtest with 0.1% fee per trade leg."""
    prices = data["prices"]
    daily_rets = data["daily_rets"]
    scores = get_scores(data, mom_lookback)
    rebalance_dates = sr.get_rebalance_dates(
        prices.index, rebalance_freq=rebalance_freq, min_history_days=max(mom_lookback, vol_window)
    )
    t0 = rebalance_dates[0]

    def state(d: pd.Timestamp):
        row = scores.loc[d].dropna().sort_values(ascending=False)
        selected = row.index[:top_n].tolist()
        vols = daily_rets.loc[:d, selected].tail(vol_window).std()
        inv = 1.0 / vols
        if inv.isna().any() or not np.isfinite(inv).all() or inv.sum() <= 0:
            weights = pd.Series(1.0 / len(selected), index=selected)
        else:
            weights = inv / inv.sum()

        if vol_target is None:
            scale = 1.0
        else:
            port_rets = (daily_rets.loc[:d, selected] * weights.reindex(selected)).sum(axis=1)
            if len(port_rets) >= 21:
                ewma_var = port_rets.pow(2).ewm(alpha=1.0 - sr.EWMA_LAMBDA, adjust=False).mean().iloc[-1]
                ewma_vol = float(np.sqrt(ewma_var) * np.sqrt(252))
                scale = min(vol_target / ewma_vol, 1.0) if ewma_vol > 0 else 1.0
            else:
                scale = 1.0

        risky = pd.Series(0.0, index=prices.columns, dtype=float)
        risky.loc[selected] = weights.reindex(selected) * scale
        return risky, 1.0 - scale, scale

    risky_w, cash_w, scale0 = state(t0)
    nav_level = 1.0
    nav_records = [(t0, nav_level)]
    turnovers: list[float] = []
    exposures = [scale0]
    selection_counts = {t: 0 for t in prices.columns}
    for t in risky_w[risky_w > 0].index:
        selection_counts[t] += 1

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
        sel = [t for t in risky_w.index if risky_w.loc[t] > 0]
        cum = (1.0 + r[sel]).cumprod()
        risky_part = (cum * risky_w.loc[sel]).sum(axis=1).to_numpy()
        cash_factor = (1.0 + DAILY_RF_RET) ** np.arange(1, len(idx) + 1)
        port_factor = risky_part + cash_w * cash_factor
        path = nav_level * port_factor
        for date, level in zip(idx, path):
            nav_records.append((date, float(level)))

        total_end = float(port_factor[-1])
        risk_drift = pd.Series(0.0, index=prices.columns, dtype=float)
        risk_drift.loc[sel] = risky_w.loc[sel] * cum.iloc[-1] / total_end
        cash_drift = cash_w * float(cash_factor[-1]) / total_end
        nav_level = float(path[-1])

        if next_reb is not None:
            new_risky, new_cash, new_scale = state(next_reb)
            turnover = 0.5 * (float(np.abs(new_risky - risk_drift).sum()) + abs(new_cash - cash_drift))
            turnovers.append(turnover)
            if fee_rate > 0.0:
                nav_level *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (next_reb, nav_level)
            risky_w, cash_w = new_risky, new_cash
            exposures.append(new_scale)
            for t in risky_w[risky_w > 0].index:
                selection_counts[t] += 1

    nav_series = pd.Series([v for _, v in nav_records], index=pd.DatetimeIndex([d for d, _ in nav_records]))
    avg_turnover_pct = float(np.mean(turnovers)) * 100.0 if turnovers else 0.0
    periods_per_year = 12 if rebalance_freq == "monthly" else 4
    return {
        "nav": nav_series,
        "annual_turnover_pct": avg_turnover_pct * periods_per_year,
        "avg_turnover_pct": avg_turnover_pct,
        "avg_exposure_pct": float(np.mean(exposures)) * 100.0,
        "min_exposure_pct": float(np.min(exposures)) * 100.0,
        "max_exposure_pct": float(np.max(exposures)) * 100.0,
        "selection_counts": selection_counts,
        "inception": t0,
        "rebalance_dates": rebalance_dates,
    }


def row_from_result(res: dict, **meta) -> dict:
    s = sr.summarize_series(res["nav"], res["annual_turnover_pct"])
    row = dict(meta)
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
# 5. MAIN
# ==============================================================================
def run_stability() -> None:
    provider = build_price_provider()
    end_date = MarketClock("^GSPC").latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    prices = build_extended_prices(provider, request_end)
    data = prepare_data(prices)

    # Verify momentum score formula matches sr.calc_vol_adj_momentum at 252/21
    chk_date = prices.index[int(len(prices) * 0.7)]
    chk_prices = prices.loc[:chk_date]
    chk_rets = chk_prices.pct_change(fill_method=None).dropna()
    expected = sr.calc_vol_adj_momentum(chk_prices["XLK"], chk_rets["XLK"])
    actual = get_scores(data, 252).loc[chk_date, "XLK"]
    print(f"Momentum formula check ({chk_date:%Y-%m-%d}, XLK): expected {expected:.8f}, actual {actual:.8f}")

    # Benchmark ^GSPC
    bench = _series_from_provider(provider, "^GSPC", sr.PRICE_HISTORY_START, request_end)
    bench = bench.reindex(prices.index).dropna()

    # ---- Baseline and headline variants ----
    baseline = run_backtest(data, top_n=2, mom_lookback=252, vol_window=60, vol_target=None)
    baseline_vol = run_backtest(data, top_n=2, mom_lookback=252, vol_window=60, vol_target=0.20)
    quarterly = run_backtest(data, top_n=2, mom_lookback=252, vol_window=60, vol_target=None, rebalance_freq="quarterly")
    quarterly_vol = run_backtest(data, top_n=2, mom_lookback=252, vol_window=60, vol_target=0.20, rebalance_freq="quarterly")

    t0 = baseline["inception"]
    print(f"\n=== Extended 15-asset baseline (monthly, fee 0.1%/trade leg) ===")
    print(f"Backtest window: {t0:%Y-%m-%d} to {baseline['nav'].index[-1]:%Y-%m-%d} "
          f"({len(baseline['nav'])} trading days, {len(baseline['rebalance_dates'])} rebalances)")

    perf_rows = []
    for label, res in (
        ("Base (monthly)", baseline),
        ("Base + 20% EWMA vol target (monthly)", baseline_vol),
        ("Base (quarterly)", quarterly),
        ("Base + 20% EWMA vol target (quarterly)", quarterly_vol),
    ):
        perf_rows.append(row_from_result(res, Strategy=label))
    # benchmark metrics on same index
    bench_nav = bench / bench.iloc[0]
    # Normalize to baseline first date
    bench_nav = bench / bench.loc[t0]
    bench_s = sr.summarize_series(bench_nav.loc[t0:])
    perf_rows.append({"Strategy": "^GSPC (S&P 500)", **bench_s.to_dict()})
    perf = pd.DataFrame(perf_rows).set_index("Strategy")
    print(perf.to_string())
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    perf.to_csv(OUTPUT_PERF)

    # ---- Stability grid ----
    print("\n=== Stability grid (monthly, fee 0.1%/trade leg) ===")
    rows = []
    for top_n in TOP_NS:
        for lookback in MOM_LOOKBACKS:
            for vol_window in VOL_WINDOWS:
                for vol_target in VOL_TARGETS:
                    res = run_backtest(data, top_n=top_n, mom_lookback=lookback,
                                       vol_window=vol_window, vol_target=vol_target)
                    rows.append(row_from_result(
                        res, TopN=top_n, Mom_Lookback=lookback, Vol_Window=vol_window,
                        Vol_Target=0.0 if vol_target is None else vol_target,
                        Rebalance="monthly", Note="",
                    ))
    # schedule and target level tests
    for freq in ("monthly", "quarterly"):
        for vol_target in VOL_TARGETS:
            res = run_backtest(data, top_n=2, mom_lookback=252, vol_window=60,
                               vol_target=vol_target, rebalance_freq=freq)
            rows.append(row_from_result(
                res, TopN=2, Mom_Lookback=252, Vol_Window=60,
                Vol_Target=0.0 if vol_target is None else vol_target,
                Rebalance=freq, Note="schedule test",
            ))
    for target in (0.15, 0.25):
        res = run_backtest(data, top_n=2, mom_lookback=252, vol_window=60, vol_target=target)
        rows.append(row_from_result(
            res, TopN=2, Mom_Lookback=252, Vol_Window=60, Vol_Target=target,
            Rebalance="monthly", Note="vol level test",
        ))

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_STABILITY, index=False)
    print(results.to_string(index=False))

    # Summary by vol target
    main_grid = results[results["Note"] == ""]
    print("\n=== Stability ranges (main grid) ===")
    for vol, part in main_grid.groupby("Vol_Target"):
        print(
            f"Vol target {vol:.0%}: Sharpe {part['Sharpe'].min():.3f}..{part['Sharpe'].max():.3f} "
            f"(median {part['Sharpe'].median():.3f}); "
            f"CAGR {part['CAGR (%)'].min():.2f}%..{part['CAGR (%)'].max():.2f}% "
            f"(median {part['CAGR (%)'].median():.2f}%); "
            f"MDD {part['MDD (%)'].max():.2f}%..{part['MDD (%)'].min():.2f}% "
            f"(median {part['MDD (%)'].median():.2f}%)"
        )

    # Pivot Sharpe for vol_window=60
    print("\n=== Sharpe pivots (vol_window=60; rows TopN, cols Momentum lookback) ===")
    for vol in (0.0, 0.20):
        part = main_grid[(main_grid["Vol_Target"] == vol) & (main_grid["Vol_Window"] == 60)]
        pivot = part.pivot(index="TopN", columns="Mom_Lookback", values="Sharpe").reindex(
            index=TOP_NS, columns=MOM_LOOKBACKS
        )
        print(f"\nVol target {vol:.0%}:")
        print(pivot.to_string())

    # ---- Plots ----
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6.5))
    nav0 = baseline["nav"]
    ax.plot(nav0.index, nav0, label="Extended 15-asset base (monthly)", color="tab:red", linewidth=1.6)
    ax.plot(baseline_vol["nav"].index, baseline_vol["nav"], label="Extended 15 + 20% EWMA vol target",
            color="tab:green", linewidth=1.8)
    qnav = quarterly["nav"]
    ax.plot(qnav.index, qnav, label="Extended 15 base (quarterly)", color="tab:orange", linewidth=1.3)
    ax.plot(nav0.index, bench_nav.loc[nav0.index], label="^GSPC (S&P 500)", color="tab:blue", linewidth=1.4)
    ax.set_title(f"Extended 15-asset rotation (spliced XLC/XLRE), {t0:%Y-%m} to {nav0.index[-1]:%Y-%m} (net of fee)")
    ax.set_ylabel("NAV (normalised to 1.0 at start)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG_NAV, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, vol in zip(axes, (0.0, 0.20)):
        part = main_grid[(main_grid["Vol_Target"] == vol) & (main_grid["Vol_Window"] == 60)]
        pivot = part.pivot(index="TopN", columns="Mom_Lookback", values="Sharpe").reindex(
            index=TOP_NS, columns=MOM_LOOKBACKS
        )
        im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="viridis")
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                ax.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center", color="white", fontsize=11)
        ax.set_xticks(range(len(MOM_LOOKBACKS)), labels=[str(x) for x in MOM_LOOKBACKS])
        ax.set_yticks(range(len(TOP_NS)), labels=[str(x) for x in TOP_NS])
        ax.set_xlabel("Momentum lookback (days)")
        ax.set_title(f"Sharpe, vol target {'off' if vol == 0 else f'{vol:.0%}'}, vol window 60")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Extended 15-asset stability (topN x momentum lookback)")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG_STABILITY, dpi=150)
    plt.close(fig)

    print(f"\nSaved outputs: {OUTPUT_PERF}, {OUTPUT_STABILITY}, {OUTPUT_FIG_NAV}, {OUTPUT_FIG_STABILITY}")


# ==============================================================================
# EXTRA ETF TEST: TQQQ / TECL / IEF / SHY (former extended_15.py)
# ==============================================================================
EXTRA_OUTPUT_COMPARISON = f"{OUTPUT_DIR}/ext15_extra_comparison.csv"
EXTRA_OUTPUT_STABILITY = f"{OUTPUT_DIR}/ext15_extra_stability.csv"
EXTRA_OUTPUT_FIG = f"{OUTPUT_DIR}/ext15_extra_nav.png"
EXTRA_TICKERS = ["TQQQ", "TECL", "IEF", "SHY"]
EXTRA_VARIANTS = [
    ("15 base", []),
    ("+ TQQQ", ["TQQQ"]),
    ("+ TECL", ["TECL"]),
    ("+ IEF", ["IEF"]),
    ("+ SHY", ["SHY"]),
    ("+ TQQQ+TECL", ["TQQQ", "TECL"]),
    ("+ IEF+SHY", ["IEF", "SHY"]),
    ("+ all 4", EXTRA_TICKERS),
]


def run_extra() -> None:
    provider = build_price_provider()
    end_date = MarketClock("^GSPC").latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    prices15 = build_extended_prices(provider, request_end)
    extras = {
        t: _series_from_provider(provider, t, sr.PRICE_HISTORY_START, request_end)
        for t in EXTRA_TICKERS
    }
    extra_df = pd.concat(extras, axis=1, join="inner").dropna()
    extra_df.columns = EXTRA_TICKERS
    common_index = prices15.index.intersection(extra_df.index)
    print(
        f"Common comparison window: {common_index[0]:%Y-%m-%d} to {common_index[-1]:%Y-%m-%d} "
        f"({len(common_index)} rows; limited by TQQQ 2010-02-11)"
    )

    prices_base = prices15.reindex(common_index)

    def make_panel(extra_list):
        panel = prices_base.copy()
        for t in extra_list:
            panel[t] = extra_df[t].reindex(common_index)
        return panel.sort_index()

    # ---- Main comparison ----
    rows = []
    navs = {}
    selection_by_variant = {}
    for label, extra_list in EXTRA_VARIANTS:
        panel = make_panel(extra_list)
        data = prepare_data(panel)
        for vol_target in (None, 0.20):
            res = run_backtest(
                data, top_n=2, mom_lookback=252, vol_window=60,
                vol_target=vol_target, fee_rate=FEE_RATE,
            )
            row = row_from_result(
                res, Variant=label, Universe=label,
                Vol_Target=0.0 if vol_target is None else vol_target,
                Assets=len(panel.columns),
            )
            rows.append(row)
            key = (label, vol_target is not None)
            navs[key] = res["nav"]
            if label == "+ all 4" and vol_target is None:
                selection_by_variant = res["selection_counts"]

    res_df = pd.DataFrame(rows)
    print("\n=== Extended 15-asset with extra ETFs (monthly, net of fee) ===")
    print(res_df.to_string(index=False))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    res_df.to_csv(EXTRA_OUTPUT_COMPARISON, index=False)

    print("\n=== Selection frequency, + all 4 (baseline vol target off) ===")
    sel = pd.Series(selection_by_variant).sort_values(ascending=False)
    print(sel[sel > 0].to_string())
    print("\nTQQQ/TECL/IEF/SHY counts:")
    print(sel.reindex(EXTRA_TICKERS).fillna(0).astype(int).to_string())

    # ---- Stability for 15 base vs + all 4 (same window) ----
    stab_rows = []
    grids = {}
    for label, extra_list in (("15 base", []), ("+ all 4", EXTRA_TICKERS)):
        panel = make_panel(extra_list)
        data = prepare_data(panel)
        for top_n in (1, 2, 3, 4):
            for lookback in (126, 252, 504):
                for vol_target in (None, 0.20):
                    res = run_backtest(
                        data, top_n=top_n, mom_lookback=lookback, vol_window=60,
                        vol_target=vol_target, fee_rate=FEE_RATE,
                    )
                    stab_rows.append(row_from_result(
                        res, Variant=label, TopN=top_n, Mom_Lookback=lookback,
                        Vol_Target=0.0 if vol_target is None else vol_target,
                    ))
        grids[label] = True
    stab_df = pd.DataFrame(stab_rows)
    stab_df.to_csv(EXTRA_OUTPUT_STABILITY, index=False)
    print("\n=== Stability ranges (Sharpe) on common window ===")
    for label, part in stab_df.groupby("Variant"):
        print(f"{label}: Sharpe {part['Sharpe'].min():.3f}..{part['Sharpe'].max():.3f} "
              f"(median {part['Sharpe'].median():.3f}); CAGR {part['CAGR (%)'].min():.2f}%..{part['CAGR (%)'].max():.2f}% "
              f"(median {part['CAGR (%)'].median():.2f}%); MDD {part['MDD (%)'].max():.2f}%..{part['MDD (%)'].min():.2f}%")

    print("\n=== Sharpe pivots (vol target off; rows TopN, cols lookback) ===")
    for label, part in stab_df[(stab_df["Vol_Target"] == 0.0)].groupby("Variant"):
        pivot = part.pivot(index="TopN", columns="Mom_Lookback", values="Sharpe").reindex(
            index=[1, 2, 3, 4], columns=[126, 252, 504]
        )
        print(f"\n{label}:\n{pivot.round(3).to_string()}")

    # ---- NAV plot ----
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6.5))
    plot_items = [
        ("15 base", "tab:blue"),
        ("+ IEF+SHY", "tab:green"),
        ("+ TQQQ+TECL", "tab:orange"),
        ("+ all 4", "tab:red"),
    ]
    for label, color in plot_items:
        nav = navs[(label, False)]
        ax.plot(nav.index, nav, label=label, color=color, linewidth=1.6)
    ax.set_title(f"Extended 15-asset + extra ETFs (common window, net of 0.1%/leg fee)")
    ax.set_ylabel("NAV (start = 1.0)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(EXTRA_OUTPUT_FIG, dpi=150)
    plt.close(fig)
    print(f"\nSaved outputs: {EXTRA_OUTPUT_COMPARISON}, {EXTRA_OUTPUT_STABILITY}, {EXTRA_OUTPUT_FIG}")


# ==============================================================================
# HRP WEIGHTING TEST (former extended_15.py)
# ==============================================================================
HRP_OUTPUT_COMPARISON = f"{OUTPUT_DIR}/ext15_hrp_comparison.csv"
HRP_OUTPUT_FIG = f"{OUTPUT_DIR}/ext15_hrp_nav.png"
HRP_LOOKBACK_DAYS = 252
HRP_VOL_WINDOW = 60
HRP_VOL_TARGETS = [None, 0.20]
HRP_VARIANTS = [
    ("inv-vol top2", "inverse_vol", 2),
    ("HRP top2", "hrp", 2),
    ("HRP top3", "hrp", 3),
    ("HRP top4", "hrp", 4),
    ("HRP top5", "hrp", 5),
    ("HRP top7", "hrp", 7),
    ("HRP top10", "hrp", 10),
    ("inv-vol top4", "inverse_vol", 4),
    ("HRP all 15 (no momentum)", "hrp", None),
]


def run_weighted_backtest(
    data: dict,
    weight_mode: str,
    top_n: int | None,
    momentum_lookback: int = 252,
    hrp_lookback: int = HRP_LOOKBACK_DAYS,
    vol_window: int = HRP_VOL_WINDOW,
    vol_target: float | None = None,
    fee_rate: float = FEE_RATE,
) -> dict:
    """Vectorised monthly backtest with inverse-vol or HRP weights."""
    prices = data["prices"]
    daily_rets = data["daily_rets"]
    scores = get_scores(data, momentum_lookback) if top_n is not None else None

    min_hist = max(hrp_lookback if weight_mode == "hrp" else vol_window,
                   momentum_lookback if top_n is not None else 0,
                   vol_window)
    rebalance_dates = sr.get_rebalance_dates(
        prices.index, rebalance_freq="monthly", min_history_days=min_hist
    )
    t0 = rebalance_dates[0]

    def state(d: pd.Timestamp):
        if top_n is None:
            selected = list(prices.columns)
        else:
            selected = scores.loc[d].dropna().sort_values(ascending=False).index[:top_n].tolist()

        if weight_mode == "hrp":
            rets_win = daily_rets.loc[:d, selected].tail(hrp_lookback)
            weights = sr.hrp_weights_from_rets(rets_win).reindex(selected)
            weights = weights / weights.sum()
        else:
            vols = daily_rets.loc[:d, selected].tail(vol_window).std()
            inv = 1.0 / vols
            weights = inv / inv.sum() if np.isfinite(inv).all() and inv.sum() > 0 else pd.Series(
                1.0 / len(selected), index=selected
            )

        if vol_target is None:
            scale = 1.0
        else:
            port_rets = (daily_rets.loc[:d, selected] * weights.reindex(selected)).sum(axis=1)
            if len(port_rets) >= 21:
                ewma_var = port_rets.pow(2).ewm(alpha=1.0 - sr.EWMA_LAMBDA, adjust=False).mean().iloc[-1]
                ewma_vol = float(np.sqrt(ewma_var) * np.sqrt(252))
                scale = min(vol_target / ewma_vol, 1.0) if ewma_vol > 0 else 1.0
            else:
                scale = 1.0

        risky = pd.Series(0.0, index=prices.columns, dtype=float)
        risky.loc[selected] = weights.reindex(selected) * scale
        return risky, 1.0 - scale, scale, selected

    risky_w, cash_w, scale0, selected0 = state(t0)
    nav_level = 1.0
    nav_records = [(t0, nav_level)]
    turnovers: list[float] = []
    exposures = [scale0]
    selection_counts = {t: 0 for t in prices.columns}
    for t in selected0:
        selection_counts[t] += 1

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
        sel = [t for t in risky_w.index if risky_w.loc[t] > 0]
        cum = (1.0 + r[sel]).cumprod()
        risky_part = (cum * risky_w.loc[sel]).sum(axis=1).to_numpy()
        cash_factor = (1.0 + DAILY_RF_RET) ** np.arange(1, len(idx) + 1)
        port_factor = risky_part + cash_w * cash_factor
        path = nav_level * port_factor
        for date, level in zip(idx, path):
            nav_records.append((date, float(level)))

        total_end = float(port_factor[-1])
        risk_drift = pd.Series(0.0, index=prices.columns, dtype=float)
        risk_drift.loc[sel] = risky_w.loc[sel] * cum.iloc[-1] / total_end
        cash_drift = cash_w * float(cash_factor[-1]) / total_end
        nav_level = float(path[-1])

        if next_reb is not None:
            new_risky, new_cash, new_scale, new_selected = state(next_reb)
            turnover = 0.5 * (float(np.abs(new_risky - risk_drift).sum()) + abs(new_cash - cash_drift))
            turnovers.append(turnover)
            if fee_rate > 0.0:
                nav_level *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (next_reb, nav_level)
            risky_w, cash_w = new_risky, new_cash
            exposures.append(new_scale)
            for t in new_selected:
                selection_counts[t] += 1

    nav_series = pd.Series([v for _, v in nav_records], index=pd.DatetimeIndex([d for d, _ in nav_records]))
    avg_turnover_pct = float(np.mean(turnovers)) * 100.0 if turnovers else 0.0
    return {
        "nav": nav_series,
        "annual_turnover_pct": avg_turnover_pct * 12.0,
        "avg_exposure_pct": float(np.mean(exposures)) * 100.0,
        "min_exposure_pct": float(np.min(exposures)) * 100.0,
        "max_exposure_pct": float(np.max(exposures)) * 100.0,
        "selection_counts": selection_counts,
        "inception": t0,
    }


# ==============================================================================
# 4. MAIN
# ==============================================================================
def run_hrp() -> None:
    provider = build_price_provider()
    end_date = MarketClock("^GSPC").latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    prices = build_extended_prices(provider, request_end)
    data = prepare_data(prices)

    rows = []
    navs = {}
    for label, mode, top_n in HRP_VARIANTS:
        for vol_target in HRP_VOL_TARGETS:
            res = run_weighted_backtest(
                data, weight_mode=mode, top_n=top_n, vol_target=vol_target
            )
            row = row_from_result(
                res, Variant=label,
                Weighting=mode,
                TopN=top_n if top_n is not None else "all",
                Vol_Target=0.0 if vol_target is None else vol_target,
            )
            rows.append(row)
            navs[(label, vol_target is not None)] = res["nav"]

    results = pd.DataFrame(rows)
    print("\n=== Extended 15-asset: inverse-vol vs HRP weighting (monthly, net of fee) ===")
    print(results.to_string(index=False))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results.to_csv(HRP_OUTPUT_COMPARISON, index=False)

    # Brief summary of pure-momentum topN comparisons
    print("\n=== Vol-target off: HRP topN vs inverse-vol top2 ===")
    off = results[results["Vol_Target"] == 0.0]
    cols = ["Variant", "CAGR (%)", "Ann Vol (%)", "Sharpe", "Sortino", "MDD (%)", "Calmar", "Turnover (%/yr)"]
    print(off[cols].to_string(index=False))

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6.5))
    plot_items = [
        ("inv-vol top2", "tab:red"),
        ("HRP top2", "tab:orange"),
        ("HRP top4", "tab:green"),
        ("HRP top5", "tab:purple"),
        ("HRP all 15 (no momentum)", "tab:gray"),
    ]
    for label, color in plot_items:
        nav = navs[(label, False)]
        ax.plot(nav.index, nav, label=label, color=color, linewidth=1.5)
    ax.set_title("Extended 15-asset: inverse-vol vs HRP weights (monthly, net of fee, vol target off)")
    ax.set_ylabel("NAV (start = 1.0)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(HRP_OUTPUT_FIG, dpi=150)
    plt.close(fig)
    print(f"\nSaved outputs: {HRP_OUTPUT_COMPARISON}, {HRP_OUTPUT_FIG}")


# ==============================================================================
# TIME-SERIES MOMENTUM TEST (former extended_15.py)
# ==============================================================================
TSMOM_OUTPUT_COMPARISON = f"{OUTPUT_DIR}/ext15_tsmom_comparison.csv"
TSMOM_OUTPUT_STABILITY = f"{OUTPUT_DIR}/ext15_tsmom_stability.csv"
TSMOM_OUTPUT_FIG = f"{OUTPUT_DIR}/ext15_tsmom_nav.png"
MOM_LOOKBACK = 252
MOM_SKIP = 21
VOL_WINDOW = 60


def momentum_raw(prices: pd.DataFrame, lookback: int = MOM_LOOKBACK, skip: int = MOM_SKIP) -> pd.DataFrame:
    """Absolute momentum return (no vol adjustment; sign is all TSMOM needs)."""
    if skip == 0:
        return prices / prices.shift(lookback) - 1.0
    return prices.shift(skip - 1) / prices.shift(lookback - 1) - 1.0


def run_tsmom(
    data: dict,
    mode: str = "ew",
    residual: str = "cash",
    momentum_lookback: int = MOM_LOOKBACK,
    momentum_skip: int = MOM_SKIP,
    vol_window: int = VOL_WINDOW,
    vol_target: float | None = None,
    fee_rate: float = FEE_RATE,
) -> dict:
    """Vectorised monthly TSMOM backtest."""
    prices = data["prices"]
    daily_rets = data["daily_rets"]
    raw_mom = momentum_raw(prices, momentum_lookback, momentum_skip)

    min_hist = max(momentum_lookback, vol_window, 60)
    rebalance_dates = sr.get_rebalance_dates(
        prices.index, rebalance_freq="monthly", min_history_days=min_hist
    )
    t0 = rebalance_dates[0]

    def state(d: pd.Timestamp):
        mom = raw_mom.loc[d].dropna()
        positive = mom[mom > 0].index.tolist()
        n_assets = len(prices.columns)

        if mode == "all_ew":
            risky = pd.Series(1.0 / n_assets, index=prices.columns, dtype=float)
        elif mode == "ew":
            risky = pd.Series(0.0, index=prices.columns, dtype=float)
            for t in positive:
                risky.loc[t] = 1.0 / n_assets
        elif mode == "ew_renorm":
            risky = pd.Series(0.0, index=prices.columns, dtype=float)
            if positive:
                risky.loc[positive] = 1.0 / len(positive)
        elif mode == "invvol":
            vols = daily_rets.loc[:d].tail(vol_window).std()
            inv = 1.0 / vols
            base = inv / inv.sum() if np.isfinite(inv).all() and inv.sum() > 0 else pd.Series(
                1.0 / n_assets, index=prices.columns
            )
            risky = base.where(pd.Series(prices.columns.isin(positive), index=prices.columns), 0.0)
        else:
            raise ValueError(mode)

        if residual == "tlt":
            remainder = 1.0 - float(risky.sum())
            if remainder > 0:
                risky.loc["TLT"] = risky.get("TLT", 0.0) + remainder
            cash = 0.0
        else:
            cash = max(0.0, 1.0 - float(risky.sum()))

        if vol_target is not None and risky.sum() > 0:
            port_rets = (daily_rets.loc[:d] * risky).sum(axis=1)
            if len(port_rets) >= 21:
                ewma_var = port_rets.pow(2).ewm(alpha=1.0 - sr.EWMA_LAMBDA, adjust=False).mean().iloc[-1]
                ewma_vol = float(np.sqrt(ewma_var) * np.sqrt(252))
                scale = min(vol_target / ewma_vol, 1.0) if ewma_vol > 0 else 1.0
                risky = risky * scale
                cash = 1.0 - float(risky.sum())
        return risky, cash, len(positive)

    risky_w, cash_w, n_pos0 = state(t0)
    nav_level = 1.0
    nav_records = [(t0, nav_level)]
    turnovers: list[float] = []
    exposures = [float(risky_w.sum())]
    active_counts = [n_pos0]
    selection_counts = {t: 0 for t in prices.columns}
    for t in risky_w[risky_w > 0].index:
        selection_counts[t] += 1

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
        sel = [t for t in risky_w.index if risky_w.loc[t] > 0]
        if sel:
            cum = (1.0 + r[sel]).cumprod()
            risky_part = (cum * risky_w.loc[sel]).sum(axis=1).to_numpy()
            last_cum = cum.iloc[-1]
        else:
            risky_part = np.zeros(len(idx))
            last_cum = pd.Series(dtype=float)
        cash_factor = (1.0 + DAILY_RF_RET) ** np.arange(1, len(idx) + 1)
        port_factor = risky_part + cash_w * cash_factor
        path = nav_level * port_factor
        for date, level in zip(idx, path):
            nav_records.append((date, float(level)))

        total_end = float(port_factor[-1])
        risk_drift = pd.Series(0.0, index=prices.columns, dtype=float)
        if sel and total_end > 0:
            risk_drift.loc[sel] = (risky_w.loc[sel] * last_cum) / total_end
        cash_drift = cash_w * float(cash_factor[-1]) / total_end if total_end > 0 else 0.0
        nav_level = float(path[-1])

        if next_reb is not None:
            new_risky, new_cash, n_pos = state(next_reb)
            turnover = 0.5 * (float(np.abs(new_risky - risk_drift).sum()) + abs(new_cash - cash_drift))
            turnovers.append(turnover)
            if fee_rate > 0.0:
                nav_level *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (next_reb, nav_level)
            risky_w, cash_w = new_risky, new_cash
            exposures.append(float(risky_w.sum()))
            active_counts.append(n_pos)
            for t in risky_w[risky_w > 0].index:
                selection_counts[t] += 1

    nav_series = pd.Series([v for _, v in nav_records], index=pd.DatetimeIndex([d for d, _ in nav_records]))
    avg_turnover_pct = float(np.mean(turnovers)) * 100.0 if turnovers else 0.0
    return {
        "nav": nav_series,
        "annual_turnover_pct": avg_turnover_pct * 12.0,
        "avg_exposure_pct": float(np.mean(exposures)) * 100.0,
        "min_exposure_pct": float(np.min(exposures)) * 100.0,
        "max_exposure_pct": float(np.max(exposures)) * 100.0,
        "avg_active_assets": float(np.mean(active_counts)),
        "selection_counts": selection_counts,
        "inception": t0,
    }


# ==============================================================================
# 4. MAIN
# ==============================================================================
def run_tsmom_test() -> None:
    provider = build_price_provider()
    end_date = MarketClock("^GSPC").latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    prices = build_extended_prices(provider, request_end)
    data = prepare_data(prices)

    variants = [
        ("TSMOM EW (cash residual)", "ew", "cash", None),
        ("TSMOM EW + TLT residual", "ew", "tlt", None),
        ("TSMOM EW renormalised", "ew_renorm", "cash", None),
        ("TSMOM inverse-vol (cash residual)", "invvol", "cash", None),
        ("TSMOM inverse-vol + TLT residual", "invvol", "tlt", None),
        ("TSMOM EW + 20% vol target", "ew", "cash", 0.20),
        ("EW 15 (no momentum)", "all_ew", "cash", None),
    ]

    rows = []
    navs = {}
    selection_by_label = {}
    for label, mode, residual, vol_target in variants:
        res = run_tsmom(data, mode=mode, residual=residual, vol_target=vol_target)
        row = row_from_result(
            res, Strategy=label, Mode=mode, Residual=residual,
            Vol_Target=0.0 if vol_target is None else vol_target,
            Avg_Active_Assets=round(res["avg_active_assets"], 2),
        )
        rows.append(row)
        navs[label] = res["nav"]
        selection_by_label[label] = res["selection_counts"]

    # Cross-sectional inv-vol top2 reference
    cs_res = run_backtest(data, top_n=2, mom_lookback=252, vol_window=60, vol_target=None)
    rows.append(row_from_result(cs_res, Strategy="Cross-sectional inv-vol top2",
                                    Mode="cross_sectional_top2", Residual="cash",
                                    Vol_Target=0.0, Avg_Active_Assets=2.0))
    navs["Cross-sectional inv-vol top2"] = cs_res["nav"]

    # GSPC benchmark
    bench = _series_from_provider(provider, "^GSPC", sr.PRICE_HISTORY_START, request_end)
    bench = bench.reindex(prices.index).dropna()
    t0 = cs_res["inception"]
    bench_nav = (bench / bench.loc[t0]).loc[t0:]
    bench_s = sr.summarize_series(bench_nav)
    rows.append({"Strategy": "^GSPC", **bench_s.to_dict()})

    results = pd.DataFrame(rows)
    print("\n=== Time-series momentum on extended 15 assets (monthly, net of fee) ===")
    print(results.to_string(index=False))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results.to_csv(TSMOM_OUTPUT_COMPARISON, index=False)

    print("\n=== Active asset count / selection, TSMOM EW (cash) ===")
    ew_res = run_tsmom(data, mode="ew", residual="cash")
    print("Average active assets:", f"{ew_res['avg_active_assets']:.2f}/15")
    print("Average risky exposure:", f"{ew_res['avg_exposure_pct']:.1f}%")
    print("Min / max risky exposure:", f"{ew_res['min_exposure_pct']:.1f}% / {ew_res['max_exposure_pct']:.1f}%")
    sel = pd.Series(ew_res["selection_counts"]).sort_values(ascending=False)
    print("Months active (top 15):")
    print(sel.to_string())

    # ---- Lookback / skip stability for TSMOM EW ----
    stab_rows = []
    for lookback in (126, 252, 504):
        for skip in (0, 21):
            for vol_target in (None, 0.20):
                res = run_tsmom(data, mode="ew", residual="cash",
                                momentum_lookback=lookback, momentum_skip=skip,
                                vol_target=vol_target)
                stab_rows.append(row_from_result(
                    res, Momentum_Lookback=lookback, Skip=skip,
                    Vol_Target=0.0 if vol_target is None else vol_target,
                ))
    stab = pd.DataFrame(stab_rows)
    stab.to_csv(TSMOM_OUTPUT_STABILITY, index=False)
    print("\n=== TSMOM EW stability across lookback / skip ===")
    print(stab[["Momentum_Lookback", "Skip", "Vol_Target", "CAGR (%)", "Ann Vol (%)",
                "Sharpe", "MDD (%)", "Calmar", "Turnover (%/yr)", "Avg Exposure (%)"]].to_string(index=False))

    # ---- NAV plot ----
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for label, color in (
        ("Cross-sectional inv-vol top2", "tab:red"),
        ("TSMOM EW (cash residual)", "tab:green"),
        ("TSMOM EW + TLT residual", "tab:orange"),
        ("TSMOM inverse-vol (cash residual)", "tab:purple"),
        ("EW 15 (no momentum)", "tab:gray"),
    ):
        nav = navs[label]
        ax.plot(nav.index, nav, label=label, color=color, linewidth=1.5)
    ax.set_title("Extended 15-asset: cross-sectional vs time-series momentum (monthly, net of fee)")
    ax.set_ylabel("NAV (start = 1.0)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(TSMOM_OUTPUT_FIG, dpi=150)
    plt.close(fig)
    print(f"\nSaved outputs: {TSMOM_OUTPUT_COMPARISON}, {TSMOM_OUTPUT_STABILITY}, {TSMOM_OUTPUT_FIG}")

# ==============================================================================
# CLI
# ==============================================================================
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Extended 15-asset rotation tasks")
    parser.add_argument(
        "task", nargs="?", default="all",
        choices=["stability", "extra", "hrp", "tsmom", "all"],
        help="which task to run (default: all)",
    )
    args = parser.parse_args()
    if args.task in ("stability", "all"):
        run_stability()
    if args.task in ("extra", "all"):
        run_extra()
    if args.task in ("hrp", "all"):
        run_hrp()
    if args.task in ("tsmom", "all"):
        run_tsmom_test()


if __name__ == "__main__":
    main()
