"""
Tier A+B ETF rotation: rotation backtest, stability scan, and turnover tests.

Consolidated script replacing the former tier_ab_rotation.py,
tier_ab_stability.py, and tier_ab_turnover_test.py.

Tasks:
- rotation : Tier A+B top-5 HRP rotation (full history + common window outputs)
- stability: parameter grid over universe, topN, HRP lookback, vol target, schedule
- turnover : rank-buffer and no-trade-band turnover-reduction tests
- all      : run all three tasks (default)

All outputs use a 0.1% transaction fee per trade leg (cost = 0.1% * 2 * one-way turnover).

Run from anywhere (the script resolves the repository root itself):

    MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/tier_ab.py [rotation|stability|turnover|all]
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
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from core.data.calendar import MarketClock
from core.data.factory import build_price_provider

# Reuse metric/backtest helpers from the existing rotation script
import sector_rotation as sr

# ==============================================================================
# 2. CONSTANTS
# ==============================================================================
TOP_N: int = 5
MOMENTUM_LOOKBACK_DAYS: int = 252
MOMENTUM_SKIP_DAYS: int = 21
HRP_LOOKBACK_DAYS: int = 252
TARGET_VOL: float = sr.TARGET_VOL          # 0.20
EWMA_LAMBDA: float = sr.EWMA_LAMBDA        # 0.94
FEE_RATE: float = 0.001                    # 0.1% fee per one-way trade (turnover * fee)
TRADING_DAYS: int = sr.TRADING_DAYS
RISK_FREE_RATE: float = sr.RISK_FREE_RATE
DAILY_RF_RET: float = sr.DAILY_RF_RET

OUTPUT_DIR: str = f"{sr.RESULT_ROOT}/tier_ab"
RECOMMENDATIONS_CSV: str = f"{sr.RESULT_ROOT}/subsector_coverage/subsector_etf_recommendations.csv"
OUTPUT_PERF_FULL: str = f"{OUTPUT_DIR}/tier_ab_rotation_performance_full.csv"
OUTPUT_PERF_COMMON: str = f"{OUTPUT_DIR}/tier_ab_rotation_performance_common.csv"
OUTPUT_SIGNAL: str = f"{OUTPUT_DIR}/tier_ab_rotation_latest_signal.csv"
OUTPUT_SELECTION: str = f"{OUTPUT_DIR}/tier_ab_rotation_selection_frequency.csv"
OUTPUT_WEIGHTS_HRP: str = f"{OUTPUT_DIR}/tier_ab_rotation_weights_hrp.csv"
OUTPUT_WEIGHTS_HRP_VOL: str = f"{OUTPUT_DIR}/tier_ab_rotation_weights_hrp_vol_target.csv"
OUTPUT_FIG_FULL: str = f"{OUTPUT_DIR}/tier_ab_rotation_nav_full.png"
OUTPUT_FIG_COMMON: str = f"{OUTPUT_DIR}/tier_ab_rotation_nav_common.png"
OUTPUT_FIG_MACRO: str = f"{OUTPUT_DIR}/tier_ab_macro_rotation_nav.png"

MACRO_EXTENSION: list[str] = ["GLD", "TLT"]
MACRO_NAMES: dict[str, tuple[str, str]] = {
    "GLD": ("SPDR Gold Shares", "Commodities"),
    "TLT": ("iShares 20+ Year Treasury Bond", "Fixed Income"),
}
OUTPUT_WEIGHTS_MACRO_HRP: str = f"{OUTPUT_DIR}/tier_ab_macro_rotation_weights_hrp.csv"
OUTPUT_WEIGHTS_MACRO_HRP_VOL: str = f"{OUTPUT_DIR}/tier_ab_macro_rotation_weights_hrp_vol_target.csv"
OUTPUT_SIGNAL_MACRO: str = f"{OUTPUT_DIR}/tier_ab_macro_rotation_latest_signal.csv"

COMMON_COMPARISON_START: str = "2019-07-01"


# ==============================================================================
# 3. UNIVERSE & DATA
# ==============================================================================
def load_universe() -> pd.DataFrame:
    """Load Tier A + Tier B recommendations and de-duplicate tickers."""
    if not os.path.exists(RECOMMENDATIONS_CSV):
        raise FileNotFoundError(
            f"{RECOMMENDATIONS_CSV} not found. Run Program/sector_rotation/subsector_coverage.py first."
        )
    rec = pd.read_csv(RECOMMENDATIONS_CSV)
    ab = rec[rec["Tier"].str.startswith(("A", "B"))].copy()
    # Keep first occurrence per ticker (Tier A takes precedence after sorting)
    ab["_tier_order"] = ab["Tier"].map({"A - Sector core (earliest per sector)": 0}).fillna(1)
    ab = ab.sort_values(["_tier_order", "Ticker"]).drop_duplicates(subset="Ticker", keep="first")
    ab = ab.drop(columns="_tier_order").reset_index(drop=True)
    return ab


def fetch_universe_prices(provider, tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Fetch one Adj Close series per ticker and align them on the common calendar."""
    histories = {}
    for ticker in tickers:
        df = provider.get_prices(ticker, start, end)
        if df is None or df.empty:
            raise ValueError(f"Failed to retrieve price data for {ticker}.")
        series = sr._extract_price_series(df, ticker)
        histories[ticker] = series

    prices = pd.concat(histories.values(), axis=1, join="inner").dropna()
    prices.columns = tickers
    return prices.sort_index()


# ==============================================================================
# 4. SIGNAL / HRP
# ==============================================================================
def calc_vol_adj_momentum_prices(hist_prices: pd.DataFrame) -> pd.Series:
    """Compute 12-minus-1 vol-adjusted momentum for every column of hist_prices."""
    daily_rets = hist_prices.pct_change(fill_method=None).dropna()
    scores = {}
    for col in hist_prices.columns:
        scores[col] = sr.calc_vol_adj_momentum(hist_prices[col], daily_rets[col])
    return pd.Series(scores)


def compute_hrp_weights(hist_prices: pd.DataFrame) -> pd.Series:
    """
    Compute standard HRP weights (Lopez de Prado) for the columns of hist_prices.

    Uses daily-return correlation distance sqrt(0.5*(1-corr)), Ward hierarchical
    clustering, quasi-diagonalisation, and recursive bisection with
    inverse-variance cluster splits. Returns weights summing to 1.
    """
    if hist_prices.shape[1] == 0:
        raise ValueError("hist_prices must contain at least one asset column.")
    if hist_prices.shape[1] == 1:
        return pd.Series(1.0, index=hist_prices.columns)

    rets = hist_prices.pct_change(fill_method=None).dropna()
    corr = rets.corr()
    if corr.isna().any().any():
        raise ValueError("Correlation matrix contains NaNs in HRP window.")
    cov = rets.cov()

    dist_mat = np.sqrt(np.clip(0.5 * (1.0 - corr.to_numpy(dtype=float)), 0.0, 1.0))
    dist_mat = 0.5 * (dist_mat + dist_mat.T)
    np.fill_diagonal(dist_mat, 0.0)
    link = linkage(squareform(dist_mat, checks=True), method="ward")

    sorted_names = corr.index[leaves_list(link)].tolist()
    weights = pd.Series(1.0, index=sorted_names)
    clusters = [sorted_names]

    while clusters:
        next_clusters: list[list[str]] = []
        for cluster in clusters:
            if len(cluster) > 1:
                mid = len(cluster) // 2
                left, right = cluster[:mid], cluster[mid:]
                v_left = _cluster_var(cov, left)
                v_right = _cluster_var(cov, right)
                alpha = 0.5 if (v_left + v_right) == 0.0 else 1.0 - v_left / (v_left + v_right)
                weights[left] *= alpha
                weights[right] *= 1.0 - alpha
                next_clusters.extend([left, right])
        clusters = next_clusters

    return weights.reindex(hist_prices.columns)


def _cluster_var(cov: pd.DataFrame, items: list[str]) -> float:
    """Inverse-variance portfolio variance for a cluster (fallback if not imported)."""
    sub_cov = cov.loc[items, items].to_numpy(dtype=float)
    inv_diag = 1.0 / np.diag(sub_cov)
    ivp_w = inv_diag / np.sum(inv_diag)
    return float(ivp_w @ sub_cov @ ivp_w)


def target_weights_as_of(
    prices: pd.DataFrame,
    as_of_date: pd.Timestamp,
    top_n: int = TOP_N,
    lookback_days: int = HRP_LOOKBACK_DAYS,
) -> tuple[pd.Series, list[str], float]:
    """
    Return (hrp_weights, selected_tickers, ewma_vol) at as_of_date.

    hrp_weights is indexed by the selected tickers and sums to 1.
    """
    hist = prices.loc[:as_of_date]
    scores = calc_vol_adj_momentum_prices(hist).dropna().sort_values(ascending=False)
    if len(scores) < top_n:
        raise ValueError("Not enough valid momentum scores to select top N.")
    selected = scores.index[:top_n].tolist()

    hrp_window = hist[selected].tail(lookback_days + 1)
    weights = compute_hrp_weights(hrp_window)
    # Compute EWMA vol of the fixed-weight HRP portfolio over available history up to date
    _, ewma_vol = sr.calc_ewma_vol_scale(hist[selected], weights, target_vol=TARGET_VOL, lam=EWMA_LAMBDA)
    return weights, selected, ewma_vol


# ==============================================================================
# 5. BACKTEST
# ==============================================================================
def run_strategy_backtest(
    prices: pd.DataFrame,
    top_n: int = TOP_N,
    vol_target: float | None = None,
    rebalance_freq: str = "monthly",
    fee_rate: float = 0.001,
    hrp_lookback_days: int = HRP_LOOKBACK_DAYS,
) -> dict:
    """Run the top-N momentum + HRP backtest with optional EWMA vol targeting and trading fee."""
    prices = prices.sort_index()
    daily_rets = prices.pct_change(fill_method=None).dropna()
    rebalance_dates = sr.get_rebalance_dates(prices.index, rebalance_freq=rebalance_freq)
    if len(rebalance_dates) < 2:
        raise ValueError("Insufficient history for a rebalance backtest.")

    rebalance_set = set(rebalance_dates)
    t0 = rebalance_dates[0]

    def _state(d: pd.Timestamp):
        weights, selected, ewma_vol = target_weights_as_of(prices, d, top_n=top_n, lookback_days=hrp_lookback_days)
        if vol_target is None:
            scale, ewma_vol = 1.0, np.nan
        else:
            scale, ewma_vol = sr.calc_ewma_vol_scale(
                prices.loc[:d, selected], weights, target_vol=vol_target, lam=EWMA_LAMBDA
            )
        risky = pd.Series(0.0, index=prices.columns, dtype=float)
        risky.loc[weights.index] = weights * scale
        return risky, 1.0 - scale, scale, ewma_vol, selected

    risky_weights, cash_weight, initial_scale, initial_ewma, initial_selected = _state(t0)
    nav = 1.0
    nav_records = [(t0, nav)]
    weight_history = [(t0, risky_weights.copy())]
    turnovers: list[float] = []
    exposures = [initial_scale]
    ewma_vols = [initial_ewma]
    selection_counts = {ticker: 0 for ticker in prices.columns}
    for ticker in initial_selected:
        selection_counts[ticker] += 1

    for d in daily_rets.index[daily_rets.index > t0]:
        day_r = daily_rets.loc[d]
        cash_ret = DAILY_RF_RET if cash_weight >= 0 else sr.DAILY_MARGIN_RET
        growth = float((risky_weights * (1.0 + day_r)).sum()) + cash_weight * (1.0 + cash_ret)
        nav *= growth
        nav_records.append((d, nav))

        risky_weights = risky_weights * (1.0 + day_r) / growth
        cash_weight = cash_weight * (1.0 + cash_ret) / growth

        if d in rebalance_set:
            new_risky, new_cash, new_scale, new_ewma, new_selected = _state(d)
            turnover = 0.5 * (float(np.abs(new_risky - risky_weights).sum()) + abs(new_cash - cash_weight))
            turnovers.append(turnover)
            if fee_rate > 0.0:
                # fee_rate is per trade leg; total traded notional = 2 * one-way turnover
                nav *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (d, nav)
            risky_weights, cash_weight = new_risky, new_cash
            weight_history.append((d, risky_weights.copy()))
            exposures.append(new_scale)
            ewma_vols.append(new_ewma)
            for ticker in new_selected:
                selection_counts[ticker] += 1

    nav_series = pd.Series(
        [v for _, v in nav_records],
        index=pd.DatetimeIndex([d for d, _ in nav_records]),
        name="Strategy",
    )
    weights_df = pd.DataFrame(
        [w for _, w in weight_history],
        index=pd.DatetimeIndex([d for d, _ in weight_history]),
    ).reindex(columns=prices.columns, fill_value=0.0)

    avg_turnover_pct = float(np.mean(turnovers)) * 100.0 if turnovers else 0.0
    periods_per_year = 12 if rebalance_freq == "monthly" else 4
    return {
        "nav": nav_series,
        "weights": weights_df,
        "rebalance_dates": rebalance_dates,
        "rebalance_freq": rebalance_freq,
        "avg_turnover_pct": avg_turnover_pct,
        "annual_turnover_pct": avg_turnover_pct * periods_per_year,
        "selection_counts": selection_counts,
        "inception": t0,
        "exposures": exposures,
        "avg_exposure_pct": float(np.mean(exposures)) * 100.0,
        "min_exposure_pct": float(np.min(exposures)) * 100.0,
        "max_exposure_pct": float(np.max(exposures)) * 100.0,
    }


def run_equal_weight_backtest(prices: pd.DataFrame, rebalance_freq: str = "monthly", fee_rate: float = FEE_RATE) -> dict:
    """Monthly-rebalanced equal-weight benchmark over the given price panel (net of fee)."""
    daily_rets = prices.pct_change(fill_method=None).dropna()
    rebalance_dates = sr.get_rebalance_dates(prices.index, rebalance_freq=rebalance_freq)
    rebalance_set = set(rebalance_dates)
    t0 = rebalance_dates[0]
    target_w = pd.Series(1.0 / len(prices.columns), index=prices.columns)
    current_w = target_w.copy()
    nav = 1.0
    records = [(t0, nav)]
    for d in daily_rets.index[daily_rets.index > t0]:
        day_r = daily_rets.loc[d]
        growth = float((current_w * (1.0 + day_r)).sum())
        nav *= growth
        records.append((d, nav))
        current_w = current_w * (1.0 + day_r) / growth
        if d in rebalance_set:
            turnover = 0.5 * float(np.abs(target_w - current_w).sum())
            if fee_rate > 0.0:
                nav *= (1.0 - 2.0 * fee_rate * turnover)
                records[-1] = (d, nav)
            current_w = target_w.copy()
    return {"nav": pd.Series([v for _, v in records], index=pd.DatetimeIndex([d for d, _ in records]))}


# ==============================================================================
# 6. PRIOR STRATEGY RECOMPUTATION (for common-window comparison)
# ==============================================================================
def run_prior_strategies(provider, end_date: str, request_end: str) -> dict[str, dict]:
    """Recompute the 15-asset sector_rotation strategies on cached Yahoo data."""
    tickers = list(sr.UNIVERSE_NAMES.keys()) + [sr.BENCHMARK_TICKER]
    histories = sr.fetch_price_series(provider, tickers, sr.PRICE_HISTORY_START, request_end)
    universe_histories = {t: histories[t] for t in sr.UNIVERSE_NAMES}
    universe_prices = pd.concat(universe_histories.values(), axis=1, join="inner").dropna()
    universe_prices.columns = list(sr.UNIVERSE_NAMES.keys())

    mmth_close, _ = sr.fetch_mmth_close(sr.PRICE_HISTORY_START, end_date)
    mmth_close = mmth_close.loc[:universe_prices.index[-1]]

    out: dict[str, dict] = {}
    for freq, suffix in (("monthly", "monthly"), ("quarterly", "quarterly")):
        out[f"Base [{suffix}]"] = sr.run_sector_rotation_backtest(
            universe_prices, top_n=sr.TOP_N_SECTORS, rebalance_freq=freq, fee_rate=FEE_RATE
        )
        out[f"Vol-target [{suffix}]"] = sr.run_sector_rotation_backtest(
            universe_prices, top_n=sr.TOP_N_SECTORS, vol_target=TARGET_VOL, rebalance_freq=freq,
            fee_rate=FEE_RATE,
        )
        out[f"MMTH filter [{suffix}]"] = sr.run_sector_rotation_backtest(
            universe_prices, top_n=sr.TOP_N_SECTORS, mmth_close=mmth_close, rebalance_freq=freq,
            fee_rate=FEE_RATE,
        )
        out[f"MMTH + vol-target [{suffix}]"] = sr.run_sector_rotation_backtest(
            universe_prices, top_n=sr.TOP_N_SECTORS, vol_target=TARGET_VOL, mmth_close=mmth_close,
            rebalance_freq=freq, fee_rate=FEE_RATE,
        )
    return out


# ==============================================================================
# 7. MAIN
# ==============================================================================
def run_rotation() -> None:
    provider = build_price_provider()
    end_date = MarketClock("^GSPC").latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    universe = load_universe()
    tickers = universe["Ticker"].tolist()
    print(f"=== Tier A + B universe: {len(tickers)} unique tickers ===")
    print(universe[["Tier", "Ticker", "Sector", "Subgroup", "First Date"]].to_string(index=False))

    prices = fetch_universe_prices(provider, tickers, sr.PRICE_HISTORY_START, request_end)
    benchmark_prices = sr._extract_price_series(
        provider.get_prices(sr.BENCHMARK_TICKER, sr.PRICE_HISTORY_START, request_end), sr.BENCHMARK_TICKER
    ).reindex(prices.index).dropna()
    print(f"\nData aligned: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d} "
          f"({len(prices)} rows, {len(tickers)} tickers)")

    # ---- Latest signal ----
    latest_date = prices.index[-1]
    latest_weights, latest_selected, latest_ewma_vol = target_weights_as_of(prices, latest_date)
    latest_scale, _ = sr.calc_ewma_vol_scale(
        prices.loc[:latest_date, latest_selected], latest_weights, target_vol=TARGET_VOL, lam=EWMA_LAMBDA
    )
    latest_scores = calc_vol_adj_momentum_prices(prices).sort_values(ascending=False)
    snapshot = pd.DataFrame({
        "Ticker": latest_scores.index,
        "Name": [universe.set_index("Ticker").loc[t, "Name"] for t in latest_scores.index],
        "Sector": [universe.set_index("Ticker").loc[t, "Sector"] for t in latest_scores.index],
        "Vol-Adj Momentum": latest_scores.values,
    })
    snapshot["Selected"] = snapshot["Ticker"].isin(latest_selected)
    snapshot["HRP Weight (%)"] = snapshot["Ticker"].map(latest_weights).fillna(0.0) * 100.0
    snapshot["HRP+VolTarget Weight (%)"] = snapshot["HRP Weight (%)"] * latest_scale
    snapshot = snapshot.sort_values("Vol-Adj Momentum", ascending=False)
    print(f"\n=== Latest signal (as of {latest_date:%Y-%m-%d}) ===")
    print(snapshot.head(15).round(3).to_string(index=False))
    print(f"EWMA annualised vol of top-5 HRP portfolio: {latest_ewma_vol * 100:.2f}% -> "
          f"scale to {TARGET_VOL:.0%} target = capped {latest_scale:.4f} "
          f"(exposure {latest_scale * 100:.1f}%, cash {100 - latest_scale * 100:.1f}%)")

    # ---- New strategy backtests ----
    res_hrp = run_strategy_backtest(prices, top_n=TOP_N, vol_target=None)
    res_hrp_vol = run_strategy_backtest(prices, top_n=TOP_N, vol_target=TARGET_VOL)
    ew40 = run_equal_weight_backtest(prices)

    # ---- Extension: 40 universe + GLD + TLT (42 assets) ----
    ext_tickers = tickers + MACRO_EXTENSION
    prices_ext = fetch_universe_prices(provider, ext_tickers, sr.PRICE_HISTORY_START, request_end)
    res_ext = run_strategy_backtest(prices_ext, top_n=TOP_N, vol_target=None)
    res_ext_vol = run_strategy_backtest(prices_ext, top_n=TOP_N, vol_target=TARGET_VOL)
    ext_meta = pd.concat([
        universe[["Ticker", "Name", "Sector"]],
        pd.DataFrame([{"Ticker": t, "Name": MACRO_NAMES[t][0], "Sector": MACRO_NAMES[t][1]} for t in MACRO_EXTENSION]),
    ], ignore_index=True).set_index("Ticker")

    latest_ext_scores = calc_vol_adj_momentum_prices(prices_ext).sort_values(ascending=False)
    latest_ext_weights, latest_ext_selected, latest_ext_ewma_vol = target_weights_as_of(prices_ext, latest_date)
    latest_ext_scale, _ = sr.calc_ewma_vol_scale(
        prices_ext.loc[:latest_date, latest_ext_selected], latest_ext_weights,
        target_vol=TARGET_VOL, lam=EWMA_LAMBDA,
    )
    ext_snapshot = pd.DataFrame({
        "Ticker": latest_ext_scores.index,
        "Name": [ext_meta.loc[t, "Name"] for t in latest_ext_scores.index],
        "Sector": [ext_meta.loc[t, "Sector"] for t in latest_ext_scores.index],
        "Vol-Adj Momentum": latest_ext_scores.values,
    })
    ext_snapshot["Selected"] = ext_snapshot["Ticker"].isin(latest_ext_selected)
    ext_snapshot["HRP Weight (%)"] = ext_snapshot["Ticker"].map(latest_ext_weights).fillna(0.0) * 100.0
    ext_snapshot["HRP+VolTarget Weight (%)"] = ext_snapshot["HRP Weight (%)"] * latest_ext_scale
    ext_snapshot = ext_snapshot.sort_values("Vol-Adj Momentum", ascending=False)

    print("\n=== Extension: Tier A+B + GLD + TLT (42 tickers) ===")
    print(f"Data aligned: {prices_ext.index[0]:%Y-%m-%d} to {prices_ext.index[-1]:%Y-%m-%d} ({len(prices_ext)} rows)")
    print(f"Rebalances: {len(res_ext['rebalance_dates'])} (monthly); turnover/reb "
          f"{res_ext['avg_turnover_pct']:.2f}% (ann. {res_ext['annual_turnover_pct']:.2f}%/yr)")
    print(f"HRP+vol: turnover/reb {res_ext_vol['avg_turnover_pct']:.2f}% "
          f"(ann. {res_ext_vol['annual_turnover_pct']:.2f}%/yr), exposure avg {res_ext_vol['avg_exposure_pct']:.1f}% "
          f"(min {res_ext_vol['min_exposure_pct']:.1f}%, max {res_ext_vol['max_exposure_pct']:.1f}%)")
    print(f"Latest signal (as of {latest_date:%Y-%m-%d}) — top 10:")
    print(ext_snapshot.head(10).round(3).to_string(index=False))
    print(f"EWMA annualised vol of top-5 HRP (42) portfolio: {latest_ext_ewma_vol * 100:.2f}% -> "
          f"scale to {TARGET_VOL:.0%} target = capped {latest_ext_scale:.4f} "
          f"(exposure {latest_ext_scale * 100:.1f}%, cash {100 - latest_ext_scale * 100:.1f}%)")

    t0 = res_hrp["inception"]
    print("\n=== Tier A+B top-5 HRP strategy (full history) ===")
    print(f"All results below are NET of a {FEE_RATE * 100:.1f}% fee per trade leg "
          f"(2 x one-way turnover).")
    print(f"Backtest window: {t0:%Y-%m-%d} to {res_hrp['nav'].index[-1]:%Y-%m-%d} "
          f"({len(res_hrp['nav'])} trading days)")
    print(f"Rebalances: {len(res_hrp['rebalance_dates'])} (monthly)")
    print(f"HRP: turnover/reb {res_hrp['avg_turnover_pct']:.2f}% (ann. {res_hrp['annual_turnover_pct']:.2f}%/yr)")
    print(f"HRP+vol: turnover/reb {res_hrp_vol['avg_turnover_pct']:.2f}% "
          f"(ann. {res_hrp_vol['annual_turnover_pct']:.2f}%/yr), exposure avg {res_hrp_vol['avg_exposure_pct']:.1f}% "
          f"(min {res_hrp_vol['min_exposure_pct']:.1f}%, max {res_hrp_vol['max_exposure_pct']:.1f}%)")

    full_rows = {
        "Tier A+B top-5 HRP": sr.summarize_series(res_hrp["nav"], res_hrp["annual_turnover_pct"]),
        "Tier A+B top-5 HRP + 20% EWMA vol target": sr.summarize_series(
            res_hrp_vol["nav"], res_hrp_vol["annual_turnover_pct"]
        ),
        "Tier A+B+GLD/TLT top-5 HRP": sr.summarize_series(res_ext["nav"], res_ext["annual_turnover_pct"]),
        "Tier A+B+GLD/TLT top-5 HRP + 20% EWMA vol target": sr.summarize_series(
            res_ext_vol["nav"], res_ext_vol["annual_turnover_pct"]
        ),
        "^GSPC (S&P 500)": sr.summarize_series(
            benchmark_prices / benchmark_prices.iloc[0]
        ),
        "EW 40 universe (monthly)": sr.summarize_series(ew40["nav"]),
    }
    perf_full = pd.DataFrame(full_rows).T
    perf_full.index.name = "Portfolio / Asset"
    print("\n=== Full-history performance ===")
    print(perf_full.to_string())

    # ---- Common-window comparison with prior strategies ----
    prior = run_prior_strategies(provider, end_date, request_end)
    common_start = pd.Timestamp(COMMON_COMPARISON_START)
    # Normalize all NAV series to start at the first available date >= common_start
    common_rows = {
        "Tier A+B top-5 HRP": sr.summarize_series(res_hrp["nav"].loc[common_start:], res_hrp["annual_turnover_pct"]),
        "Tier A+B top-5 HRP + 20% EWMA vol target": sr.summarize_series(
            res_hrp_vol["nav"].loc[common_start:], res_hrp_vol["annual_turnover_pct"]
        ),
        "Tier A+B+GLD/TLT top-5 HRP": sr.summarize_series(
            res_ext["nav"].loc[common_start:], res_ext["annual_turnover_pct"]
        ),
        "Tier A+B+GLD/TLT top-5 HRP + 20% EWMA vol target": sr.summarize_series(
            res_ext_vol["nav"].loc[common_start:], res_ext_vol["annual_turnover_pct"]
        ),
    }
    for label, res in prior.items():
        common_rows[f"Prior 15-asset {label}"] = sr.summarize_series(
            res["nav"].loc[common_start:], res["annual_turnover_pct"]
        )
    common_rows["EW 40 universe (monthly)"] = sr.summarize_series(ew40["nav"].loc[common_start:])
    common_rows["^GSPC (S&P 500)"] = sr.summarize_series(
        (benchmark_prices / benchmark_prices.iloc[0]).loc[common_start:]
    )
    perf_common = pd.DataFrame(common_rows).T
    perf_common.index.name = "Portfolio / Asset"
    print(f"\n=== Common-window performance ({common_start:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}) ===")
    print(perf_common.to_string())

    # ---- Selection frequency ----
    sel = (
        pd.Series(res_hrp["selection_counts"])
        .rename("Months Selected")
        .to_frame()
        .assign(Sector=lambda d: [universe.set_index("Ticker").loc[t, "Sector"] for t in d.index])
        .assign(**{"Selection Rate (%)": lambda d: d["Months Selected"] / len(res_hrp["rebalance_dates"]) * 100.0})
        .loc[lambda d: d["Months Selected"] > 0]
        .sort_values("Months Selected", ascending=False)
        .round(2)
    )
    print("\n--- Top-5 selection frequency ---")
    print(sel.to_string())

    # ---- Save outputs ----
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    perf_full.to_csv(OUTPUT_PERF_FULL)
    perf_common.to_csv(OUTPUT_PERF_COMMON)
    snapshot.round(4).to_csv(OUTPUT_SIGNAL, index=False)
    sel.to_csv(OUTPUT_SELECTION)
    res_hrp["weights"].to_csv(OUTPUT_WEIGHTS_HRP)
    res_hrp_vol["weights"].to_csv(OUTPUT_WEIGHTS_HRP_VOL)
    res_ext["weights"].to_csv(OUTPUT_WEIGHTS_MACRO_HRP)
    res_ext_vol["weights"].to_csv(OUTPUT_WEIGHTS_MACRO_HRP_VOL)
    ext_snapshot.round(4).to_csv(OUTPUT_SIGNAL_MACRO, index=False)

    # ---- Plots ----
    import matplotlib.pyplot as plt

    # Full-history plot
    fig, ax = plt.subplots(figsize=(12, 6.5))
    nav_full = res_hrp["nav"]
    ax.plot(nav_full.index, nav_full, label="Tier A+B top-5 HRP", color="tab:red", linewidth=1.6)
    ax.plot(res_hrp_vol["nav"].index, res_hrp_vol["nav"], label="Tier A+B top-5 HRP + 20% EWMA vol target",
            color="tab:green", linewidth=2.0)
    ax.plot(ew40["nav"].index, ew40["nav"], label="EW 40 universe (monthly)", color="tab:orange", linewidth=1.3)
    bench_full = benchmark_prices / benchmark_prices.loc[nav_full.index[0]]
    ax.plot(nav_full.index, bench_full.loc[nav_full.index], label="^GSPC (S&P 500)", color="tab:blue", linewidth=1.5)
    ax.set_title(f"Tier A+B Subsector Rotation (top-5 momentum + HRP), {t0:%Y-%m} to {nav_full.index[-1]:%Y-%m}")
    ax.set_ylabel("NAV (normalised to 1.0 at start)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG_FULL, dpi=150)
    plt.close(fig)

    # Common-window plot
    fig, ax = plt.subplots(figsize=(12, 7))
    for label, res in prior.items():
        if "[monthly]" in label:
            continue  # show only quarterly prior variants to reduce clutter
        ax.plot(res["nav"].loc[common_start:].index, res["nav"].loc[common_start:], label=f"Prior {label}",
                linewidth=1.0, alpha=0.55)
    ax.plot(res_hrp["nav"].loc[common_start:].index, res_hrp["nav"].loc[common_start:],
            label="Tier A+B top-5 HRP", color="tab:red", linewidth=1.8)
    ax.plot(res_hrp_vol["nav"].loc[common_start:].index, res_hrp_vol["nav"].loc[common_start:],
            label="Tier A+B top-5 HRP + 20% EWMA vol target", color="tab:green", linewidth=2.0)
    ax.plot(ew40["nav"].loc[common_start:].index, ew40["nav"].loc[common_start:],
            label="EW 40 universe (monthly)", color="tab:orange", linewidth=1.3)
    b_common = (benchmark_prices / benchmark_prices.loc[common_start:].iloc[0]).loc[common_start:]
    ax.plot(b_common.index, b_common, label="^GSPC (S&P 500)", color="tab:blue", linewidth=1.5)
    ax.set_title(f"Tier A+B Strategy vs Prior Strategies and Benchmarks ({common_start:%Y-%m} to {prices.index[-1]:%Y-%m})")
    ax.set_ylabel("NAV (normalised to 1.0 at start)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG_COMMON, dpi=150)
    plt.close(fig)

    # Macro-extension plot (40 vs 42 universe)
    fig, ax = plt.subplots(figsize=(12, 6.5))
    nav_ext = res_ext["nav"]
    ax.plot(nav_full.index, nav_full, label="Tier A+B (40) top-5 HRP", color="tab:red", linewidth=1.4)
    ax.plot(nav_ext.index, nav_ext, label="Tier A+B+GLD/TLT (42) top-5 HRP", color="tab:purple", linewidth=1.8)
    ax.plot(res_hrp_vol["nav"].index, res_hrp_vol["nav"],
            label="40 + 20% EWMA vol target", color="tab:green", linewidth=1.2, linestyle="--")
    ax.plot(res_ext_vol["nav"].index, res_ext_vol["nav"],
            label="42 + 20% EWMA vol target", color="tab:orange", linewidth=2.0)
    bench_full = benchmark_prices / benchmark_prices.loc[nav_full.index[0]]
    ax.plot(nav_full.index, bench_full.loc[nav_full.index], label="^GSPC (S&P 500)", color="tab:blue", linewidth=1.4)
    ax.set_title(f"Tier A+B Rotation: 40 vs 42 universe (with GLD/TLT), {t0:%Y-%m} to {nav_full.index[-1]:%Y-%m}")
    ax.set_ylabel("NAV (normalised to 1.0 at start)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG_MACRO, dpi=150)
    plt.close(fig)

    print(f"\nSaved outputs to {OUTPUT_DIR}/ (plots: {OUTPUT_FIG_FULL}, {OUTPUT_FIG_COMMON}, {OUTPUT_FIG_MACRO})")


# ==============================================================================
# STABILITY SCAN (former tier_ab_stability.py)
# ==============================================================================
TEST_OUTPUT_DIR: str = f"{sr.RESULT_ROOT}/tests"
TEST_OUTPUT_RESULTS: str = f"{TEST_OUTPUT_DIR}/tier_ab_stability_results.csv"
TEST_OUTPUT_HEATMAP: str = f"{TEST_OUTPUT_DIR}/tier_ab_stability_heatmaps.png"

TOP_NS = [3, 5, 7, 10]
LOOKBACKS = [126, 252, 504]
VOL_TARGETS = [None, 0.20]
MOMENTUM_MIN_HISTORY = 252


def prepare_data(prices: pd.DataFrame) -> dict:
    """Precompute daily returns and vectorised momentum scores for a price panel."""
    prices = prices.sort_index()
    daily_rets = prices.pct_change(fill_method=None).dropna()

    # Match sr.calc_vol_adj_momentum exactly: prices.iloc[-21] = shift(20),
    # prices.iloc[-252] = shift(251), vol = std of trailing 252 daily returns.
    vol252 = daily_rets.rolling(252).std()
    scores = (prices.shift(20) / prices.shift(251) - 1.0) / vol252.reindex(prices.index)
    return {"prices": prices, "daily_rets": daily_rets, "scores": scores}


def backtest_grid(
    data: dict,
    top_n: int = 5,
    lookback_days: int = 252,
    vol_target: float | None = None,
    rebalance_freq: str = "monthly",
    fee_rate: float = FEE_RATE,
) -> dict:
    """Vectorised interval backtest identical in logic to run_strategy_backtest."""
    prices = data["prices"]
    daily_rets = data["daily_rets"]
    scores = data["scores"]

    rebalance_dates = sr.get_rebalance_dates(prices.index, rebalance_freq=rebalance_freq)
    t0 = rebalance_dates[0]

    def state(d: pd.Timestamp):
        row = scores.loc[d].dropna().sort_values(ascending=False)
        selected = row.index[:top_n].tolist()
        rets_win = daily_rets.loc[:d, selected].tail(lookback_days)
        weights = sr.hrp_weights_from_rets(rets_win)

        if vol_target is None:
            scale = 1.0
        else:
            port_rets = (daily_rets.loc[:d, selected] * weights.reindex(selected)).sum(axis=1)
            if len(port_rets) >= 21:
                ewma_var = port_rets.pow(2).ewm(alpha=1.0 - EWMA_LAMBDA, adjust=False).mean().iloc[-1]
                ewma_vol = float(np.sqrt(ewma_var) * np.sqrt(252))
                scale = min(vol_target / ewma_vol, 1.0) if ewma_vol > 0 else 1.0
            else:
                scale = 1.0

        risky = pd.Series(0.0, index=prices.columns, dtype=float)
        risky.loc[selected] = weights.reindex(selected) * scale
        return risky, 1.0 - scale, selected, scale

    risky_w, cash_w, selected, scale0 = state(t0)
    nav_level = 1.0
    nav_records: list[tuple[pd.Timestamp, float]] = [(t0, nav_level)]
    turnovers: list[float] = []
    exposures: list[float] = [scale0]
    selection_counts = {t: 0 for t in prices.columns}
    for t in selected:
        selection_counts[t] += 1

    n_rebalances = len(rebalance_dates)
    for k, reb_date in enumerate(rebalance_dates):
        next_reb = rebalance_dates[k + 1] if k + 1 < n_rebalances else None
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
        else:
            cum = None
            risky_part = np.zeros(len(idx))
        cash_factor = (1.0 + DAILY_RF_RET) ** np.arange(1, len(idx) + 1)
        port_factor = risky_part + cash_w * cash_factor
        path = nav_level * port_factor
        for date, level in zip(idx, path):
            nav_records.append((date, float(level)))

        # End-of-interval drifted weights
        total_end = float(port_factor[-1])
        risk_drift = pd.Series(0.0, index=prices.columns, dtype=float)
        if sel:
            risk_drift.loc[sel] = risky_w.loc[sel] * cum.iloc[-1] / total_end
        cash_drift = cash_w * float(cash_factor[-1]) / total_end
        nav_level = float(path[-1])

        if next_reb is not None:
            new_risky, new_cash, new_selected, new_scale = state(next_reb)
            turnover = 0.5 * (float(np.abs(new_risky - risk_drift).sum()) + abs(new_cash - cash_drift))
            turnovers.append(turnover)
            if fee_rate > 0.0:
                nav_level *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (next_reb, nav_level)
            risky_w, cash_w = new_risky, new_cash
            exposures.append(new_scale)
            for t in new_selected:
                selection_counts[t] += 1

    nav_series = pd.Series(
        [v for _, v in nav_records],
        index=pd.DatetimeIndex([d for d, _ in nav_records]),
    )
    avg_turnover_pct = float(np.mean(turnovers)) * 100.0 if turnovers else 0.0
    periods_per_year = 12 if rebalance_freq == "monthly" else 4
    return {
        "nav": nav_series,
        "annual_turnover_pct": avg_turnover_pct * periods_per_year,
        "avg_exposure_pct": float(np.mean(exposures)) * 100.0,
        "min_exposure_pct": float(np.min(exposures)) * 100.0,
        "max_exposure_pct": float(np.max(exposures)) * 100.0,
        "inception": t0,
    }


def metrics_row(res: dict, universe: str, top_n: int, lookback: int, vol_target: float | None,
                rebalance_freq: str, note: str = "") -> dict:
    summary = sr.summarize_series(res["nav"], res["annual_turnover_pct"])
    return {
        "Universe": universe,
        "TopN": top_n,
        "HRP_Lookback": lookback,
        "Vol_Target": vol_target if vol_target is not None else 0.0,
        "Rebalance": rebalance_freq,
        "Note": note,
        "CAGR (%)": summary["CAGR (%)"],
        "Ann Vol (%)": summary["Ann Vol (%)"],
        "Sharpe": summary["Sharpe"],
        "Sortino": summary["Sortino"],
        "MDD (%)": summary["MDD (%)"],
        "Calmar": summary["Calmar"],
        "Turnover (%/yr)": summary["Turnover (%/yr)"],
        "Avg Exposure (%)": round(res["avg_exposure_pct"], 2),
        "Min Exposure (%)": round(res["min_exposure_pct"], 2),
        "Max Exposure (%)": round(res["max_exposure_pct"], 2),
    }


# ==============================================================================
# 5. MAIN
# ==============================================================================
def run_stability() -> None:
    provider = build_price_provider()
    end_date = MarketClock("^GSPC").latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    universe = load_universe()
    base_tickers = universe["Ticker"].tolist()
    prices_40 = fetch_universe_prices(provider, base_tickers, sr.PRICE_HISTORY_START, request_end)
    prices_42 = fetch_universe_prices(
        provider, base_tickers + MACRO_EXTENSION, sr.PRICE_HISTORY_START, request_end
    )
    datasets = {
        "40": prepare_data(prices_40),
        "42": prepare_data(prices_42),
    }

    # Sanity check of vectorised momentum scores against sr.calc_vol_adj_momentum
    check_date = prices_40.index[int(len(prices_40) * 0.8)]
    chk_prices = prices_40.loc[:check_date]
    chk_rets = chk_prices.pct_change(fill_method=None).dropna()
    expected = sr.calc_vol_adj_momentum(chk_prices["XLK"], chk_rets["XLK"])
    actual = datasets["40"]["scores"].loc[check_date, "XLK"]
    print(f"Momentum formula check ({check_date:%Y-%m-%d}, XLK): expected {expected:.8f}, actual {actual:.8f}")

    rows: list[dict] = []

    # Main grid: universe x top_n x lookback x vol_target, monthly
    print("\n=== Running main grid (2 x 4 x 3 x 2 = 48 runs) ===")
    for uname, data in datasets.items():
        for top_n in TOP_NS:
            for lookback in LOOKBACKS:
                for vol_target in VOL_TARGETS:
                    res = backtest_grid(data, top_n=top_n, lookback_days=lookback, vol_target=vol_target)
                    rows.append(metrics_row(res, uname, top_n, lookback, vol_target, "monthly"))
        print(f"  universe {uname}: main grid done")

    # Rebalance frequency test (baseline top5, lookback 252)
    for uname, data in datasets.items():
        for freq in ("monthly", "quarterly"):
            for vol_target in VOL_TARGETS:
                res = backtest_grid(data, top_n=5, lookback_days=252, vol_target=vol_target, rebalance_freq=freq)
                rows.append(metrics_row(res, uname, 5, 252, vol_target, freq, note="schedule test"))

    # Target-vol level test (baseline top5, lookback 252, monthly)
    for uname, data in datasets.items():
        for target in (0.15, 0.25):
            res = backtest_grid(data, top_n=5, lookback_days=252, vol_target=target)
            rows.append(metrics_row(res, uname, 5, 252, target, "monthly", note="vol level test"))

    results = pd.DataFrame(rows)
    print("\n=== Parameter stability results ===")
    print(results.to_string(index=False))

    # Save results
    os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)
    results.to_csv(TEST_OUTPUT_RESULTS, index=False)

    # Pivot summaries (Sharpe)
    print("\n=== Sharpe ratio pivots (rows top_n, columns HRP lookback) ===")
    main_grid = results[results["Note"] == ""].copy()
    for uname in ("40", "42"):
        for vol in (0.0, 0.20):
            part = main_grid[(main_grid["Universe"] == uname) & (main_grid["Vol_Target"] == vol)]
            if part.empty:
                continue
            pivot = part.pivot(index="TopN", columns="HRP_Lookback", values="Sharpe")
            print(f"\nUniverse {uname}, vol target {'off' if vol == 0 else f'{vol:.0%}'}:")
            print(pivot.to_string())

    print("\n=== Stability range by universe / vol target (main grid) ===")
    for (uname, vol), part in main_grid.groupby(["Universe", "Vol_Target"]):
        print(
            f"Universe {uname}, vol {vol:.0%}: "
            f"Sharpe {part['Sharpe'].min():.3f}..{part['Sharpe'].max():.3f} "
            f"(median {part['Sharpe'].median():.3f}); "
            f"CAGR {part['CAGR (%)'].min():.2f}%..{part['CAGR (%)'].max():.2f}% "
            f"(median {part['CAGR (%)'].median():.2f}%); "
            f"MDD {part['MDD (%)'].max():.2f}%..{part['MDD (%)'].min():.2f}% "
            f"(median {part['MDD (%)'].median():.2f}%)"
        )

    # Heatmap plot of Sharpe across top_n x lookback for universe 40/42, vol off/on
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    panels = [("40", 0.0), ("40", 0.20), ("42", 0.0), ("42", 0.20)]
    for ax, (uname, vol) in zip(axes.flatten(), panels):
        part = main_grid[(main_grid["Universe"] == uname) & (main_grid["Vol_Target"] == vol)]
        pivot = part.pivot(index="TopN", columns="HRP_Lookback", values="Sharpe").reindex(
            index=TOP_NS, columns=LOOKBACKS
        )
        im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="viridis")
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.iloc[i, j]
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white", fontsize=10)
        ax.set_xticks(range(len(LOOKBACKS)), labels=[str(x) for x in LOOKBACKS])
        ax.set_yticks(range(len(TOP_NS)), labels=[str(x) for x in TOP_NS])
        ax.set_xlabel("HRP lookback (days)")
        ax.set_ylabel("Top N")
        ax.set_title(f"Universe {uname}, vol target {'off' if vol == 0 else f'{vol:.0%}'}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Sharpe stability (net of {FEE_RATE * 100:.1f}% fee per trade)")
    fig.tight_layout()
    fig.savefig(TEST_OUTPUT_HEATMAP, dpi=150)
    plt.close(fig)

    print(f"\nSaved stability results to {TEST_OUTPUT_RESULTS}")
    print(f"Saved Sharpe heatmaps to {TEST_OUTPUT_HEATMAP}")


# ==============================================================================
# TURNOVER TESTS (former tier_ab_turnover_test.py)
# ==============================================================================
TURNOVER_OUTPUT_DIR: str = f"{sr.RESULT_ROOT}/tests"
TURNOVER_OUTPUT_RESULTS: str = f"{TURNOVER_OUTPUT_DIR}/tier_ab_turnover_test.csv"
TURNOVER_OUTPUT_FIG: str = f"{TURNOVER_OUTPUT_DIR}/tier_ab_turnover_test.png"

TURNOVER_TOP_N: int = 5
TURNOVER_LOOKBACK_DAYS: int = 252
TURNOVER_VOL_TARGETS = [None, 0.20]


def backtest_with_rules(
    data: dict,
    top_n: int = TURNOVER_TOP_N,
    lookback_days: int = TURNOVER_LOOKBACK_DAYS,
    vol_target: float | None = None,
    exit_rank: int | None = None,
    weight_band: float = 0.0,
    fee_rate: float = FEE_RATE,
) -> dict:
    """
    Vectorised monthly backtest with optional rank buffer and weight no-trade band.

    - exit_rank: if None, re-select top_n every month; otherwise keep holdings while
      their momentum rank is <= exit_rank and fill vacancies with highest-ranked names.
    - weight_band: skip a rebalance if one-way turnover to the new target <= band.
    """
    prices = data["prices"]
    daily_rets = data["daily_rets"]
    scores = data["scores"]
    rebalance_dates = sr.get_rebalance_dates(prices.index, rebalance_freq="monthly")
    t0 = rebalance_dates[0]

    def target_state(held: list[str], d: pd.Timestamp):
        rets_win = daily_rets.loc[:d, held].tail(lookback_days)
        weights = sr.hrp_weights_from_rets(rets_win)
        if vol_target is None:
            scale = 1.0
        else:
            port_rets = (daily_rets.loc[:d, held] * weights.reindex(held)).sum(axis=1)
            if len(port_rets) >= 21:
                ewma_var = port_rets.pow(2).ewm(alpha=1.0 - EWMA_LAMBDA, adjust=False).mean().iloc[-1]
                ewma_vol = float(np.sqrt(ewma_var) * np.sqrt(252))
                scale = min(vol_target / ewma_vol, 1.0) if ewma_vol > 0 else 1.0
            else:
                scale = 1.0
        risky = pd.Series(0.0, index=prices.columns, dtype=float)
        risky.loc[held] = weights.reindex(held) * scale
        return risky, 1.0 - scale, scale

    def choose_holdings(d: pd.Timestamp, current_held: list[str]) -> list[str]:
        ranked = scores.loc[d].dropna().sort_values(ascending=False).index.tolist()
        if exit_rank is None:
            return ranked[:top_n]
        rank_map = {t: i + 1 for i, t in enumerate(ranked)}
        keep = [t for t in current_held if rank_map.get(t, 10**9) <= exit_rank]
        candidates = [t for t in ranked if t not in keep]
        return keep + candidates[: max(0, top_n - len(keep))]

    held = choose_holdings(t0, [])
    risky_w, cash_w, scale0 = target_state(held, t0)
    nav_level = 1.0
    nav_records: list[tuple[pd.Timestamp, float]] = [(t0, nav_level)]
    turnovers: list[float] = []
    exposures: list[float] = [scale0]
    selection_counts = {t: 0 for t in prices.columns}
    for t in held:
        selection_counts[t] += 1
    n_executed = 0

    n_rebalances = len(rebalance_dates)
    for k, reb_date in enumerate(rebalance_dates):
        next_reb = rebalance_dates[k + 1] if k + 1 < n_rebalances else None
        if next_reb is None:
            idx = daily_rets.index[daily_rets.index > reb_date]
        else:
            idx = daily_rets.index[(daily_rets.index > reb_date) & (daily_rets.index <= next_reb)]
        if len(idx) == 0:
            continue

        r = daily_rets.loc[idx]
        sel = held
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
            new_held = choose_holdings(next_reb, held)
            new_risky, new_cash, new_scale = target_state(new_held, next_reb)
            turnover = 0.5 * (float(np.abs(new_risky - risk_drift).sum()) + abs(new_cash - cash_drift))

            do_rebalance = (weight_band <= 0.0) or (turnover > weight_band)
            turnovers.append(turnover if do_rebalance else 0.0)

            if do_rebalance:
                if fee_rate > 0.0:
                    nav_level *= (1.0 - 2.0 * fee_rate * turnover)
                    nav_records[-1] = (next_reb, nav_level)
                risky_w, cash_w = new_risky, new_cash
                held = new_held
                n_executed += 1
                for t in held:
                    selection_counts[t] += 1
            else:
                # weights stay drifted (risky_w / cash_w not updated to drifted values;
                # drift is handled implicitly by the interval formula using fixed shares)
                risky_w, cash_w = risk_drift, cash_drift

    nav_series = pd.Series(
        [v for _, v in nav_records],
        index=pd.DatetimeIndex([d for d, _ in nav_records]),
    )
    avg_turnover_pct = float(np.mean(turnovers)) * 100.0 if turnovers else 0.0
    return {
        "nav": nav_series,
        "annual_turnover_pct": avg_turnover_pct * 12.0,
        "n_executed": n_executed,
        "exposures": exposures,
        "inception": t0,
    }


# ==============================================================================
# 4. MAIN
# ==============================================================================
def run_turnover() -> None:
    provider = build_price_provider()
    end_date = MarketClock("^GSPC").latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    universe = load_universe()
    base_tickers = universe["Ticker"].tolist()
    prices_40 = fetch_universe_prices(provider, base_tickers, sr.PRICE_HISTORY_START, request_end)
    prices_42 = fetch_universe_prices(
        provider, base_tickers + MACRO_EXTENSION, sr.PRICE_HISTORY_START, request_end
    )
    datasets = {"40": prepare_data(prices_40), "42": prepare_data(prices_42)}

    variants = [
        ("baseline", None, 0.0),
        ("exit7 buffer", 7, 0.0),
        ("exit8 buffer", 8, 0.0),
        ("band 10%", None, 0.10),
        ("band 20%", None, 0.20),
        ("band 30%", None, 0.30),
        ("band 50%", None, 0.50),
        ("band 100%", None, 1.00),
        ("exit7 + band20", 7, 0.20),
        ("exit7 + band50", 7, 0.50),
    ]

    rows = []
    navs: dict[tuple[str, str, bool], pd.Series] = {}
    print("=== Turnover-reduction test (monthly, net of 0.1%/trade-leg fee) ===")
    for uname, data in datasets.items():
        for label, exit_rank, band in variants:
            for vol_target in TURNOVER_VOL_TARGETS:
                res = backtest_with_rules(
                    data, top_n=TURNOVER_TOP_N, lookback_days=TURNOVER_LOOKBACK_DAYS,
                    vol_target=vol_target, exit_rank=exit_rank, weight_band=band,
                )
                summary = sr.summarize_series(res["nav"], res["annual_turnover_pct"])
                rows.append({
                    "Universe": uname,
                    "Variant": label,
                    "Vol_Target": 0.0 if vol_target is None else vol_target,
                    "CAGR (%)": summary["CAGR (%)"],
                    "Ann Vol (%)": summary["Ann Vol (%)"],
                    "Sharpe": summary["Sharpe"],
                    "Sortino": summary["Sortino"],
                    "MDD (%)": summary["MDD (%)"],
                    "Calmar": summary["Calmar"],
                    "Turnover (%/yr)": summary["Turnover (%/yr)"],
                    "Executed Rebalances": res["n_executed"],
                })
                navs[(uname, label, vol_target is not None)] = res["nav"]

    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    os.makedirs(TURNOVER_OUTPUT_DIR, exist_ok=True)
    results.to_csv(TURNOVER_OUTPUT_RESULTS, index=False)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
    for ax, uname in zip(axes, ("40", "42")):
        for label, color, lw in (
            ("baseline", "tab:red", 1.6),
            ("exit7 buffer", "tab:orange", 1.4),
            ("band 20%", "tab:green", 1.4),
            ("band 50%", "tab:cyan", 1.4),
            ("exit7 + band50", "tab:purple", 2.0),
        ):
            nav = navs[(uname, label, False)]
            ax.plot(nav.index, nav, label=label, color=color, linewidth=lw)
        bench = navs[(uname, "baseline", False)].copy()
        ax.set_title(f"Universe {uname}: turnover-reduction variants (vol target off)")
        ax.set_ylabel("NAV (start = 1.0)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(TURNOVER_OUTPUT_FIG, dpi=150)
    plt.close(fig)
    print(f"\nSaved results to {TURNOVER_OUTPUT_RESULTS}")
    print(f"Saved plot to {TURNOVER_OUTPUT_FIG}")

# ==============================================================================
# CLI
# ==============================================================================
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Tier A+B ETF rotation tasks")
    parser.add_argument(
        "task", nargs="?", default="all",
        choices=["rotation", "stability", "turnover", "all"],
        help="which task to run (default: all)",
    )
    args = parser.parse_args()
    if args.task in ("rotation", "all"):
        run_rotation()
    if args.task in ("stability", "all"):
        run_stability()
    if args.task in ("turnover", "all"):
        run_turnover()


if __name__ == "__main__":
    main()
