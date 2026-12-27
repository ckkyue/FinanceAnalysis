"""
US multi-asset rotation strategy backtest.

Strategy (monthly rebalance):

1. Universe: the 11 Select Sector SPDR ETFs (XL*) plus 4 macro ETFs:
   GLD (gold), TLT (long-term US Treasury bonds), AAXJ (Asia ex-Japan equity),
   VGK (Europe equity). ^GSPC is the benchmark.
   Daily prices come from Yahoo Finance through the cached OOP data layer.
2. Signal: at the first trading day of each month, compute
   vol_adj_momentum = (P[t-21] / P[t-252] - 1) / std(daily returns, 252 days),
   using data up to and including that close.
3. Selection: hold the top 2 assets ranked by vol_adj_momentum.
4. Weighting: weights are inversely proportional to each selected asset's
   60-day realized volatility (60 trading-day standard deviation of daily
   returns), normalised to sum to 100%.
5. EWMA volatility targeting: as in "Program/notebooks/momentum_v1.ipynb", estimate the
   selected portfolio's EWMA annualised volatility (lambda = 0.94 on daily
   return variance, alpha = 1 - lambda, adjust=False, minimum 21 observations)
   and scale the risky exposure to a 20% annualised target
   (scale = 0.20 / ewma_vol, capped at 1.0 so no leverage is used).
   Uninvested cash earns the risk-free rate.
6. Optional MMTH filter (as in momentum_v1.ipynb): at each rebalance, if the
   MMTH close (TradingView INDEX:MMTH) is below 50, risky exposure is set to
   zero for that month (100% cash); otherwise the strategy invests normally.
   Backtests are reported for: base, base + EWMA vol target, base + MMTH
   filter, and base + MMTH filter + EWMA vol target.
7. Execution: rebalance at the close of the signal day; new weights take
   effect from the next trading day. Weights drift with daily returns
   between rebalances. Turnover is one-way half-L1: 0.5 * sum(|w_new - w_old|),
   including the cash leg.
8. Comparison: strategy NAV (four variants) vs ^GSPC and each universe ETF
   buy-and-hold over the same backtest window (CAGR, annualised vol, Sharpe,
   Sortino, MDD, Calmar, turnover).
9. Outputs: all files (NAV plot, comparison CSV, signal snapshot, selection
   frequency, weight histories) are written to "Result/sector_rotation/15_asset/".

Run from anywhere (the script resolves the repository root itself):

    MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation.py
"""

# ==============================================================================
# 0. ENVIRONMENT BOOTSTRAP
# ==============================================================================
import os
import sys
from pathlib import Path

# Resolve the repository root from this file's location: Program/sector_rotation.py -> repo root.
ROOT = Path(__file__).resolve().parent.parent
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

# Refactored OOP data layer
from core.data.calendar import MarketClock
from core.data.factory import build_price_provider
from core.data.provider import TVDatafeedProvider

# ==============================================================================
# 2. CONSTANTS
# ==============================================================================
RISK_FREE_RATE: float = 0.03     # Annualized risk-free rate (3.0%)
TRADING_DAYS: int = 252          # Trading days per year

PRICE_HISTORY_START: str = "1986-01-01"  # Provider applies a 40-year lookback from "end"
BENCHMARK_TICKER: str = "^GSPC"

# The 11 Select Sector SPDR ETFs (XL* sector universe)
SECTOR_NAMES: dict[str, str] = {
    "XLC": "Communication Services",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLE": "Energy",
    "XLF": "Financials",
    "XLV": "Health Care",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLK": "Technology",
    "XLU": "Utilities",
}

# Extra macro ETFs added to the 11-sector universe
EXTRA_ETF_NAMES: dict[str, str] = {
    "GLD": "Gold",
    "TLT": "Long-Term Treasury Bond",
    "AAXJ": "Asia ex-Japan Equity",
    "VGK": "Europe Equity",
}
UNIVERSE_NAMES: dict[str, str] = {**SECTOR_NAMES, **EXTRA_ETF_NAMES}

MOMENTUM_LOOKBACK_DAYS: int = 252   # 12 months
MOMENTUM_SKIP_DAYS: int = 21       # skip most recent month (12-minus-1)
VOL_TILT_WINDOW_DAYS: int = 60     # inverse-volatility weighting window
TOP_N_SECTORS: int = 2
MONTHS_PER_YEAR: int = 12

# EWMA volatility targeting (same convention as Program/notebooks/momentum_v1.ipynb)
TARGET_VOL: float = 0.20
EWMA_LAMBDA: float = 0.94
EWMA_MIN_OBS: int = 21
MAX_VOL_SCALE: float = 1.0        # Cap exposure at 100% (no leverage)
MARGIN_RATE: float = 0.05          # Annual financing rate (unused while MAX_VOL_SCALE = 1.0)
DAILY_RF_RET: float = (1.0 + RISK_FREE_RATE) ** (1.0 / TRADING_DAYS) - 1.0
DAILY_MARGIN_RET: float = (1.0 + MARGIN_RATE) ** (1.0 / TRADING_DAYS) - 1.0

# MMTH market-regime filter (momentum_v1: exposure = 0 when MMTH close < 50)
MMTH_TICKER: str = "MMTH"
MMTH_THRESHOLD: float = 50.0

RESULT_ROOT: str = "Result/sector_rotation"
OUTPUT_DIR: str = f"{RESULT_ROOT}/15_asset"
OUTPUT_FIGURE: str = f"{OUTPUT_DIR}/sector_rotation_nav.png"
OUTPUT_FIGURE_QUARTERLY: str = f"{OUTPUT_DIR}/sector_rotation_nav_quarterly.png"


# ==============================================================================
# 3. PERFORMANCE METRIC FUNCTIONS
# ==============================================================================
def calc_cagr(start_px: float, end_px: float, n_days: int) -> float:
    """
    Calculate Compound Annual Growth Rate (CAGR) in percent.

    Uses 252 trading days per year. Returns "np.nan" if inputs are non-positive.
    """
    if start_px <= 0 or end_px <= 0 or n_days <= 0:
        return np.nan
    years = n_days / TRADING_DAYS
    return ((end_px / start_px) ** (1 / years) - 1) * 100


def calc_sharpe(daily_rets: pd.Series) -> float:
    """Calculate annualized Sharpe ratio over "RISK_FREE_RATE"."""
    std = daily_rets.std()
    if std == 0 or np.isnan(std):
        return np.nan
    return (daily_rets.mean() * TRADING_DAYS - RISK_FREE_RATE) / (std * np.sqrt(TRADING_DAYS))


def calc_sortino(daily_rets: pd.Series) -> float:
    """Calculate annualized Sortino ratio using negative-return downside deviation."""
    downside_std = daily_rets[daily_rets < 0].std()
    if downside_std == 0 or np.isnan(downside_std):
        return np.nan
    return (daily_rets.mean() * TRADING_DAYS - RISK_FREE_RATE) / (downside_std * np.sqrt(TRADING_DAYS))


def calc_calmar(daily_rets: pd.Series, mdd_pct: float) -> float:
    """Calculate Calmar ratio against maximum drawdown (in percent)."""
    if mdd_pct == 0 or np.isnan(mdd_pct):
        return np.nan
    return (daily_rets.mean() * TRADING_DAYS - RISK_FREE_RATE) / abs(mdd_pct / 100)


def calc_vol_adj_momentum(prices: pd.Series, daily_rets: pd.Series) -> float:
    """Calculate 12-minus-1 month momentum scaled by 252-day realized volatility."""
    if len(daily_rets) < MOMENTUM_LOOKBACK_DAYS or prices.iloc[-MOMENTUM_LOOKBACK_DAYS] == 0:
        return np.nan
    ret_252_21 = (prices.iloc[-MOMENTUM_SKIP_DAYS] / prices.iloc[-MOMENTUM_LOOKBACK_DAYS]) - 1
    vol_252 = daily_rets.tail(MOMENTUM_LOOKBACK_DAYS).std()
    if vol_252 == 0 or np.isnan(vol_252):
        return np.nan
    return ret_252_21 / vol_252


def summarize_series(nav: pd.Series, turnover_ann_pct: float = 0.0) -> pd.Series:
    """
    Compute standard performance metrics for a normalized NAV series.

    Uses 252 trading days per year for CAGR. "nav" must contain at least 2 points.
    """
    if len(nav) < 2:
        raise ValueError("NAV series must contain at least 2 observations.")

    rets = nav.pct_change(fill_method=None).dropna()
    cagr = calc_cagr(nav.iloc[0], nav.iloc[-1], len(nav))
    ann_vol = rets.std() * np.sqrt(TRADING_DAYS) * 100.0
    mdd = ((nav - nav.cummax()) / nav.cummax()).min() * 100.0

    return pd.Series({
        "CAGR (%)": round(cagr, 2),
        "Ann Vol (%)": round(ann_vol, 2),
        "Sharpe": round(calc_sharpe(rets), 3),
        "Sortino": round(calc_sortino(rets), 3),
        "MDD (%)": round(mdd, 2),
        "Calmar": round(calc_calmar(rets, mdd), 3),
        "Turnover (%/yr)": round(turnover_ann_pct, 2),
    })


# ==============================================================================
# 3b. HRP WEIGHT HELPERS (shared by Tier A+B and extended 15-asset scripts)
# ==============================================================================
def _cluster_var(cov: pd.DataFrame, items: list[str]) -> float:
    """Inverse-variance portfolio variance for a cluster."""
    sub_cov = cov.loc[items, items].to_numpy(dtype=float)
    inv_diag = 1.0 / np.diag(sub_cov)
    ivp_w = inv_diag / np.sum(inv_diag)
    return float(ivp_w @ sub_cov @ ivp_w)


def hrp_weights_from_rets(rets_win: pd.DataFrame) -> pd.Series:
    """HRP weights from a daily-returns window (columns = selected assets)."""
    if rets_win.shape[1] == 1:
        return pd.Series(1.0, index=rets_win.columns)
    corr = rets_win.corr()
    cov = rets_win.cov()
    if corr.isna().any().any():
        raise ValueError("NaN correlation in HRP window.")

    dist_mat = np.sqrt(np.clip(0.5 * (1.0 - corr.to_numpy(dtype=float)), 0.0, 1.0))
    dist_mat = 0.5 * (dist_mat + dist_mat.T)
    np.fill_diagonal(dist_mat, 0.0)
    link = linkage(squareform(dist_mat, checks=True), method="ward")
    order = corr.index[leaves_list(link)].tolist()

    weights = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        next_clusters: list[list[str]] = []
        for cluster in clusters:
            if len(cluster) > 1:
                mid = len(cluster) // 2
                left, right = cluster[:mid], cluster[mid:]
                v_l = _cluster_var(cov, left)
                v_r = _cluster_var(cov, right)
                alpha = 0.5 if (v_l + v_r) == 0.0 else 1.0 - v_l / (v_l + v_r)
                weights[left] *= alpha
                weights[right] *= 1.0 - alpha
                next_clusters.extend([left, right])
        clusters = next_clusters
    return weights.reindex(rets_win.columns)


# ==============================================================================
# 4. DATA LOADING & COVERAGE
# ==============================================================================
def _extract_price_series(df: pd.DataFrame | None, name: str) -> pd.Series:
    """Return the adjusted close series (falling back to close), sorted and de-duplicated."""
    if df is None or df.empty:
        raise ValueError(f"No price history returned for {name!r}.")
    col = next((c for c in ("Adj Close", "Close") if c in df.columns), None)
    if col is None:
        raise ValueError(f"Neither 'Adj Close' nor 'Close' found for {name!r}.")
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    series.index = pd.to_datetime(series.index).normalize()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    series.name = name
    return series


def fetch_price_series(provider, tickers: list[str], start: str, end: str) -> dict[str, pd.Series]:
    """Fetch daily adjusted-close histories for all tickers via the provider chain."""
    histories: dict[str, pd.Series] = {}
    for ticker in tickers:
        df = provider.get_prices(ticker, start, end)
        if df is None or df.empty:
            raise ValueError(f"Failed to retrieve price data for {ticker} up to {end}.")
        histories[ticker] = _extract_price_series(df, ticker)
    return histories


def fetch_mmth_close(start: str, end: str) -> tuple[pd.Series, str]:
    """
    Fetch the MMTH Close series (TradingView INDEX:MMTH), with a CSV fallback.

    Uses TVDatafeedProvider first (fresh data through "end"); if TradingView
    fails, falls back to the latest "Price data/MMTH_*.csv" file on disk.

    Returns:
    - (close_series, source_label)
    """
    try:
        tv_provider = TVDatafeedProvider(exchange="INDEX", interval="1d", n_bars=10000)
        df = tv_provider.get_prices(MMTH_TICKER, start, end)
        if df is not None and not df.empty:
            series = _extract_price_series(df, MMTH_TICKER)
            return series, "TradingView INDEX:MMTH (live fetch)"
    except Exception as error:
        print(f"[MMTH] TradingView fetch failed: {error}; trying local CSV fallback.")

    from glob import glob

    candidates = sorted(glob("Price data/MMTH_*.csv"))
    if not candidates:
        raise FileNotFoundError("No MMTH data available from TradingView or local CSV.")
    csv_path = candidates[-1]
    df = pd.read_csv(csv_path, parse_dates=["Datetime"], index_col="Datetime")
    series = _extract_price_series(df, MMTH_TICKER)
    return series, f"local CSV fallback ({csv_path})"


def build_coverage_table(histories: dict[str, pd.Series]) -> pd.DataFrame:
    """Summarise each ticker's full available history (first/last date, observations, years)."""
    rows = []
    for ticker, series in histories.items():
        label = UNIVERSE_NAMES.get(ticker, "S&P 500 Index" if ticker == BENCHMARK_TICKER else ticker)
        calendar_years = (series.index[-1] - series.index[0]).days / 365.25
        rows.append({
            "Ticker": ticker,
            "Sector": label,
            "First Date": series.index[0].strftime("%Y-%m-%d"),
            "Last Date": series.index[-1].strftime("%Y-%m-%d"),
            "Trading Days": len(series),
            "Years": round(calendar_years, 1),
        })
    return pd.DataFrame(rows).set_index("Ticker")


# ==============================================================================
# 5. SIGNAL & WEIGHT COMPUTATION
# ==============================================================================
def compute_sector_scores(prices: pd.DataFrame) -> pd.DataFrame:
    """Return vol_adj_momentum and 60-day annualised volatility for each column."""
    daily_rets = prices.pct_change(fill_method=None).dropna()
    rows = {}
    for ticker in prices.columns:
        series = prices[ticker]
        rets = daily_rets[ticker]
        vol60 = rets.tail(VOL_TILT_WINDOW_DAYS).std() * np.sqrt(TRADING_DAYS)
        rows[ticker] = {
            "Vol-Adj Momentum": calc_vol_adj_momentum(series, rets),
            "Vol 60D (% ann.)": vol60 * 100.0 if pd.notna(vol60) else np.nan,
        }
    return pd.DataFrame(rows).T


def compute_target_weights(hist_prices: pd.DataFrame, top_n: int = TOP_N_SECTORS) -> tuple[pd.Series, pd.DataFrame]:
    """
    Rank sectors by vol_adj_momentum, pick the top "top_n", and weight inversely by 60-day vol.

    Returns:
    - weights: Series over all columns (zero for non-selected sectors) summing to 1.
    - scores: DataFrame with momentum and 60-day volatility for every sector.
    """
    scores = compute_sector_scores(hist_prices)
    ranked = scores["Vol-Adj Momentum"].dropna().sort_values(ascending=False)
    if len(ranked) < top_n:
        raise ValueError(f"Not enough valid momentum scores to select top {top_n} sectors.")

    selected = list(ranked.index[:top_n])
    weights = pd.Series(0.0, index=hist_prices.columns, dtype=float)

    inv_vol = {}
    for ticker in selected:
        vol_pct = scores.loc[ticker, "Vol 60D (% ann.)"]
        inv_vol[ticker] = 1.0 / vol_pct if pd.notna(vol_pct) and vol_pct > 0 else np.nan

    inv_vol_s = pd.Series(inv_vol, dtype=float)
    if inv_vol_s.isna().any() or inv_vol_s.sum() <= 0:
        # Fallback to equal weight among selected sectors if volatilities are unusable
        weights.loc[selected] = 1.0 / top_n
    else:
        weights.loc[selected] = inv_vol_s / inv_vol_s.sum()

    return weights, scores


def calc_ewma_vol_scale(
    hist_prices: pd.DataFrame,
    weights: pd.Series,
    target_vol: float = TARGET_VOL,
    lam: float = EWMA_LAMBDA,
    min_obs: int = EWMA_MIN_OBS,
) -> tuple[float, float]:
    """
    Compute the EWMA volatility-targeting scale factor (as in momentum_v1.ipynb).

    Uses the weighted pro-forma portfolio's daily returns up to the rebalance
    date, an EWMA variance with "alpha = 1 - lam" (adjust=False), annualised by
    sqrt(252), and returns "target_vol / ewma_annual_vol" capped at
    MAX_VOL_SCALE (1.0 = no leverage). Falls back to a scale of 1.0 when there
    are fewer than "min_obs" return observations or if the estimated
    volatility is non-positive.

    Returns:
    - (scale, ewma_annual_vol)
    """
    selected = [ticker for ticker in weights.index if weights.loc[ticker] > 0]
    prices_df = hist_prices[selected].ffill().dropna(how="all")
    rets_df = prices_df.pct_change(fill_method=None).dropna(how="all").fillna(0.0)
    port_rets = (rets_df * weights.reindex(selected)).sum(axis=1)

    if len(port_rets) < min_obs:
        return 1.0, np.nan

    ewma_var = port_rets.pow(2).ewm(alpha=1.0 - lam, adjust=False).mean().iloc[-1]
    ewma_annual_vol = float(np.sqrt(ewma_var) * np.sqrt(TRADING_DAYS))
    if ewma_annual_vol <= 0 or not np.isfinite(ewma_annual_vol):
        return 1.0, ewma_annual_vol
    return min(target_vol / ewma_annual_vol, MAX_VOL_SCALE), ewma_annual_vol


def get_rebalance_dates(
    index: pd.DatetimeIndex,
    rebalance_freq: str = "monthly",
    min_history_days: int = MOMENTUM_LOOKBACK_DAYS,
) -> list[pd.Timestamp]:
    """
    Return the first trading day of each rebalance period with at least
    "min_history_days" prior daily returns available (index position >= threshold).

    - "monthly": first trading day of each calendar month.
    - "quarterly": first trading day of each calendar quarter (Jan/Apr/Jul/Oct).
    """
    if rebalance_freq not in ("monthly", "quarterly"):
        raise ValueError(f"Invalid rebalance_freq: {rebalance_freq!r}. Expected 'monthly' or 'quarterly'.")

    def _period_key(date: pd.Timestamp) -> tuple[int, int]:
        if rebalance_freq == "monthly":
            return date.year, date.month
        return date.year, (date.month - 1) // 3

    rebalance_dates: list[pd.Timestamp] = []
    for i, current in enumerate(index):
        if i < min_history_days:
            continue
        if i == 0 or _period_key(current) != _period_key(index[i - 1]):
            rebalance_dates.append(current)
    return rebalance_dates


# ==============================================================================
# 6. BACKTEST
# ==============================================================================
def run_sector_rotation_backtest(
    prices: pd.DataFrame,
    top_n: int = TOP_N_SECTORS,
    vol_target: float | None = None,
    ewma_lambda: float = EWMA_LAMBDA,
    mmth_close: pd.Series | None = None,
    mmth_threshold: float = MMTH_THRESHOLD,
    rebalance_freq: str = "monthly",
    fee_rate: float = 0.0,
) -> dict:
    """
    Run the top-N inverse-volatility rotation walk-forward backtest.

    Weights at date t are computed from prices up to and including t, and take
    effect from the next trading day. Rebalancing occurs on the first trading
    day of each month ("monthly") or quarter ("quarterly") once a full 252-day
    momentum lookback is available.

    If "vol_target" is given, the risky weights of the top-N portfolio are
    scaled by "target_vol / EWMA annualised volatility" (momentum_v1 logic),
    capped at MAX_VOL_SCALE. Positive cash balances earn DAILY_RF_RET.

    If "mmth_close" is given, exposure is set to zero (all cash) on rebalance
    dates where the MMTH close is below "mmth_threshold" (momentum_v1 regime
    filter). This multiplies the volatility-target scale.

    Returns a dict with "nav", "weights", "rebalance_dates", "turnovers",
    "avg_turnover_pct", "annual_turnover_pct", "selection_counts",
    "inception", "exposures", "avg_exposure_pct", "min_exposure_pct",
    "max_exposure_pct", "ewma_vols", and "mmth_off_pct".
    """
    prices = prices.sort_index()
    daily_rets = prices.pct_change(fill_method=None).dropna()
    rebalance_dates = get_rebalance_dates(prices.index, rebalance_freq=rebalance_freq)
    if len(rebalance_dates) < 2:
        raise ValueError("Insufficient history for a rebalance backtest.")

    rebalance_set = set(rebalance_dates)
    t0 = rebalance_dates[0]

    def _target_state(as_of_date: pd.Timestamp) -> tuple[pd.Series, float, float, float, list[str], bool]:
        """Return (risky_weights, cash_weight, exposure, ewma_vol, selected, mmth_off)."""
        base_weights, _ = compute_target_weights(prices.loc[:as_of_date], top_n=top_n)
        selected = [ticker for ticker in base_weights.index if base_weights.loc[ticker] > 0]

        if vol_target is None:
            scale, ewma_vol = 1.0, np.nan
        else:
            scale, ewma_vol = calc_ewma_vol_scale(
                prices.loc[:as_of_date],
                base_weights,
                target_vol=vol_target,
                lam=ewma_lambda,
            )

        mmth_off = False
        mmth_multiplier = 1.0
        if mmth_close is not None:
            mmth_value = float(mmth_close.reindex(prices.index).ffill().loc[as_of_date])
            if mmth_value < mmth_threshold:
                mmth_off = True
                mmth_multiplier = 0.0

        exposure = scale * mmth_multiplier
        return base_weights * exposure, 1.0 - exposure, exposure, ewma_vol, selected, mmth_off

    risky_weights, cash_weight, initial_exposure, initial_ewma, initial_selected, initial_mmth_off = _target_state(t0)
    nav = 1.0

    nav_records: list[tuple[pd.Timestamp, float]] = [(t0, nav)]
    weight_history: list[tuple[pd.Timestamp, pd.Series]] = [(t0, risky_weights.copy())]
    turnovers: list[float] = []
    exposures: list[float] = [initial_exposure]
    ewma_vols: list[float] = [initial_ewma]
    mmth_flags: list[bool] = [initial_mmth_off]
    selection_counts = {ticker: 0 for ticker in prices.columns}
    for ticker in initial_selected:
        selection_counts[ticker] += 1

    for d in daily_rets.index[daily_rets.index > t0]:
        day_r = daily_rets.loc[d]

        # Cash earns the risk-free rate; a negative cash balance pays the margin rate
        cash_ret = DAILY_RF_RET if cash_weight >= 0 else DAILY_MARGIN_RET
        growth = float((risky_weights * (1.0 + day_r)).sum()) + cash_weight * (1.0 + cash_ret)
        nav *= growth
        nav_records.append((d, nav))

        # Drift risky weights and the cash balance by realized daily performance
        risky_weights = risky_weights * (1.0 + day_r) / growth
        cash_weight = cash_weight * (1.0 + cash_ret) / growth

        # Rebalance at the close; new weights take effect from d+1
        if d in rebalance_set:
            new_risky, new_cash, new_exposure, new_ewma, new_selected, new_mmth_off = _target_state(d)
            turnover = 0.5 * (float(np.abs(new_risky - risky_weights).sum()) + abs(new_cash - cash_weight))
            turnovers.append(turnover)
            if fee_rate > 0.0:
                # fee_rate is per trade leg; total traded notional = 2 * one-way turnover
                nav *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (d, nav)
            risky_weights, cash_weight = new_risky, new_cash
            weight_history.append((d, risky_weights.copy()))
            exposures.append(new_exposure)
            ewma_vols.append(new_ewma)
            mmth_flags.append(new_mmth_off)
            for ticker in new_selected:
                selection_counts[ticker] += 1

    nav_series = pd.Series(
        [value for _, value in nav_records],
        index=pd.DatetimeIndex([stamp for stamp, _ in nav_records]),
        name="Strategy",
    )
    weights_df = pd.DataFrame(
        [w for _, w in weight_history],
        index=pd.DatetimeIndex([stamp for stamp, _ in weight_history]),
    ).reindex(columns=prices.columns, fill_value=0.0)

    avg_turnover_pct = float(np.mean(turnovers)) * 100.0 if turnovers else 0.0
    periods_per_year = MONTHS_PER_YEAR if rebalance_freq == "monthly" else 4
    annual_turnover_pct = avg_turnover_pct * periods_per_year

    return {
        "nav": nav_series,
        "weights": weights_df,
        "rebalance_dates": rebalance_dates,
        "rebalance_freq": rebalance_freq,
        "turnovers": turnovers,
        "avg_turnover_pct": avg_turnover_pct,
        "annual_turnover_pct": annual_turnover_pct,
        "selection_counts": selection_counts,
        "inception": t0,
        "exposures": exposures,
        "avg_exposure_pct": float(np.mean(exposures)) * 100.0,
        "min_exposure_pct": float(np.min(exposures)) * 100.0,
        "max_exposure_pct": float(np.max(exposures)) * 100.0,
        "ewma_vols": ewma_vols,
        "mmth_off_pct": float(np.mean(mmth_flags)) * 100.0 if mmth_flags else 0.0,
    }


# ==============================================================================
# 7. MAIN
# ==============================================================================
def main() -> None:
    """Load universe ETFs, run the monthly rotation backtest, and print comparisons."""
    provider = build_price_provider()

    # Latest fully closed US market date according to the repository market clock.
    # Yahoo's "end" argument is exclusive, so request one calendar day later to include it.
    end_date = MarketClock("^GSPC").latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    tickers = list(UNIVERSE_NAMES.keys()) + [BENCHMARK_TICKER]

    print(f"=== Fetching daily prices from Yahoo Finance (latest closed session {end_date}) ===")
    histories = fetch_price_series(provider, tickers, PRICE_HISTORY_START, request_end)

    # ---- 7.1 Full available history per ticker ----
    print("\n=== Available history (longest history per ticker) ===")
    coverage = build_coverage_table(histories)
    print(coverage.to_string())

    universe_histories = {ticker: histories[ticker] for ticker in UNIVERSE_NAMES}
    common_start = max(series.index[0] for series in universe_histories.values())
    common_end = min(series.index[-1] for series in universe_histories.values())
    limiting = max(universe_histories, key=lambda t: universe_histories[t].index[0])
    print(
        f"\nCommon overlap across the {len(UNIVERSE_NAMES)} universe ETFs: {common_start:%Y-%m-%d} to {common_end:%Y-%m-%d} "
        f"({len(next(iter(universe_histories.values())).loc[common_start:common_end])} rows); "
        f"start limited by {limiting} ({UNIVERSE_NAMES[limiting]})."
    )

    # ---- 7.2 Align universe prices on the common window (plus benchmark) ----
    universe_prices = pd.concat(universe_histories.values(), axis=1, join="inner").dropna()
    universe_prices.columns = list(UNIVERSE_NAMES.keys())
    benchmark_prices = histories[BENCHMARK_TICKER].reindex(universe_prices.index).dropna()

    # ---- 7.2b MMTH regime filter series (TradingView INDEX:MMTH) ----
    mmth_close, mmth_source = fetch_mmth_close(PRICE_HISTORY_START, end_date)
    mmth_close = mmth_close.loc[:universe_prices.index[-1]]
    latest_mmth = float(mmth_close.iloc[-1])
    print(f"\n=== MMTH regime filter data ===\n{mmth_source}: {mmth_close.index[0]:%Y-%m-%d} to {mmth_close.index[-1]:%Y-%m-%d}; "
          f"latest close {latest_mmth:.2f} (threshold {MMTH_THRESHOLD:.0f} -> {'OFF / 100% cash' if latest_mmth < MMTH_THRESHOLD else 'ON'})")

    # ---- 7.3 Latest signal snapshot ----
    latest_weights, latest_scores = compute_target_weights(universe_prices)
    latest_scale, latest_ewma_vol = calc_ewma_vol_scale(universe_prices, latest_weights, target_vol=TARGET_VOL)
    mmth_multiplier = 0.0 if latest_mmth < MMTH_THRESHOLD else 1.0
    snapshot = latest_scores.copy()
    snapshot["Sector"] = [UNIVERSE_NAMES[t] for t in snapshot.index]
    snapshot["Selected Weight (%)"] = latest_weights.reindex(snapshot.index).fillna(0.0) * 100.0
    snapshot["Vol-Target Risky Weight (%)"] = snapshot["Selected Weight (%)"] * latest_scale
    snapshot["MMTH-Filtered Risky Weight (%)"] = snapshot["Vol-Target Risky Weight (%)"] * mmth_multiplier
    snapshot = snapshot[[
        "Sector", "Vol-Adj Momentum", "Vol 60D (% ann.)", "Selected Weight (%)",
        "Vol-Target Risky Weight (%)", "MMTH-Filtered Risky Weight (%)",
    ]]
    snapshot = snapshot.sort_values("Vol-Adj Momentum", ascending=False)
    print(f"\n=== Latest signal snapshot (as of {universe_prices.index[-1]:%Y-%m-%d}) ===")
    print(snapshot.round(3).to_string())
    print(
        f"EWMA annualised vol of top-2 portfolio: {latest_ewma_vol * 100:.2f}% -> "
        f"scale to {TARGET_VOL:.0%} target = {latest_scale:.4f} "
        f"(risky exposure {latest_scale * 100:.1f}%, cash {100 - latest_scale * 100:.1f}%); "
        f"MMTH filter {'OFF (0% risky)' if mmth_multiplier == 0 else 'ON (1.0x)'}."
    )

    # ---- 7.4 Run the monthly backtest (four variants) ----
    result = run_sector_rotation_backtest(universe_prices, top_n=TOP_N_SECTORS)
    targeted = run_sector_rotation_backtest(universe_prices, top_n=TOP_N_SECTORS, vol_target=TARGET_VOL)
    mmth_result = run_sector_rotation_backtest(universe_prices, top_n=TOP_N_SECTORS, mmth_close=mmth_close)
    mmth_targeted = run_sector_rotation_backtest(
        universe_prices, top_n=TOP_N_SECTORS, vol_target=TARGET_VOL, mmth_close=mmth_close
    )
    nav = result["nav"]
    t0 = result["inception"]

    print("\n=== Monthly rotation backtest ===")
    print(f"Backtest window: {t0:%Y-%m-%d} to {nav.index[-1]:%Y-%m-%d} ({len(nav)} trading days)")
    print(f"Rebalances: {len(result['rebalance_dates'])} (monthly, first trading day of each month)")

    for label, res in (
        ("Base", result),
        ("Vol-target", targeted),
        ("MMTH filter", mmth_result),
        ("MMTH + vol-target", mmth_targeted),
    ):
        line = (
            f"{label}: avg turnover/reb {res['avg_turnover_pct']:.2f}% "
            f"(ann. {res['annual_turnover_pct']:.2f}%/yr), exposure avg {res['avg_exposure_pct']:.1f}% "
            f"(min {res['min_exposure_pct']:.1f}%, max {res['max_exposure_pct']:.1f}%)"
        )
        if res["mmth_off_pct"] > 0:
            line += f", MMTH OFF in {res['mmth_off_pct']:.1f}% of rebalances"
        print(line)

    # ---- 7.4b Quarterly rebalance variants (same four strategies) ----
    q_result = run_sector_rotation_backtest(universe_prices, top_n=TOP_N_SECTORS, rebalance_freq="quarterly")
    q_targeted = run_sector_rotation_backtest(
        universe_prices, top_n=TOP_N_SECTORS, vol_target=TARGET_VOL, rebalance_freq="quarterly"
    )
    q_mmth_result = run_sector_rotation_backtest(
        universe_prices, top_n=TOP_N_SECTORS, mmth_close=mmth_close, rebalance_freq="quarterly"
    )
    q_mmth_targeted = run_sector_rotation_backtest(
        universe_prices, top_n=TOP_N_SECTORS, vol_target=TARGET_VOL, mmth_close=mmth_close,
        rebalance_freq="quarterly",
    )
    print("\n=== Quarterly rotation backtest ===")
    print(f"Rebalances: {len(q_result['rebalance_dates'])} (quarterly, first trading day of Jan/Apr/Jul/Oct)")
    for label, res in (
        ("Base", q_result),
        ("Vol-target", q_targeted),
        ("MMTH filter", q_mmth_result),
        ("MMTH + vol-target", q_mmth_targeted),
    ):
        line = (
            f"{label}: avg turnover/reb {res['avg_turnover_pct']:.2f}% "
            f"(ann. {res['annual_turnover_pct']:.2f}%/yr), exposure avg {res['avg_exposure_pct']:.1f}% "
            f"(min {res['min_exposure_pct']:.1f}%, max {res['max_exposure_pct']:.1f}%)"
        )
        if res["mmth_off_pct"] > 0:
            line += f", MMTH OFF in {res['mmth_off_pct']:.1f}% of rebalances"
        print(line)

    selection_table = (
        pd.Series(result["selection_counts"])
        .rename("Months Selected")
        .to_frame()
        .assign(Sector=lambda d: [UNIVERSE_NAMES[t] for t in d.index])
        .assign(**{"Selection Rate (%)": lambda d: d["Months Selected"] / len(result["rebalance_dates"]) * 100.0})
        .loc[lambda d: d["Months Selected"] > 0]
        .sort_values("Months Selected", ascending=False)
        .round(2)
    )
    print("\n--- Selection frequency ---")
    print(selection_table.to_string())

    q_selection_table = (
        pd.Series(q_result["selection_counts"])
        .rename("Quarters Selected")
        .to_frame()
        .assign(Sector=lambda d: [UNIVERSE_NAMES[t] for t in d.index])
        .assign(**{"Selection Rate (%)": lambda d: d["Quarters Selected"] / len(q_result["rebalance_dates"]) * 100.0})
        .loc[lambda d: d["Quarters Selected"] > 0]
        .sort_values("Quarters Selected", ascending=False)
        .round(2)
    )

    # ---- 7.5 Performance comparison: strategies vs ^GSPC vs each universe ETF ----
    window_index = nav.index
    rows: dict[str, pd.Series] = {
        "Strategy (top-2 inv-vol) [monthly]": summarize_series(nav, result["annual_turnover_pct"]),
        "Strategy + 20% EWMA vol target [monthly]": summarize_series(
            targeted["nav"], targeted["annual_turnover_pct"]
        ),
        "Strategy + MMTH filter [monthly]": summarize_series(mmth_result["nav"], mmth_result["annual_turnover_pct"]),
        "Strategy + MMTH + 20% EWMA vol target [monthly]": summarize_series(
            mmth_targeted["nav"], mmth_targeted["annual_turnover_pct"]
        ),
        "Strategy (top-2 inv-vol) [quarterly]": summarize_series(
            q_result["nav"], q_result["annual_turnover_pct"]
        ),
        "Strategy + 20% EWMA vol target [quarterly]": summarize_series(
            q_targeted["nav"], q_targeted["annual_turnover_pct"]
        ),
        "Strategy + MMTH filter [quarterly]": summarize_series(
            q_mmth_result["nav"], q_mmth_result["annual_turnover_pct"]
        ),
        "Strategy + MMTH + 20% EWMA vol target [quarterly]": summarize_series(
            q_mmth_targeted["nav"], q_mmth_targeted["annual_turnover_pct"]
        ),
    }

    benchmark_nav = benchmark_prices.loc[window_index] / benchmark_prices.loc[window_index].iloc[0]
    rows[f"{BENCHMARK_TICKER} (S&P 500)"] = summarize_series(benchmark_nav)

    for ticker in UNIVERSE_NAMES:
        asset_nav = universe_prices[ticker].loc[window_index] / universe_prices[ticker].loc[window_index].iloc[0]
        rows[f"{ticker} - {UNIVERSE_NAMES[ticker]}"] = summarize_series(asset_nav)

    comparison = pd.DataFrame(rows).T
    comparison.index.name = "Portfolio / Asset"
    print(f"\n=== Performance comparison (same window: {t0:%Y-%m-%d} to {nav.index[-1]:%Y-%m-%d}) ===")
    print(comparison.to_string())
    print(
        "Note: ETF prices use Adj Close (dividends reinvested); ^GSPC is a price index "
        "(excludes dividends), so its total return would be higher by roughly its dividend yield. "
        "Turnover is one-way; transaction costs are not modelled. Vol-target exposure is capped "
        "at 100% (no leverage); uninvested cash earns the 3% risk-free rate. MMTH filter: exposure = 0 "
        "when INDEX:MMTH close < 50 at the rebalance date."
    )

    # ---- 7.6 Save outputs (CSV tables + weight histories) ----
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    comparison.to_csv(os.path.join(OUTPUT_DIR, "performance_comparison.csv"))
    snapshot.round(4).to_csv(os.path.join(OUTPUT_DIR, "latest_signal.csv"))
    selection_table.to_csv(os.path.join(OUTPUT_DIR, "selection_frequency.csv"))
    q_selection_table.to_csv(os.path.join(OUTPUT_DIR, "selection_frequency_quarterly.csv"))
    result["weights"].to_csv(os.path.join(OUTPUT_DIR, "weights_base.csv"))
    targeted["weights"].to_csv(os.path.join(OUTPUT_DIR, "weights_vol_target.csv"))
    mmth_result["weights"].to_csv(os.path.join(OUTPUT_DIR, "weights_mmth_filter.csv"))
    mmth_targeted["weights"].to_csv(os.path.join(OUTPUT_DIR, "weights_mmth_vol_target.csv"))
    q_result["weights"].to_csv(os.path.join(OUTPUT_DIR, "weights_base_quarterly.csv"))
    q_targeted["weights"].to_csv(os.path.join(OUTPUT_DIR, "weights_vol_target_quarterly.csv"))
    q_mmth_result["weights"].to_csv(os.path.join(OUTPUT_DIR, "weights_mmth_filter_quarterly.csv"))
    q_mmth_targeted["weights"].to_csv(os.path.join(OUTPUT_DIR, "weights_mmth_vol_target_quarterly.csv"))

    # ---- 7.7 Plot NAV comparison ----
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for ticker in UNIVERSE_NAMES:
        series = universe_prices[ticker].loc[window_index]
        ax.plot(window_index, series / series.iloc[0], color="grey", linewidth=0.8, alpha=0.3)
    ax.plot(window_index, benchmark_nav, label="^GSPC (S&P 500)", color="tab:blue", linewidth=1.5)
    ax.plot(window_index, nav, label="Strategy (top-2, inv-vol)", color="tab:red", linewidth=1.4)
    ax.plot(window_index, targeted["nav"], label="Strategy + 20% EWMA vol target", color="tab:green", linewidth=1.4)
    ax.plot(window_index, mmth_result["nav"], label="Strategy + MMTH filter", color="tab:orange", linewidth=1.8)
    ax.plot(window_index, mmth_targeted["nav"], label="Strategy + MMTH + 20% EWMA vol target",
            color="tab:purple", linewidth=2.0)
    ax.plot([], [], color="grey", linewidth=0.8, alpha=0.3, label=f"{len(UNIVERSE_NAMES)} universe ETFs (buy & hold)")
    ax.set_title(f"US Sector+Macro Rotation vs S&P 500 and ETFs (monthly rebalance, {t0:%Y-%m} to {nav.index[-1]:%Y-%m})")
    ax.set_ylabel("NAV (normalised to 1.0 at start)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIGURE, dpi=150)
    plt.close(fig)

    # Quarterly plot
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for ticker in UNIVERSE_NAMES:
        series = universe_prices[ticker].loc[window_index]
        ax.plot(window_index, series / series.iloc[0], color="grey", linewidth=0.8, alpha=0.3)
    ax.plot(window_index, benchmark_nav, label="^GSPC (S&P 500)", color="tab:blue", linewidth=1.5)
    ax.plot(window_index, q_result["nav"], label="Strategy (top-2, inv-vol)", color="tab:red", linewidth=1.4)
    ax.plot(window_index, q_targeted["nav"], label="Strategy + 20% EWMA vol target", color="tab:green", linewidth=1.4)
    ax.plot(window_index, q_mmth_result["nav"], label="Strategy + MMTH filter", color="tab:orange", linewidth=1.8)
    ax.plot(window_index, q_mmth_targeted["nav"], label="Strategy + MMTH + 20% EWMA vol target",
            color="tab:purple", linewidth=2.0)
    ax.plot([], [], color="grey", linewidth=0.8, alpha=0.3, label=f"{len(UNIVERSE_NAMES)} universe ETFs (buy & hold)")
    ax.set_title(f"US Sector+Macro Rotation vs S&P 500 and ETFs (quarterly rebalance, {q_result['inception']:%Y-%m} to {nav.index[-1]:%Y-%m})")
    ax.set_ylabel("NAV (normalised to 1.0 at start)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIGURE_QUARTERLY, dpi=150)
    plt.close(fig)
    print(f"\nSaved outputs to {OUTPUT_DIR}/ (plots: {OUTPUT_FIGURE}, {OUTPUT_FIGURE_QUARTERLY})")


if __name__ == "__main__":
    main()
