"""
MPF allocation analysis.

This script is the standalone, ordered program for the analysis:

1. Environment bootstrap and imports (stdlib, third-party, project modules).
2. Constants and type aliases (risk-free rate, trading days, look-backs).
3. Function definitions (metrics, alignment, proxies, plots, splicing,
   correlation stability, HRP optimization, walk-forward backtest, sensitivity).
4. "main()" execution (load data, build proxies, run analysis, print results).

Legacy helpers from "helper_functions" are replaced by the refactored OOP layer:

- "get_df()" -> "core.data.factory.build_price_provider()" provider chain
  (DiskCache -> RateLimiter -> YFinanceProvider).
- "modify_current_date()" -> "core.data.calendar.MarketClock".

Run from the repository root (or anywhere — the script resolves the root itself):

    ~/.venv/jupyter/bin/python Program/mpf/mpf_analysis.py
"""

# ==============================================================================
# 0. ENVIRONMENT BOOTSTRAP
# ==============================================================================
import os
import sys
from pathlib import Path

# Resolve the repository root from this file's location: Program/mpf/mpf_analysis.py -> repo root.
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
for p in (str(ROOT), str(ROOT / "Program")):
    if p not in sys.path:
        sys.path.insert(0, p)

# ==============================================================================
# 1. IMPORTS
# ==============================================================================
# --- Stdlib ---
import calendar
import pickle
import re
from collections.abc import Sequence
from typing import Any, Literal

# --- Third-party ---
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from tqdm import tqdm

# --- Project modules (refactored OOP data layer) ---
from core.data.calendar import MarketClock
from core.data.factory import build_price_provider
from core.data.provider import PriceProvider

# ==============================================================================
# 2. CONSTANTS, PARAMETERS & TYPE ALIASES
# ==============================================================================
RISK_FREE_RATE: float = 0.03  # Annualized risk-free rate (3.0%)
TRADING_DAYS: int = 252       # Approximate trading days per year
PERIOD_5Y: int = TRADING_DAYS * 5

# Earliest requested history date passed to the provider. The current
# provider configuration applies a rolling 40-year lookback ending at "end".
PRICE_HISTORY_START: str = "1986-01-01"
VALUATION_DATE: str = "2026-12-16"

CAGR_PERIODS: dict[str, int] = {
    "1 Year CAGR (%)": TRADING_DAYS * 1,
    "3 Year CAGR (%)": TRADING_DAYS * 3,
    "5 Year CAGR (%)": TRADING_DAYS * 5,
    "10 Year CAGR (%)": TRADING_DAYS * 10,
    "20 Year CAGR (%)": TRADING_DAYS * 20,
}

_WINDOW_5Y_COLS: tuple[str, ...] = (
    "5 Year Annual Volatility (%)",
    "5 Year Sharpe",
    "5 Year Sortino",
    "5 Year MDD (%)",
    "5 Year Calmar",
    "5 Year Peak Date",
    "5 Year Recovery Date",
    "5 Year Recovery Period (days)",
)

DEFAULT_STABILITY_LOOKBACKS: dict[str, int | None] = {
    "3 Years": 3,
    "5 Years": 5,
    "10 Years": 10,
    "Max Overlap": None,
}

DEFAULT_LAMBDAS: tuple[float, ...] = tuple(np.round(np.arange(0.0, 2.1, 0.1), 2))
DEFAULT_REBALANCE_MONTHS: tuple[int, ...] = (1, 4, 7, 10)  # Jan, Apr, Jul, Oct

# Markdown fund-file parsing patterns
_FUND_BLOCK_SPLIT = re.compile(r"(?=^###\s+)", re.MULTILINE)
_FIELD_PATTERNS = {
    "name": re.compile(r"^###\s+([^\n\r]+)"),
    "isin": re.compile(r"ISIN:\s*([A-Z0-9]+)"),
    "type": re.compile(r"Type:\s*([^\n\r]+)"),
    "fer": re.compile(r"FER:\s*(\d+(?:\.\d+)?)%?"),
    "notes": re.compile(r"(?:Notes|Comment):\s*([^\n\r]+)"),
}

# Type aliases
AssetInput = pd.DataFrame | dict[str, Any]
ReturnMode = Literal["daily", "2day_smoothed", "weekly"]
CorrMethod = Literal["pearson", "spearman", "kendall"]
LinkageMethod = Literal["ward", "single", "complete", "average"]
StrategyType = Literal["hrp", "equal_weight"]
TiltMetric = Literal["vol_adj_momentum", "sortino_252"]


# ==============================================================================
# 3. FUND METADATA PARSING
# ==============================================================================
def parse_markdown_funds(file_path: str | Path) -> dict[str, dict[str, Any]]:
    """
    Parse fund metadata entries from a Markdown file structured by "###" headings.

    Each fund block must contain a "### <Fund Name>" header and an "ISIN:" field;
    blocks missing either are skipped.

    Args:
    - file_path: Path to the Markdown file containing fund definitions.

    Returns:
    - Mapping of fund names to metadata dicts with keys "isin", "type",
      "fer" (float or "None"), and "notes".
    """
    content = Path(file_path).read_text(encoding="utf-8")
    funds: dict[str, dict[str, Any]] = {}

    for block in _FUND_BLOCK_SPLIT.split(content):
        block = block.strip()
        if not block.startswith("###"):
            continue

        name_match = _FIELD_PATTERNS["name"].search(block)
        isin_match = _FIELD_PATTERNS["isin"].search(block)
        if not name_match or not isin_match:
            continue

        type_match = _FIELD_PATTERNS["type"].search(block)
        fer_match = _FIELD_PATTERNS["fer"].search(block)
        notes_match = _FIELD_PATTERNS["notes"].search(block)

        name = name_match.group(1).strip()
        funds[name] = {
            "isin": isin_match.group(1).strip(),
            "type": type_match.group(1).strip() if type_match else "N/A",
            "fer": float(fer_match.group(1)) if fer_match else None,
            "notes": notes_match.group(1).strip() if notes_match else "",
        }

    return funds


# ==============================================================================
# 4. FINANCIAL METRIC FUNCTIONS
# ==============================================================================
def calc_cagr(start_px: float, end_px: float, n_days: int) -> float:
    """
    Calculate Compound Annual Growth Rate (CAGR) in percent.

    Returns "np.nan" if prices or "n_days" are non-positive.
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
    if len(daily_rets) < TRADING_DAYS or prices.iloc[-TRADING_DAYS] == 0:
        return np.nan
    ret_252_21 = (prices.iloc[-21] / prices.iloc[-TRADING_DAYS]) - 1
    vol_252 = daily_rets.tail(252).std()
    if vol_252 == 0 or np.isnan(vol_252):
        return np.nan
    return ret_252_21 / vol_252


# ==============================================================================
# 5. SINGLE-ASSET METRICS COMPUTER
# ==============================================================================
def _compute_window_risk_metrics(daily_rets: pd.Series, drawdowns: pd.Series, prefix: str) -> dict[str, float]:
    """Compute annualized volatility, Sharpe, Sortino, MDD, and Calmar for a window."""
    mdd_pct = drawdowns.min() * 100
    return {
        f"{prefix} Annual Volatility (%)": daily_rets.std() * np.sqrt(TRADING_DAYS) * 100,
        f"{prefix} Sharpe": calc_sharpe(daily_rets),
        f"{prefix} Sortino": calc_sortino(daily_rets),
        f"{prefix} MDD (%)": mdd_pct,
        f"{prefix} Calmar": calc_calmar(daily_rets, mdd_pct),
    }


def _compute_single_asset_metrics(df: pd.DataFrame | None, identifier: str = "N/A",
                                  asset_type: str = "N/A", price_col: str = "Adj Close") -> dict[str, Any]:
    """
    Compute look-back CAGRs, full-history risk metrics, and 5Y drawdown recovery.

    Args:
    - df: OHLCV DataFrame with a sorted DatetimeIndex.
    - identifier: Ticker, ISIN, or display identifier for the asset.
    - asset_type: Asset category label (e.g., ""MPF Fund"", ""Index / ETF"").
    - price_col: Preferred price column; falls back to ""Close"" if missing.

    Returns:
    - Dictionary of performance metrics, or an empty dict if "df" has fewer
      than 2 valid observations.
    """
    if df is None or df.empty or len(df) < 2:
        return {}

    col = next((c for c in (price_col, "Close") if c in df.columns), None)
    if col is None:
        return {}

    prices = df[col]
    pct_change = prices.pct_change()
    daily_rets = pct_change.dropna()
    cum_ret = (1 + pct_change.fillna(0)).cumprod()
    peak = cum_ret.cummax()
    drawdowns = (cum_ret - peak) / peak

    row: dict[str, Any] = {
        "Identifier": identifier,
        "Type": asset_type,
        "Inception Date": df.index[0].date(),
        "Vol-Adj Momentum": calc_vol_adj_momentum(prices, daily_rets),
    }

    # Standard look-back CAGRs
    for label, n_days in CAGR_PERIODS.items():
        row[label] = calc_cagr(prices.iloc[-n_days], prices.iloc[-1], n_days) if len(df) >= n_days else np.nan

    # Full-history metrics
    row["Max Period CAGR (%)"] = calc_cagr(prices.iloc[0], prices.iloc[-1], len(df))
    row.update(_compute_window_risk_metrics(daily_rets, drawdowns, prefix="Max Period"))

    # 5-year window metrics and drawdown recovery analysis
    if len(df) >= PERIOD_5Y:
        daily_rets_5y = daily_rets.iloc[-PERIOD_5Y:]
        drawdowns_5y = drawdowns.iloc[-PERIOD_5Y:]
        row.update(_compute_window_risk_metrics(daily_rets_5y, drawdowns_5y, prefix="5 Year"))

        # Locate the last peak at or before the 5-year trough, then first recovery date
        mdd_date_5y = drawdowns_5y.idxmin()
        peak_date_5y = df.index[(df.index <= mdd_date_5y) & (cum_ret == peak)][-1]
        row["5 Year Peak Date"] = peak_date_5y.date()

        rec_dates = df.index[(df.index > mdd_date_5y) & (cum_ret >= cum_ret.loc[peak_date_5y])]
        if len(rec_dates) > 0:
            rec_date_5y = rec_dates[0]
            row["5 Year Recovery Date"] = rec_date_5y.date()
            row["5 Year Recovery Period (days)"] = (rec_date_5y - peak_date_5y).days
        else:
            row["5 Year Recovery Date"] = np.nan
            row["5 Year Recovery Period (days)"] = np.nan
    else:
        for col_name in _WINDOW_5Y_COLS:
            row[col_name] = np.nan

    return row


# ==============================================================================
# 6. UNIFIED DATA GENERATOR
# ==============================================================================
def generate_performance_metrics(assets: dict[str, AssetInput], price_col: str = "Adj Close") -> pd.DataFrame:
    """
    Generate a performance summary table across MPF funds, ETFs, and benchmarks.

    Args:
    - assets: Mapping of display names (e.g., ""S&P 500"") to either a raw
      OHLCV DataFrame or a metadata dict containing ""price_data"" and
      optional ""isin""/""symbol""/""ticker"" and ""type"" keys.
    - price_col: Preferred price column; falls back to ""Close"" if missing.

    Returns:
    - Summary DataFrame indexed by asset display name.
    """
    records: dict[str, dict[str, Any]] = {}

    for name, asset_data in tqdm(assets.items(), desc="Computing Metrics"):
        if isinstance(asset_data, pd.DataFrame):
            df, identifier, asset_type = asset_data, name, "Index / ETF"
        elif isinstance(asset_data, dict):
            df = asset_data.get("price_data")
            identifier = (asset_data.get("isin")
                          or asset_data.get("symbol")
                          or asset_data.get("ticker")
                          or "N/A")
            asset_type = asset_data.get("type") or asset_data.get("asset_type") or "MPF Fund"
        else:
            print(f"Skipping {name}: unsupported data format ({type(asset_data).__name__}).")
            continue

        metrics = _compute_single_asset_metrics(
            df=df,
            identifier=identifier,
            asset_type=asset_type,
            price_col=price_col
        )
        if metrics:
            records[name] = metrics

    return pd.DataFrame.from_dict(records, orient="index")


# ==============================================================================
# 7. PRICE SERIES EXTRACTION & ALIGNED RETURNS
# ==============================================================================
def _extract_clean_price_series(df: pd.DataFrame, price_col: str = "Adj Close") -> pd.Series:
    """
    Extract a sorted, deduplicated, tz-naive daily price Series.

    Falls back to ""Close"" if "price_col" is absent. Raises "ValueError"
    if neither column exists.
    """
    col = next((c for c in (price_col, "Close") if c in df.columns), None)
    if col is None:
        raise ValueError(f"Neither {price_col!r} nor 'Close' found in DataFrame.")

    # Handle duplicate column labels by selecting the first match
    raw = df[col].iloc[:, 0] if isinstance(df[col], pd.DataFrame) else df[col]
    s = pd.to_numeric(raw, errors="coerce").dropna()

    # Strip timezone and time-of-day so asynchronous markets align on local calendar dates
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s = s.sort_index()
    return s[~s.index.duplicated(keep="last")]


def _get_aligned_returns(dfs_dict: dict[str, pd.DataFrame], price_col: str = "Adj Close",
                         return_mode: ReturnMode = "2day_smoothed", ffill_limit: int = 5,
                         strict: bool = False) -> pd.DataFrame:
    """
    Build an aligned return matrix across asynchronous markets.

    Args:
    - dfs_dict: Mapping of asset names to OHLCV DataFrames with a DatetimeIndex.
    - price_col: Preferred price column; falls back to ""Close"" if missing.
    - return_mode: Return horizon:
      - ""daily"": 1-day percentage returns.
      - ""2day_smoothed"": Overlapping 2-day returns to dampen timezone lead-lag.
      - ""weekly"": Friday-to-Friday returns to absorb lead-lag and mid-week holidays.
    - ffill_limit: Max consecutive missing days to forward-fill across market holidays.
    - strict: If "True", raise on DataFrames missing price columns; if "False", skip them.

    Returns:
    - DataFrame of aligned percentage returns with "+/-inf" replaced by "NaN".
    """
    series_map: dict[str, pd.Series] = {}

    for name, df in dfs_dict.items():
        if df is None or df.empty:
            continue
        try:
            s = _extract_clean_price_series(df, price_col=price_col)
        except ValueError:
            if strict:
                raise
            continue
        if not s.empty:
            series_map[name] = s

    if not series_map:
        raise ValueError("No valid price series found in dfs_dict.")

    prices = pd.DataFrame(series_map).sort_index()

    if return_mode in ("daily", "2day_smoothed"):
        periods = 1 if return_mode == "daily" else 2
        # Bounded ffill bridges short market holidays without creating long flat stretches
        rets = prices.ffill(limit=ffill_limit).pct_change(periods=periods, fill_method=None)
    elif return_mode == "weekly":
        rets = prices.resample("W-FRI").last().ffill(limit=1).pct_change(fill_method=None)
    else:
        raise ValueError(f"Invalid return_mode: {return_mode!r}. Expected 'daily', '2day_smoothed', or 'weekly'.")

    # Guard against zero-price artifacts producing +/-inf returns
    return rets.replace([np.inf, -np.inf], np.nan)


def calc_corr_matrix(dfs_dict: dict[str, pd.DataFrame], price_col: str = "Adj Close",
                     return_mode: ReturnMode = "2day_smoothed", method: CorrMethod = "pearson",
                     min_periods: int = 30, ffill_limit: int = 5) -> pd.DataFrame:
    """
    Compute a pairwise return correlation matrix across asynchronous markets.

    Args:
    - dfs_dict: Mapping of asset names to OHLCV DataFrames with a DatetimeIndex.
    - price_col: Preferred price column; falls back to ""Close"" if missing.
    - return_mode: Return horizon (""daily"", ""2day_smoothed"", or ""weekly"").
    - method: Correlation method passed to "DataFrame.corr".
    - min_periods: Minimum overlapping return observations per pair, in units of
      "return_mode" (e.g., 30 weeks when "return_mode="weekly"").
    - ffill_limit: Max consecutive missing days to forward-fill across holidays.

    Returns:
    - Symmetric pairwise correlation DataFrame indexed and columned by asset name.
    """
    rets = _get_aligned_returns(
        dfs_dict=dfs_dict,
        price_col=price_col,
        return_mode=return_mode,
        ffill_limit=ffill_limit,
    )
    return rets.corr(method=method, min_periods=min_periods)


# ==============================================================================
# 8. SYNTHETIC PROXY BUILDER
# ==============================================================================
def build_synthetic_proxy(weights_dict: dict[str, float], current_date: str,
                          price_provider: PriceProvider,
                          price_col: str = "Adj Close") -> pd.DataFrame:
    """
    Build a daily-rebalanced synthetic proxy from a weighted basket of tickers.

    Aligns constituent price histories on common trading dates, normalizes weights
    to sum to 1.0, and compounds weighted daily returns from a base of "100.0".

    Args:
    - weights_dict: Mapping of ticker symbols to target portfolio weights.
    - current_date: End date string passed through to the price provider.
    - price_provider: Refactored price-provider chain; replaces legacy "get_df".
    - price_col: Preferred price column; falls back to ""Close"" if missing.

    Returns:
    - Single-column DataFrame named "price_col" indexed by common trading dates.

    Raises:
    - ValueError: If "weights_dict" is empty, weights sum to zero, or fewer
      than 2 overlapping trading dates exist across constituents.
    """
    if not weights_dict:
        raise ValueError("weights_dict cannot be empty.")

    total_weight = sum(weights_dict.values())
    if np.isclose(total_weight, 0.0):
        raise ValueError("Sum of weights cannot be zero.")

    weights = pd.Series(
        {ticker: w / total_weight for ticker, w in weights_dict.items()},
        dtype=float,
    )

    price_map: dict[str, pd.Series] = {}
    for ticker in weights.index:
        df = price_provider.get_prices(ticker, start=PRICE_HISTORY_START, end=current_date)
        if df is None or df.empty:
            raise ValueError(f"No price history returned for ticker {ticker!r}.")
        price_map[ticker] = _extract_clean_price_series(df, price_col=price_col)

    # Align on strictly common trading dates so daily rebalancing has all legs
    prices = pd.DataFrame(price_map).sort_index().dropna()
    if len(prices) < 2:
        raise ValueError("Not enough overlapping price history to build proxy.")

    daily_rets = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    daily_rets.iloc[0] = 0.0

    # Compound daily-rebalanced weighted returns from base 100.0
    portfolio_rets = daily_rets.dot(weights)
    synthetic_px = 100.0 * (1.0 + portfolio_rets).cumprod()
    return pd.DataFrame({price_col: synthetic_px}, index=prices.index)


# ==============================================================================
# 9. PLOTTING HELPERS
# ==============================================================================
def plot_normalized_comparison(df1: pd.DataFrame, df2: pd.DataFrame,
                               name1: str = "Fund 1", name2: str = "Fund 2",
                               price_col: str = "Adj Close",
                               figsize: tuple[float, float] = (12, 6)) -> plt.Figure:
    """
    Plot two price series normalized to 1.0 from their common start date.

    Args:
    - df1: OHLCV DataFrame for the first asset.
    - df2: OHLCV DataFrame for the second asset.
    - name1: Display label for the first asset.
    - name2: Display label for the second asset.
    - price_col: Preferred price column; falls back to ""Close"" if missing.
    - figsize: Matplotlib figure dimensions "(width, height)" in inches.

    Returns:
    - Matplotlib "Figure" containing the normalized growth chart.

    Raises:
    - ValueError: If the two datasets have no overlapping date range.
    """
    s1 = _extract_clean_price_series(df1, price_col=price_col).rename(name1)
    s2 = _extract_clean_price_series(df2, price_col=price_col).rename(name2)

    start_date = max(s1.index.min(), s2.index.min())
    end_date = min(s1.index.max(), s2.index.max())
    if start_date > end_date:
        raise ValueError("No overlapping trading dates found between datasets.")

    # Forward-fill bridges asynchronous market holidays within the common window
    combined = pd.concat([s1.loc[start_date:end_date], s2.loc[start_date:end_date]], axis=1, sort=True).ffill().dropna()

    if combined.empty:
        raise ValueError("No overlapping trading dates found between datasets.")

    norm = combined / combined.iloc[0]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(norm.index, norm[name1], label=f"{name1} (Base 1.0)", linewidth=2)
    ax.plot(norm.index, norm[name2], label=f"{name2} (Base 1.0)", linewidth=2, linestyle="--")

    plot_start = norm.index[0].strftime("%Y-%m-%d")
    plot_end = norm.index[-1].strftime("%Y-%m-%d")
    ax.set_title(
        f"Cumulative Growth Comparison: {name1} vs {name2}\n(From {plot_start} to {plot_end})",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_ylabel("Normalized Growth (Base = 1.0)", fontsize=11)
    ax.set_xlabel("Date", fontsize=11)
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.7)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    return fig


def plot_corr_matrix(corr_matrix: pd.DataFrame, title: str = "Daily Returns Correlation Matrix",
                     figsize: tuple[float, float] = (10, 6), cmap: str = "vlag") -> plt.Figure:
    """
    Render a pairwise correlation matrix as an annotated heatmap.

    Args:
    - corr_matrix: Square correlation DataFrame (e.g., from "calc_correlation_matrix").
    - title: Chart title displayed above the heatmap.
    - figsize: Matplotlib figure dimensions "(width, height)" in inches.
    - cmap: Diverging Matplotlib/Seaborn colormap name.

    Returns:
    - Matplotlib "Figure" containing the correlation heatmap.
    """
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap=cmap,
                vmin=-1.0, vmax=1.0, center=0.0, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"}, ax=ax)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=15)
    ax.tick_params(axis="x", labelrotation=45)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    ax.tick_params(axis="y", labelrotation=0)

    fig.tight_layout()
    return fig


# ==============================================================================
# 10. PRE-INCEPTION PROXY SPLICE
# ==============================================================================
def splice_fund_with_proxy(fund_df: pd.DataFrame, proxy_df: pd.DataFrame,
                           fer_pct: float | None = 0.0, price_col: str = "Adj Close") -> pd.DataFrame:
    """
    Backfill a fund's pre-inception history using a fee-adjusted market proxy.

    Scales the fee-adjusted proxy curve so its value on the fund's inception date
    matches the fund's initial price, avoiding artificial price jumps at the splice.

    Args:
    - fund_df: Real fund OHLCV DataFrame.
    - proxy_df: Market proxy OHLCV DataFrame used for pre-inception backfilling.
    - fer_pct: Annual Fund Expense Ratio in percent (e.g., "0.79" for 0.79%).
      Treated as "0.0" when "None".
    - price_col: Preferred price column; falls back to ""Close"" if missing.

    Returns:
    - DataFrame with columns "["Adj Close", "Close", "Is_Simulated"]" ready
      for "calc_correlation_matrix" and "generate_performance_metrics".

    Raises:
    - ValueError: If "fund_df" contains no valid numeric price observations.
    """
    fund_s = _extract_clean_price_series(fund_df, price_col=price_col)
    if fund_s.empty:
        raise ValueError("fund_df contains no valid price observations.")

    proxy_s = _extract_clean_price_series(proxy_df, price_col=price_col)
    splice_date = fund_s.index[0]

    # Return real fund history as-is if proxy has no usable pre-inception segment
    proxy_pre = proxy_s.loc[:splice_date]
    if len(proxy_pre) < 2 or proxy_pre.index[0] >= splice_date:
        return pd.DataFrame({"Adj Close": fund_s, "Close": fund_s, "Is_Simulated": False})

    # Apply daily linear fee drag to proxy returns and compound from base 1.0
    daily_fee_drag = ((fer_pct or 0.0) / 100.0) / TRADING_DAYS
    adj_rets = proxy_pre.pct_change(fill_method=None).dropna() - daily_fee_drag

    # Build synthetic curve starting from 1.0 on the earliest proxy date
    init_pt = pd.Series([1.0], index=[proxy_pre.index[0]])
    synth_curve = pd.concat([init_pt, (1.0 + adj_rets).cumprod()])

    # Anchor synthetic curve to fund's inception price, keeping strictly earlier dates
    scale_factor = fund_s.iloc[0] / synth_curve.iloc[-1]
    synth_pre = (synth_curve * scale_factor).loc[lambda s: s.index < splice_date]

    combined_s = pd.concat([synth_pre, fund_s])
    is_sim = pd.Series([True] * len(synth_pre) + [False] * len(fund_s), index=combined_s.index,)

    return pd.DataFrame({"Adj Close": combined_s, "Close": combined_s, "Is_Simulated": is_sim})


# ==============================================================================
# 11. CORRELATION STABILITY ACROSS LOOKBACKS
# ==============================================================================
def slice_dfs_by_lookback(dfs_dict: dict[str, pd.DataFrame], lookback_years: int | None = None,
                          price_col: str = "Adj Close") -> dict[str, pd.DataFrame]:
    """
    Slice every DataFrame in "dfs_dict" to a common lookback window.

    Args:
    - dfs_dict: Mapping of asset names to OHLCV DataFrames with a DatetimeIndex.
    - lookback_years: Window length in years ending at the latest common date.
      If "None", slices to the maximum common overlapping period.
    - price_col: Preferred price column; falls back to ""Close"" if missing.

    Returns:
    - Mapping of asset names to cleaned, date-sliced DataFrames with columns
      "price_col" and ""Close"".

    Raises:
    - ValueError: If "dfs_dict" has no valid series, assets do not overlap,
      or "lookback_years" is non-positive.
    """
    if lookback_years is not None and lookback_years <= 0:
        raise ValueError(f"lookback_years must be positive, got {lookback_years!r}.")

    cleaned: dict[str, pd.DataFrame] = {}
    for name, df in dfs_dict.items():
        if df is None or df.empty:
            continue
        s = _extract_clean_price_series(df, price_col=price_col)
        if not s.empty:
            cleaned[name] = pd.DataFrame({price_col: s, "Close": s})

    if not cleaned:
        raise ValueError("No valid price series found in dfs_dict.")

    common_start = max(df.index.min() for df in cleaned.values())
    common_end = min(df.index.max() for df in cleaned.values())
    if common_start > common_end:
        raise ValueError("No overlapping trading dates found across datasets.")

    if lookback_years is None:
        start_cutoff = common_start
    else:
        start_cutoff = common_end - pd.DateOffset(years=lookback_years)
        if start_cutoff < common_start:
            print(f"Warning: {lookback_years}Y lookback ({start_cutoff.date()}) predates "
                  f"common start ({common_start.date()}). Overlap bounded by {common_start.date()}.")

    return {name: df.loc[(df.index >= start_cutoff) & (df.index <= common_end)] for name, df in cleaned.items()}


def analyze_corr_stability(dfs_dict: dict[str, pd.DataFrame], lookbacks: dict[str, int | None] | None = None,
                           price_col: str = "Adj Close", return_mode: ReturnMode = "2day_smoothed",
                           method: CorrMethod = "pearson") -> dict[str, pd.DataFrame]:
    """
    Compute, plot, and compare correlation matrices across multiple lookbacks.

    Renders side-by-side heatmaps for each lookback window and prints quantitative
    drift metrics (Frobenius distance, mean absolute shift, and max pairwise shift)
    relative to "Max Overlap" when present.

    Args:
    - dfs_dict: Mapping of asset names to OHLCV DataFrames with a DatetimeIndex.
    - lookbacks: Mapping of window labels to lookback lengths in years ("None"
      for maximum overlap). Defaults to "DEFAULT_STABILITY_LOOKBACKS".
    - price_col: Preferred price column; falls back to ""Close"" if missing.
    - return_mode: Return horizon (""daily"", ""2day_smoothed"", or ""weekly"").
    - method: Correlation method passed to "calc_correlation_matrix".

    Returns:
    - Mapping of lookback labels to their corresponding correlation DataFrames.
    """
    windows = lookbacks if lookbacks is not None else DEFAULT_STABILITY_LOOKBACKS

    corr_matrices: dict[str, pd.DataFrame] = {}
    for label, yrs in windows.items():
        sliced = slice_dfs_by_lookback(dfs_dict, lookback_years=yrs, price_col=price_col)
        corr_matrices[label] = calc_corr_matrix(
            sliced,
            price_col=price_col,
            return_mode=return_mode,
            method=method
        )

    # Render side-by-side correlation heatmaps
    n = len(corr_matrices)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 6 * rows))
    axes_flat = np.atleast_1d(axes).flatten()

    for ax, (label, corr) in zip(axes_flat, corr_matrices.items()):
        sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", cmap="vlag",
                    vmin=-1.0, vmax=1.0, center=0.0, square=True,
                    linewidths=0.5, cbar=False)
        ax.set_title(f"Correlation ({label}, {return_mode})", fontsize=13, fontweight="bold")
        ax.tick_params(axis="x", labelrotation=35)
        for tick in ax.get_xticklabels():
            tick.set_horizontalalignment("right")
        ax.tick_params(axis="y", labelrotation=0)

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.tight_layout()
    plt.show()

    # Print quantitative drift metrics relative to Max Overlap
    if "Max Overlap" in corr_matrices:
        base = corr_matrices["Max Overlap"]
        off_diag_mask = ~np.eye(len(base), dtype=bool)

        print(f"\nCorrelation Stability Summary (vs. Max Overlap, mode={return_mode}):")
        print("-" * 70)
        for label, corr in corr_matrices.items():
            if label == "Max Overlap":
                continue
            diff = (corr - base).to_numpy(dtype=float)
            off_diag = diff[off_diag_mask]
            valid = off_diag[~np.isnan(off_diag)]

            if valid.size == 0:
                print(f"{label:<12} | Insufficient overlapping pairs to compare.")
                continue

            frob_norm = np.linalg.norm(np.nan_to_num(diff, nan=0.0), ord="fro")
            mad = np.mean(np.abs(valid))
            max_shift = np.max(np.abs(valid))
            nan_note = " (some NaN pairs)" if valid.size < off_diag.size else ""
            print(f"{label:<12} | Frobenius Dist: {frob_norm:.4f} | "
                  f"Mean Abs Shift: {mad:.4f} | Max Pairwise Shift: {max_shift:.4f}{nan_note}")
        print("-" * 70)

    return corr_matrices, fig


# ==============================================================================
# 12. HRP PORTFOLIO OPTIMIZATION
# ==============================================================================
def _get_cluster_var(cov: pd.DataFrame, cluster_items: list[str]) -> float:
    """Compute the inverse-variance portfolio (IVP) variance for a cluster."""
    sub_cov = cov.loc[cluster_items, cluster_items].to_numpy(dtype=float)
    inv_diag = 1.0 / np.diag(sub_cov)
    ivp_w = inv_diag / np.sum(inv_diag)
    return float(ivp_w @ sub_cov @ ivp_w)


def compute_tilted_hrp_weights(prices_window: pd.DataFrame, lam: float = 0.0,
                               tilt_metric: TiltMetric = "vol_adj_momentum",
                               return_mode: ReturnMode = "2day_smoothed",
                               corr_method: CorrMethod = "pearson",
                               linkage_method: LinkageMethod = "ward",
                               min_periods: int = 30, ffill_limit: int = 5,
                               z_clip: float = np.inf) -> pd.Series:
    """
    Compute standard HRP ("lam=0") or exponentially momentum-tilted HRP weights.

    Args:
    - prices_window: Aligned historical prices ending on the rebalance date.
    - lam: Momentum tilt strength (">= 0"). "0.0" returns pure HRP weights.
    - return_mode: Return horizon passed to "_get_aligned_returns".
    - corr_method: Correlation method for hierarchical distance calculation.
    - linkage_method: Scipy linkage method (""ward"" or ""single"").
    - min_periods: Minimum overlapping return observations per pair.
    - ffill_limit: Max consecutive missing days to forward-fill across holidays.
    - z_clip: Winsorization bound for cross-sectional momentum z-scores.

    Returns:
    - Portfolio weights Series indexed by "prices_window.columns", summing to 1.0.
    """
    if prices_window.shape[1] == 0:
        raise ValueError("prices_window must contain at least one asset column.")
    if prices_window.shape[1] == 1:
        return pd.Series(1.0, index=prices_window.columns)

    # Compute aligned returns once via shared helper, then derive corr and cov
    dfs_dict = {
        col: prices_window[[col]].rename(columns={col: "Adj Close"})
        for col in prices_window.columns
    }
    rets = _get_aligned_returns(
        dfs_dict=dfs_dict,
        price_col="Adj Close",
        return_mode=return_mode,
        ffill_limit=ffill_limit,
    )
    corr = rets.corr(method=corr_method, min_periods=min_periods)
    if corr.isna().any().any():
        raise ValueError("Correlation matrix contains NaNs; insufficient overlap in prices_window.")
    cov = rets.dropna().cov()

    # 1. Hierarchical tree clustering on correlation distance
    dist_mat = np.sqrt(np.clip(0.5 * (1.0 - corr.to_numpy(dtype=float)), 0.0, 1.0))
    dist_mat = 0.5 * (dist_mat + dist_mat.T)
    np.fill_diagonal(dist_mat, 0.0)
    link = linkage(squareform(dist_mat, checks=True), method=linkage_method)

    # 2. Quasi-diagonalization and recursive bisection
    sorted_names = corr.index[leaves_list(link)].tolist()
    w_hrp = pd.Series(1.0, index=sorted_names)
    clusters = [sorted_names]

    while clusters:
        next_clusters: list[list[str]] = []
        for cluster in clusters:
            if len(cluster) > 1:
                mid = len(cluster) // 2
                left, right = cluster[:mid], cluster[mid:]
                v_l = _get_cluster_var(cov, left)
                v_r = _get_cluster_var(cov, right)
                alpha = 0.5 if (v_l + v_r) == 0.0 else 1.0 - v_l / (v_l + v_r)
                w_hrp[left] *= alpha
                w_hrp[right] *= 1.0 - alpha
                next_clusters.extend([left, right])
        clusters = next_clusters

    w_hrp = w_hrp.reindex(prices_window.columns)
    if lam == 0.0:
        return w_hrp

    # 3. Post-HRP exponential tilt
    daily_rets = prices_window.pct_change(fill_method=None).dropna()
    if len(daily_rets) < 252:
        return w_hrp

    if tilt_metric == "vol_adj_momentum":
        signal = pd.Series({
            col: calc_vol_adj_momentum(prices_window[col], daily_rets[col])
            for col in prices_window.columns
        })
    elif tilt_metric == "sortino_252":
        rets_252 = daily_rets.tail(252)
        signal = pd.Series({
            col: calc_sortino(rets_252[col])
            for col in prices_window.columns
        })
    else:
        raise ValueError(f"Invalid tilt_metric: {tilt_metric!r}")

    signal = signal.replace([np.inf, -np.inf], np.nan)
    std = signal.std(ddof=1)
    if std == 0 or np.isnan(std):
        z_scores = pd.Series(0.0, index=signal.index)
    else:
        z_scores = ((signal - signal.mean()) / std).clip(-z_clip, z_clip).fillna(0.0)

    w_tilted = w_hrp * np.exp(lam * z_scores)
    return w_tilted / w_tilted.sum()


# ==============================================================================
# 13. WALK-FORWARD BACKTEST & SUMMARY
# ==============================================================================
def prepare_aligned_prices(dfs_dict: dict[str, pd.DataFrame], price_col: str = "Adj Close", ffill_limit: int = 5) -> pd.DataFrame:
    """
    Align all assets onto their common overlapping trading calendar.

    Args:
    - dfs_dict: Mapping of asset names to OHLCV DataFrames with a DatetimeIndex.
    - price_col: Preferred price column; falls back to ""Close"" if missing.
    - ffill_limit: Max consecutive missing days to forward-fill across holidays.

    Returns:
    - Sorted, gap-filled price DataFrame restricted to common overlapping dates.

    Raises:
    - ValueError: If "dfs_dict" has no valid series or no overlapping dates.
    """
    series_map = {
        name: _extract_clean_price_series(df, price_col=price_col)
        for name, df in dfs_dict.items()
        if df is not None and not df.empty
    }
    if not series_map:
        raise ValueError("No valid price series found in dfs_dict.")

    prices = pd.DataFrame(series_map).sort_index().ffill(limit=ffill_limit).dropna()
    if prices.empty:
        raise ValueError("No overlapping trading dates found across datasets.")
    return prices


def run_walk_forward_backtest( prices: pd.DataFrame, strategy: StrategyType = "hrp",
                              lam: float = 0.0, tilt_metric: TiltMetric = "vol_adj_momentum",
                              rebalance_month: int = 1,
                              warmup_years: int = 5, hrp_lookback_years: int | None = 5,
                              return_mode: ReturnMode = "2day_smoothed", linkage_method: LinkageMethod = "ward") -> dict[str, Any]:
    """
    Execute an out-of-sample, annually rebalanced walk-forward backtest.

    Rebalances at market close on the first trading day of "rebalance_month"
    each year after the warmup period, applying new weights from the next day.

    Args:
    - prices: Aligned price DataFrame (e.g., from "prepare_aligned_prices").
    - strategy: Allocation strategy (""hrp"" or ""equal_weight"").
    - lam: Momentum tilt strength passed to "compute_tilted_hrp_weights".
    - rebalance_month: Calendar month (1-12) for annual rebalancing.
    - warmup_years: Initial years reserved before the first rebalance.
    - hrp_lookback_years: Rolling estimation window in years, or "None" for
      an expanding window.
    - return_mode: Return horizon passed to "compute_tilted_hrp_weights".
    - linkage_method: Clustering linkage method passed to HRP.

    Returns:
    - Dict with keys ""nav"" (Series), ""weights"" (DataFrame), and
      ""avg_annual_turnover_pct"" (float).
    """
    if strategy not in ("hrp", "equal_weight"):
        raise ValueError(f"Invalid strategy: {strategy!r}. Expected 'hrp' or 'equal_weight'.")

    daily_rets = prices.pct_change(fill_method=None).dropna()
    min_start = prices.index[0] + pd.DateOffset(years=warmup_years)
    valid_dates = prices.index[prices.index >= min_start]

    # Identify the first trading day of rebalance_month in each post-warmup year
    rebalance_dates: list[pd.Timestamp] = []
    for year in sorted(valid_dates.year.unique()):
        month_dates = valid_dates[(valid_dates.year == year) & (valid_dates.month == rebalance_month)]
        if len(month_dates) > 0:
            rebalance_dates.append(month_dates[0])

    if len(rebalance_dates) < 2:
        raise ValueError("Insufficient history for walk-forward backtest after warmup.")

    def _get_target_weights(as_of_date: pd.Timestamp) -> pd.Series:
        if strategy == "equal_weight":
            return pd.Series(1.0 / len(prices.columns), index=prices.columns)
        if hrp_lookback_years is None:
            hist = prices.loc[:as_of_date]
        else:
            cutoff = as_of_date - pd.DateOffset(years=hrp_lookback_years)
            hist = prices.loc[(prices.index >= cutoff) & (prices.index <= as_of_date)]
        return compute_tilted_hrp_weights(
            hist,
            lam=lam,
            tilt_metric=tilt_metric,
            return_mode=return_mode,
            linkage_method=linkage_method,
        )

    rebalance_set = set(rebalance_dates)
    t0 = rebalance_dates[0]
    current_weights = _get_target_weights(t0)
    nav = 1.0

    nav_records: list[tuple[pd.Timestamp, float]] = [(t0, nav)]
    weight_history: list[tuple[pd.Timestamp, pd.Series]] = [(t0, current_weights.copy())]
    turnovers: list[float] = []

    for d in daily_rets.index[daily_rets.index > t0]:
        day_r = daily_rets.loc[d]
        nav *= 1.0 + float((current_weights * day_r).sum())
        nav_records.append((d, nav))

        # Drift weights by realized daily performance
        drifted = current_weights * (1.0 + day_r)
        current_weights = drifted / drifted.sum()

        # Rebalance at market close (new weights take effect on d+1)
        if d in rebalance_set:
            new_weights = _get_target_weights(d)
            turnovers.append(0.5 * float(np.abs(new_weights - current_weights).sum()))
            current_weights = new_weights
            weight_history.append((d, current_weights.copy()))

    nav_series = pd.Series(
        [v for _, v in nav_records],
        index=pd.DatetimeIndex([dt for dt, _ in nav_records]),
        name=f"{strategy}_lam_{lam}",
    )
    weights_df = pd.DataFrame(
        [w for _, w in weight_history],
        index=pd.DatetimeIndex([dt for dt, _ in weight_history]),
    )

    return {
        "nav": nav_series,
        "weights": weights_df,
        "avg_annual_turnover_pct": float(np.mean(turnovers) * 100.0) if turnovers else 0.0,
    }


def summarize_backtest(nav: pd.Series, avg_turnover_pct: float = 0.0) -> pd.Series:
    """
    Compute standard performance metrics for a simulated NAV series.

    Uses 252 trading days per year for CAGR and delegates risk-adjusted ratios to
    "calc_sharpe", "calc_sortino", and "calc_calmar".

    Args:
    - nav: Simulated portfolio Net Asset Value series with a DatetimeIndex.
    - avg_turnover_pct: Average one-way annual turnover in percent.

    Returns:
    - Series of rounded performance statistics.
    """
    if len(nav) < 2:
        raise ValueError("NAV series must contain at least 2 observations.")

    rets = nav.pct_change(fill_method=None).dropna()
    cagr = calc_cagr(nav.iloc[0], nav.iloc[-1], len(nav))
    ann_vol = rets.std() * np.sqrt(TRADING_DAYS) * 100.0
    mdd = ((nav - nav.cummax()) / nav.cummax()).min() * 100.0

    return pd.Series({"CAGR (%)": round(cagr, 2),
                      "Ann Vol (%)": round(ann_vol, 2),
                      "Sharpe": round(calc_sharpe(rets), 3),
                      "Sortino": round(calc_sortino(rets), 3),
                      "MDD (%)": round(mdd, 2),
                      "Calmar": round(calc_calmar(rets, mdd), 3),
                      "Avg Annual Turnover (%)": round(avg_turnover_pct, 2)})


# ==============================================================================
# 14. ROBUSTNESS & SENSITIVITY ANALYSIS
# ==============================================================================
def evaluate_lambda_robustness(
    selected_sim_funds: dict[str, pd.DataFrame],
    lambdas: Sequence[float] | None = None,
    tilt_metric: TiltMetric = "vol_adj_momentum",
    rebalance_months: Sequence[int] | None = None,
    price_col: str = "Adj Close",
    warmup_years: int = 5,
    hrp_lookback_years: int | None = 5,
    return_mode: ReturnMode = "2day_smoothed",
    linkage_method: LinkageMethod = "ward",
    figsize: tuple[float, float] = (10, 6),
) -> tuple[pd.DataFrame, pd.DataFrame, plt.Figure]:
    """
    Evaluate a lambda tilt grid across multiple annual rebalance schedules.

    Averages walk-forward performance across calendar schedules to reduce
    rebalance-timing luck, comparing momentum-tilted HRP against Pure HRP and
    Equal Weight baselines.

    Args:
    - selected_sim_funds: Mapping of asset names to OHLCV DataFrames.
    - lambdas: Tilt strengths to sweep. Defaults to "0.0"-"2.0" in "0.1" steps.
    - rebalance_months: Calendar months (1-12) used as annual rebalance schedules.
      Defaults to "(1, 4, 7, 10)" (Jan, Apr, Jul, Oct).
    - price_col: Preferred price column; falls back to ""Close"" if missing.
    - warmup_years: Initial years reserved before the first rebalance.
    - hrp_lookback_years: Rolling HRP estimation window in years, or "None"
      for an expanding window.
    - return_mode: Return horizon passed to "run_walk_forward_backtest".
    - linkage_method: Clustering linkage method passed to HRP.
    - figsize: Matplotlib figure dimensions "(width, height)" in inches.

    Returns:
    - Tuple of "(full_df, avg_summary, fig)" containing all per-schedule
      runs, schedule-averaged summary metrics, and the sensitivity plateau Figure.
    """
    lambda_grid = [float(x) for x in (DEFAULT_LAMBDAS if lambdas is None else lambdas)]
    months = list(DEFAULT_REBALANCE_MONTHS if rebalance_months is None else rebalance_months)

    prices = prepare_aligned_prices(selected_sim_funds, price_col=price_col)
    print(
        f"Common backtest pool: {prices.index[0].date()} to {prices.index[-1].date()} "
        f"({len(prices)} trading days)"
    )

    # 1. Multi-month robustness sweep
    all_runs: list[dict[str, Any]] = []
    for month in months:
        ew_res = run_walk_forward_backtest(
            prices,
            strategy="equal_weight",
            rebalance_month=month,
            warmup_years=warmup_years
        )
        ew_metrics = summarize_backtest(ew_res["nav"], ew_res["avg_annual_turnover_pct"])
        all_runs.append({**ew_metrics.to_dict(),
                         "Model": "Equal Weight",
                         "Lambda": np.nan, "Rebal_Month": month})

        for lam in lambda_grid:
            res = run_walk_forward_backtest(
                prices,
                strategy="hrp",
                lam=lam,
                tilt_metric=tilt_metric,
                rebalance_month=month,
                warmup_years=warmup_years,
                hrp_lookback_years=hrp_lookback_years,
                return_mode=return_mode,
                linkage_method=linkage_method
            )
            metrics = summarize_backtest(res["nav"], res["avg_annual_turnover_pct"])
            model_label = "Pure HRP" if np.isclose(lam, 0.0) else f"HRP (λ={lam:g})"
            all_runs.append({**metrics.to_dict(),
                             "Model": model_label,
                             "Lambda": lam,
                             "Rebal_Month": month})

    full_df = pd.DataFrame(all_runs)
    avg_summary = full_df.groupby("Model", sort=False).mean(numeric_only=True).drop(columns=["Rebal_Month"]).round(3)

    month_names = "/".join(calendar.month_abbr[m] for m in months)
    print(f"\n=== Walk-Forward Performance (Averaged Across {month_names} Rebalances) ===")
    print(avg_summary.to_string())

    # 2. Plot lambda sensitivity plateau (averaged across schedules)
    hrp_only = avg_summary.dropna(subset=["Lambda"]).sort_values("Lambda")

    fig, ax1 = plt.subplots(figsize=figsize)
    ax1.plot(hrp_only["Lambda"], hrp_only["Sortino"], marker="o", label="Avg Sortino", color="tab:blue", linewidth=2)
    ax1.plot(hrp_only["Lambda"], hrp_only["Sharpe"], marker="s", label="Avg Sharpe", color="tab:green", linewidth=2)
    ax1.set_xlabel(r"Tilt Strength ($\lambda$)", fontsize=11)
    ax1.set_ylabel("Risk-Adjusted Ratio", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(hrp_only["Lambda"], hrp_only["Avg Annual Turnover (%)"], marker="^", linestyle="--",
             color="tab:red", label="Avg Turnover (%)")
    ax2.set_ylabel("Avg Annual Turnover (%)", color="tab:red", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="tab:red")

    # Combine legends from both y-axes onto ax1
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", frameon=True)

    ax1.set_title(f"Method 1 Sensitivity Sweep (Averaged Across {len(months)} Annual Schedules)", fontsize=12, fontweight="bold")
    fig.tight_layout()

    return full_df, avg_summary, fig


# ==============================================================================
# 15. MAIN — ANALYSIS PIPELINE
# ==============================================================================
def main() -> None:
    # Create figures and results folders if they don't exist
    figure_folder = os.path.join("Result", "mpf", "figures")
    result_folder = os.path.join("Result", "mpf", "results")
    for folder in [figure_folder, result_folder]:
        if not os.path.exists(folder):
            os.makedirs(folder)

    # Latest fully closed trading date for the US market via the refactored MarketClock
    index_name = "^GSPC"
    current_date = MarketClock(index_name).latest_trading_date()

    # Refactored price provider chain: DiskCache -> RateLimiter -> YFinanceProvider
    price_provider = build_price_provider()

    # Extract the price data of eMPF funds (pickle cache, or fetch through the provider)
    CACHE_FILE = f"Result/mpf/funds_cache_{VALUATION_DATE}.pkl"
    funds_path = "Result/mpf/fidelity_funds.md"

    # Check if the cache file for today already exists
    if os.path.exists(CACHE_FILE):
        print(f"Loading cached fund price data from {CACHE_FILE}...")
        with open(CACHE_FILE, "rb") as f:
            funds = pickle.load(f)

    else:
        print("Cache not found or expired. Parsing markdown and fetching prices...")
        # Extract the fund information from the markdown file
        funds = parse_markdown_funds(funds_path)

        # Fetch the price data
        for fund_name, fund_info in tqdm(funds.items(), desc="Fetching price history"):
            isin = fund_info["isin"]
            try:
                df = price_provider.get_prices(isin, start=PRICE_HISTORY_START, end=VALUATION_DATE)
                fund_info["price_data"] = df
            except Exception as e:
                print(f"Error fetching data for {fund_name} (ISIN: {isin}): {e}")
                fund_info["price_data"] = None

        # Save to cache
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(funds, f)
        print(f"Successfully cached fund data to {CACHE_FILE}.")

    # Extract the price data of selected funds for further analysis
    eur_equity_df = funds["歐洲股票基金"]["price_data"]
    us_equity_df = funds["美洲股票基金"]["price_data"]
    asia_equity_df = funds["亞太股票基金"]["price_data"]
    global_equity_df = funds["環球股票基金"]["price_data"]
    core_acc_df = funds["核心累積基金"]["price_data"]

    # Get the price data of relevant indices and ETFs as proxies
    stoxx600_df = price_provider.get_prices("^STOXX", start=PRICE_HISTORY_START, end=current_date)
    exsa_df = price_provider.get_prices("EXSA.DE", start=PRICE_HISTORY_START, end=current_date)
    sp500_df = price_provider.get_prices("^GSPC", start=PRICE_HISTORY_START, end=current_date)
    spy_df = price_provider.get_prices("SPY", start=PRICE_HISTORY_START, end=current_date)
    msci_asia_df = price_provider.get_prices("AAXJ", start=PRICE_HISTORY_START, end=current_date)

    # Normalized relative performance: US equity fund vs S&P 500 / SPY
    fig = plot_normalized_comparison(us_equity_df, sp500_df, name1="US Equity Fund", name2="S&P 500")
    fig_path = os.path.join(figure_folder, "us_equity_vs_sp500.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    fig = plot_normalized_comparison(us_equity_df, spy_df, name1="US Equity Fund", name2="SPY")
    fig_path = os.path.join(figure_folder, "us_equity_vs_spy.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    fig = plot_normalized_comparison(eur_equity_df, stoxx600_df, name1="EUR Equity Fund", name2="STOXX 600")
    fig_path = os.path.join(figure_folder, "eur_equity_vs_stoxx600.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    # EUR equity fund vs STOXX 600 converted to HKD
    eurhkd_df = price_provider.get_prices("EURHKD=X", start=PRICE_HISTORY_START, end=current_date)
    fx = eurhkd_df["Adj Close"].copy()

    stoxx600_eurhkd_df = stoxx600_df.copy()
    stoxx600_eurhkd_df["Adj Close"] *= fx.reindex(stoxx600_df.index).ffill()

    fig = plot_normalized_comparison(eur_equity_df, stoxx600_eurhkd_df, name1="EUR Equity Fund", name2="STOXX 600 (HKD)")
    fig_path = os.path.join(figure_folder, "eur_equity_vs_stoxx600_eurhkd.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    fig = plot_normalized_comparison(eur_equity_df, exsa_df, name1="EUR Equity Fund", name2="EXSA")
    fig_path = os.path.join(figure_folder, "eur_equity_vs_exsa.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    exsa_eurhkd_df = exsa_df.copy()
    exsa_eurhkd_df["Adj Close"] *= fx.reindex(exsa_df.index).ffill()

    fig = plot_normalized_comparison(eur_equity_df, exsa_eurhkd_df, name1="EUR Equity Fund", name2="EXSA (HKD)")
    fig_path = os.path.join(figure_folder, "eur_equity_vs_exsa_eurhkd.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    # Asia synthetic proxy from country ETFs
    asia_weights = {
        "EWT": 0.25,  # Taiwan
        "EWY": 0.25,  # Korea
        "EWA": 0.20,  # Australia
        "INDA": 0.20  # India
    }

    # Automatically scales weights to sum to 100% and aligns inception dates
    asia_mix_df = build_synthetic_proxy(asia_weights, current_date, price_provider)

    fig = plot_normalized_comparison(asia_equity_df, msci_asia_df, name1="Asia Equity Fund", name2="MSCI Asia")
    fig_path = os.path.join(figure_folder, "asia_equity_vs_msci_asia.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    fig = plot_normalized_comparison(asia_equity_df, asia_mix_df, name1="Asia Equity Fund", name2="Asia Mix")
    fig_path = os.path.join(figure_folder, "asia_equity_vs_asia_mix.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    # Stock-bond synthetic proxy
    stock_bond_mix_weights = {
        "VT": 0.60,  # Global stocks
        "BND": 0.35,  # Global bonds
        "BIL": 0.05  # Short-term US Treasury bonds
    }

    # Automatically scales weights to sum to 100% and aligns inception dates
    stock_bond_mix_df = build_synthetic_proxy(stock_bond_mix_weights, current_date, price_provider)

    fig = plot_normalized_comparison(core_acc_df, stock_bond_mix_df, name1="Core Acc Fund", name2="Stock-Bond Mix")
    fig_path = os.path.join(figure_folder, "core_acc_vs_stock_bond_mix.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    market_proxies = {
        "STOXX Europe 600": {"price_data": stoxx600_df, "ticker": "^STOXX", "type": "Index"},
        "STOXX Europe 600 (HKD)": {"price_data": stoxx600_eurhkd_df, "ticker": "^STOXX x EURHKD=X", "type": "Index"},
        "EXSA": {"price_data": exsa_df, "ticker": "EXSA.DE", "type": "ETF"},
        "EXSA (HKD)": {"price_data": exsa_eurhkd_df, "ticker": "EXSA.DE x EURHKD=X", "type": "ETF"},
        "S&P 500": {"price_data": sp500_df, "ticker": "^GSPC", "type": "Index"},
        "SPY": {"price_data": spy_df, "ticker": "SPY", "type": "ETF"},
        "MSCI Asia": {"price_data": msci_asia_df, "ticker": "AAXJ", "type": "ETF"},
        "Asia Mix": {"price_data": asia_mix_df, "ticker": "N/A", "type": "Synthetic Proxy"},
        "Stock-Bond Mix": {"price_data": stock_bond_mix_df, "ticker": "N/A", "type": "Synthetic Proxy"}
    }
    funds = {**funds, **market_proxies}

    mpfs_data = generate_performance_metrics(funds, price_col="Adj Close")
    print(mpfs_data)

    # Save the data as a CSV file
    filename = os.path.join(result_folder, "mpfs_comparison.csv")
    mpfs_data.to_csv(filename)

    # Bundle funds and proxies into a dictionary
    assets = {
        "US Equity Fund": us_equity_df,
        # "S&P 500": sp500_df,
        "SPY": spy_df,
        "EUR Equity Fund": eur_equity_df,
        # "STOXX 600": stoxx600_df,
        # "STOXX 600 (HKD)": stoxx600_eurhkd_df,
        # "EXSA": exsa_df,
        "EXSA (HKD)": exsa_eurhkd_df,
        "Asia Equity Fund": asia_equity_df,
        "MSCI Asia": msci_asia_df,
        # "Asia Mix": asia_mix_df,
        "Global Equity Fund": global_equity_df,
        "Core Acc Fund": core_acc_df,
        "Stock-Bond Mix": stock_bond_mix_df,
    }

    # Compute correlation of daily returns
    corr_matrix = calc_corr_matrix(assets)

    # Plot the heatmap
    fig = plot_corr_matrix(corr_matrix, title="Asset & Benchmark Daily Return Correlations")
    fig_path = os.path.join(figure_folder, "asset_correlation_matrix.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    # Bundle Asia funds and proxies into a dictionary
    asia_assets = {
        "Asia Equity Fund": asia_equity_df,
        "MSCI Asia": msci_asia_df,
        "Asia Mix": asia_mix_df
    }

    # Compute correlation of weekly returns
    corr_matrix = calc_corr_matrix(asia_assets, return_mode="weekly")

    # Plot the heatmap
    fig = plot_corr_matrix(corr_matrix, title="Asia Funds & Proxies Weekly Return Correlations")
    fig_path = os.path.join(figure_folder, "asia_correlation_matrix.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    # Splice a fund with a proxy
    sim_eur_equity_df = splice_fund_with_proxy(eur_equity_df, exsa_eurhkd_df, fer_pct=funds["歐洲股票基金"]["fer"])
    sim_us_equity_df = splice_fund_with_proxy(us_equity_df, spy_df, fer_pct=funds["美洲股票基金"]["fer"])
    sim_asia_equity_df = splice_fund_with_proxy(asia_equity_df, msci_asia_df, fer_pct=funds["亞太股票基金"]["fer"])
    sim_core_acc_df = splice_fund_with_proxy(core_acc_df, stock_bond_mix_df, fer_pct=funds["核心累積基金"]["fer"])

    # Simulated MPF funds with pre-inception proxy backfill
    selected_sim_funds = {
        "EUR Equity Fund (Sim)": sim_eur_equity_df,
        "US Equity Fund (Sim)": sim_us_equity_df,
        "Asia Equity Fund (Sim)": sim_asia_equity_df,
        "Core Acc Fund (Sim)": sim_core_acc_df
    }

    # Check correlation matrix stability across 3Y, 5Y, 10Y, Max Overlap
    # Using "2day_smoothed" or "weekly" is recommended because your universe spans EU, US, and Asia timezones
    corr_dict, fig = analyze_corr_stability(selected_sim_funds, return_mode="weekly")
    fig_path = os.path.join(figure_folder, "sim_funds_corr_stability.png")
    # fig.savefig(fig_path, dpi=300, bbox_inches="tight")

    full_results, avg_table, fig = evaluate_lambda_robustness(
        selected_sim_funds,
        tilt_metric="vol_adj_momentum",
        warmup_years=5,
        hrp_lookback_years=5,
        linkage_method="ward",
    )

    chosen_lam = 0.5
    prices = prepare_aligned_prices(selected_sim_funds)

    # Compare Jan-rebalance NAV curves (strategies vs each simulated fund buy & hold)
    res_ew = run_walk_forward_backtest(prices, strategy="equal_weight", rebalance_month=1)
    res_hrp = run_walk_forward_backtest(prices, strategy="hrp", lam=0.0, rebalance_month=1)
    res_tilted = run_walk_forward_backtest(prices, tilt_metric="vol_adj_momentum", strategy="hrp", lam=chosen_lam, rebalance_month=1)

    # Buy & hold NAV of each simulated fund over the same OOS window (rebased to 1.0 at t0)
    t0_nav = res_ew["nav"].index[0]
    fund_navs = {
        name: prices.loc[prices.index >= t0_nav, name] / prices.loc[prices.index >= t0_nav, name].iloc[0]
        for name in prices.columns
    }
    fund_summary = pd.DataFrame(
        {name: summarize_backtest(nav) for name, nav in fund_navs.items()}
    ).T.drop(columns=["Avg Annual Turnover (%)"])
    print(f"\n=== Simulated funds buy & hold (same OOS period: {t0_nav.date()} to {prices.index[-1].date()}) ===")
    print(fund_summary.to_string())

    plt.figure(figsize=(12, 6))
    plt.plot(res_ew["nav"], label="Equal Weight (25% each)", linestyle=":", linewidth=1.8)
    plt.plot(res_hrp["nav"], label=r"Standard HRP ($\lambda=0.0$)", linewidth=1.8)
    plt.plot(res_tilted["nav"], label=rf"Tilted HRP ($\lambda={chosen_lam}$)", linewidth=2)
    for name, nav in fund_navs.items():
        plt.plot(nav, label=f"{name} (buy & hold)", linestyle="--", linewidth=1.1, alpha=0.55)
    plt.title("Out-of-Sample Walk-Forward Cumulative Growth (Yearly Rebalance) vs Simulated Funds", fontsize=13, fontweight="bold")
    plt.ylabel("Portfolio NAV", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=9, ncol=2)
    plt.tight_layout()
    fig_path = os.path.join(figure_folder, "walk_forward_nav.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.show()

    # Compute TODAY's recommended MPF weights (using trailing 5Y window)
    latest_window = prices.loc[prices.index >= (prices.index[-1] - pd.DateOffset(years=5))]
    w_std_now = compute_tilted_hrp_weights(latest_window, lam=0.0) * 100
    w_tilt_now = compute_tilted_hrp_weights(latest_window, tilt_metric="vol_adj_momentum", lam=chosen_lam) * 100

    print(pd.DataFrame({"Standard HRP (%)": w_std_now, f"Tilted HRP (lam={chosen_lam}) (%)": w_tilt_now}).round(2))

    # Current weights across the full lambda grid (trailing 5Y window)
    lambda_grid = np.round(np.arange(0.0, 2.1, 0.1), 2)
    lambda_weights = {
        lam: compute_tilted_hrp_weights(latest_window, tilt_metric="vol_adj_momentum", lam=lam) * 100 
        for lam in lambda_grid
    }
    print("\n=== Current weights by lambda (trailing 5Y, return_mode=2day_smoothed) ===")
    print(pd.DataFrame(lambda_weights).round(2).T.to_string())

    # Return-mode sensitivity at lambda = 0.5
    print("\n=== Current weights at lambda=0.5: return_mode comparison ===")
    return_mode_weights = {
        mode: compute_tilted_hrp_weights(latest_window, tilt_metric="vol_adj_momentum", return_mode=mode, lam=0.5) * 100 
        for mode in ("daily", "2day_smoothed", "weekly")
    }
    print(pd.DataFrame(return_mode_weights).round(2).to_string())

    # Discretise today's tilted weights to 5% multiples (largest-remainder method)
    step_pct = 5
    raw_units = w_tilt_now / step_pct
    units = np.floor(raw_units).astype(int)
    remainders = raw_units - units
    n_miss = int(round(100 / step_pct)) - int(units.sum())
    if n_miss > 0:
        extras = remainders.sort_values(ascending=False).index[:n_miss]
        units[extras] += 1
    w_tilt_discrete = units * step_pct
    print(f"\n=== Tilted HRP (lam={chosen_lam}) weights discretised to {step_pct}% multiples ===")
    print(pd.DataFrame({
        f"Tilted HRP (lam={chosen_lam}) (%)": w_tilt_now,
        f"Discretised ({step_pct}% multiples, %)": w_tilt_discrete,
    }).round(2))


if __name__ == "__main__":
    main()