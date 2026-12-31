"""
MMTH regime filter on the S&P 500, monthly rebalance.

Rule tested (as requested):
- Asset: ^GSPC (S&P 500 price index); uninvested cash earns 3% p.a.
- At the first trading day of each month, read MMTH close (TradingView INDEX:MMTH).
- If MMTH close < 50: risky exposure = 50%; otherwise risky exposure = 100%.
- Rebalance monthly; weights drift daily between rebalances.
- Fee: 0.1% per trade leg (cost = 0.1% * 2 * one-way half-L1 turnover).

Comparison baselines:
- Buy & hold ^GSPC (100% S&P 500).
- Constant 50% S&P 500 + 50% cash, monthly rebalance.
- Original MMTH filter: 0% when MMTH < 50, 100% otherwise.
- SMA200 trend filter: 100% when ^GSPC > 200-day SMA, else 0% and 50% variants.

Oversold add-on:
- MMFI = percent of stocks above their 50-day SMA (TradingView INDEX:MMFI).
- When MMFI closes below 10 (first day of each episode), buy an extra 10%
  of the portfolio at the next trading day's open, funded from cash.
- The bought amount sits in a protected sleeve and is not sold at normal
  monthly rebalances; it is sold only when MMFI > 50 at a monthly rebalance.
- Total exposure is capped at 100% (no leverage).

Outputs in "Result/sp500_regime/":
- sp500_mmth_results.csv
- sp500_mmth_threshold_grid.csv
- sp500_mmth_significance.csv
- sp500_mmth_oos.csv
- sp500_mmth_defensive_usmv_variant.csv  (defensive USMV variant)
- sp500_mmth_defensive_usmv_nav.png
- sp500_mmth_defensive_xlp_xlu_xlv_variant.csv  (equal-weight XLP/XLU/XLV basket)
- sp500_mmth_defensive_xlp_xlu_xlv_nav.png
- sp500_mmth_nav.png

Run:
    MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sp500_regime/sp500_mmth_backtest.py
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
from scipy import stats
import statsmodels.api as sm

from core.data.calendar import MarketClock
from core.data.factory import build_price_provider

import sector_rotation as sr

# ==============================================================================
# 2. CONSTANTS
# ==============================================================================
RESULT_DIR = "Result/sp500_regime"
OUTPUT_RESULTS = f"{RESULT_DIR}/sp500_mmth_results.csv"
OUTPUT_GRID = f"{RESULT_DIR}/sp500_mmth_threshold_grid.csv"
OUTPUT_SIG = f"{RESULT_DIR}/sp500_mmth_significance.csv"
OUTPUT_OOS = f"{RESULT_DIR}/sp500_mmth_oos.csv"
OUTPUT_DEFENSIVE = f"{RESULT_DIR}/sp500_mmth_defensive_usmv_variant.csv"
OUTPUT_DEFENSIVE_FIG = f"{RESULT_DIR}/sp500_mmth_defensive_usmv_nav.png"
OUTPUT_DEFENSIVE_BASKET = f"{RESULT_DIR}/sp500_mmth_defensive_xlp_xlu_xlv_variant.csv"
OUTPUT_DEFENSIVE_BASKET_FIG = f"{RESULT_DIR}/sp500_mmth_defensive_xlp_xlu_xlv_nav.png"
OUTPUT_FIG = f"{RESULT_DIR}/sp500_mmth_nav.png"

TICKER = "^GSPC"
TICKER_SPY = "SPY"
FEE_RATE = 0.001
THRESHOLD = 50.0
LOW_EXPOSURE = 0.5
HIGH_EXPOSURE = 1.0
THRESHOLD_GRID = [40.0, 45.0, 50.0, 55.0, 60.0]
BOOTSTRAP_REPS = 2000
BOOTSTRAP_BLOCK_MONTHS = 6
BOOTSTRAP_SEED = 42
OOS_SPLIT = "2015-01-01"


# ==============================================================================
# 3. BACKTEST
# ==============================================================================
def run_exposure_rule(
    prices: pd.Series,
    mmth_close: pd.Series,
    threshold: float = THRESHOLD,
    low_exposure: float = LOW_EXPOSURE,
    high_exposure: float = HIGH_EXPOSURE,
    fee_rate: float = FEE_RATE,
) -> dict:
    """Monthly-rebalanced S&P 500 strategy with MMTH-conditioned exposure."""
    prices = prices.sort_index()
    mmth_aligned = mmth_close.reindex(prices.index).ffill()
    daily_rets = prices.pct_change(fill_method=None).dropna()
    rebalance_dates = sr.get_rebalance_dates(
        prices.index, rebalance_freq="monthly", min_history_days=0
    )
    if len(rebalance_dates) < 2:
        raise ValueError("Not enough history for monthly backtest.")
    t0 = rebalance_dates[0]

    def target_exposure(d: pd.Timestamp) -> tuple[float, bool]:
        value = float(mmth_aligned.loc[d])
        return (low_exposure if value < threshold else high_exposure), value < threshold

    exposure, below = target_exposure(t0)
    risky_w = exposure
    cash_w = 1.0 - exposure
    nav_level = 1.0
    nav_records = [(t0, nav_level)]
    turnovers: list[float] = []
    exposures: list[float] = [exposure]
    below_flags: list[bool] = [below]
    switches = 0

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
        cash_factor = (1.0 + sr.DAILY_RF_RET) ** np.arange(1, len(idx) + 1)
        port_factor = risky_part + cash_w * cash_factor
        path = nav_level * port_factor
        for date, level in zip(idx, path):
            nav_records.append((date, float(level)))

        total_end = float(port_factor[-1])
        risk_drift = risky_w * float(cum.iloc[-1]) / total_end if total_end > 0 else 0.0
        cash_drift = cash_w * float(cash_factor[-1]) / total_end if total_end > 0 else 1.0
        nav_level = float(path[-1])

        if next_reb is not None:
            new_exposure, new_below = target_exposure(next_reb)
            if new_exposure != exposure:
                switches += 1
            turnover = 0.5 * (
                abs(new_exposure - risk_drift) + abs((1.0 - new_exposure) - cash_drift)
            )
            turnovers.append(turnover)
            if fee_rate > 0.0:
                nav_level *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (next_reb, nav_level)
            risky_w = new_exposure
            cash_w = 1.0 - new_exposure
            exposure = new_exposure
            exposures.append(new_exposure)
            below_flags.append(new_below)

    nav = pd.Series(
        [v for _, v in nav_records],
        index=pd.DatetimeIndex([d for d, _ in nav_records]),
    )
    avg_turnover_pct = float(np.mean(turnovers)) * 100.0 if turnovers else 0.0

    # Conditional next-month S&P return by MMTH regime (signal at rebalance date).
    below_next, above_next = [], []
    for k in range(len(rebalance_dates) - 1):
        d0, d1 = rebalance_dates[k], rebalance_dates[k + 1]
        if d0 not in prices.index or d1 not in prices.index:
            continue
        nxt = float(prices.loc[d1] / prices.loc[d0] - 1.0)
        if float(mmth_aligned.loc[d0]) < threshold:
            below_next.append(nxt)
        else:
            above_next.append(nxt)

    return {
        "nav": nav,
        "annual_turnover_pct": avg_turnover_pct * 12.0,
        "avg_exposure_pct": float(np.mean(exposures)) * 100.0,
        "min_exposure_pct": float(np.min(exposures)) * 100.0,
        "max_exposure_pct": float(np.max(exposures)) * 100.0,
        "below_pct": float(np.mean(below_flags)) * 100.0,
        "switches": switches,
        "inception": t0,
        "n_rebalances": len(rebalance_dates),
        "below_next": below_next,
        "above_next": above_next,
    }


def run_sma200_rule(
    prices: pd.Series,
    sma200_signal: pd.Series,
    low_exposure: float = 0.0,
    high_exposure: float = 1.0,
    fee_rate: float = FEE_RATE,
) -> dict:
    """SMA200 trend rule: 100% above 200-day SMA, low_exposure below it.

    sma200_signal = price - rolling 200-day SMA (negative means below SMA).
    We reuse the MMTH exposure engine by treating signal < 0 as the low state.
    """
    return run_exposure_rule(
        prices,
        sma200_signal,
        threshold=0.0,
        low_exposure=low_exposure,
        high_exposure=high_exposure,
        fee_rate=fee_rate,
    )


def fetch_mmfi_close(start: str, end: str) -> tuple[pd.Series, str]:
    """Fetch TradingView INDEX:MMFI (% of stocks above 50-day SMA)."""
    try:
        tv_provider = sr.TVDatafeedProvider(
            exchange="INDEX", interval="1d", n_bars=10000
        )
        df = tv_provider.get_prices("MMFI", start, end)
        if df is not None and not df.empty:
            series = sr._extract_price_series(df, "MMFI")
            return series, "TradingView INDEX:MMFI (live fetch)"
    except Exception as error:
        print(f"[MMFI] TradingView fetch failed: {error}; trying local CSV fallback.")

    from glob import glob

    candidates = sorted(glob("Price data/MMFI_*.csv"))
    if not candidates:
        raise FileNotFoundError("No MMFI data available from TradingView or local CSV.")
    csv_path = candidates[-1]
    df = pd.read_csv(csv_path, parse_dates=["Datetime"], index_col="Datetime")
    series = sr._extract_price_series(df, "MMFI")
    return series, f"local CSV fallback ({csv_path})"


def run_mmth_oversold_rule(
    prices_close: pd.Series,
    prices_open: pd.Series,
    mmth_aligned: pd.Series,
    mmfi_aligned: pd.Series,
    threshold: float = THRESHOLD,
    low_exposure: float = LOW_EXPOSURE,
    high_exposure: float = HIGH_EXPOSURE,
    oversold_threshold: float = 10.0,
    oversold_buy: float = 0.10,
    sell_mmfi_threshold: float = 50.0,
    max_exposure: float = 1.0,
    fee_rate: float = FEE_RATE,
) -> dict:
    """MMTH monthly rule + oversold buys held in a protected sleeve.

    - On the first close of each MMFI < 10 episode, buy an extra 10% of the
      portfolio at the next trading day's open from cash.
    - This protected sleeve is never sold at a normal monthly rebalance.
    - It is sold only when MMFI > 50 at a monthly rebalance (at that close),
      with proceeds going back to cash.
    - Base MMTH target remains 50% when MMTH < 50, else 100%; protected sleeve
      is additive up to the 100% exposure cap (no leverage).
    """
    prices = prices_close.sort_index()
    opens = prices_open.reindex(prices.index).ffill()
    mmth_aligned = mmth_aligned.reindex(prices.index).ffill()
    mmfi_aligned = mmfi_aligned.reindex(prices.index).ffill()
    rebalance_dates = sr.get_rebalance_dates(
        prices.index, rebalance_freq="monthly", min_history_days=0
    )
    if len(rebalance_dates) < 2:
        raise ValueError("Not enough history for monthly backtest.")

    rebalance_set = set(rebalance_dates)
    t0 = rebalance_dates[0]
    close_vals = prices.to_numpy(dtype=float)
    open_vals = opens.to_numpy(dtype=float)
    t0_pos = int(prices.index.get_loc(t0))

    def base_target(d: pd.Timestamp) -> float:
        value = float(mmth_aligned.loc[d])
        return low_exposure if value < threshold else high_exposure

    active_episode = False

    def signal_trigger(mmfi_value: float) -> bool:
        nonlocal active_episode
        if not np.isfinite(mmfi_value):
            return False
        if mmfi_value < oversold_threshold:
            if not active_episode:
                active_episode = True
                return True
            return False
        active_episode = False
        return False

    base_w = base_target(t0)
    protect_w = 0.0
    cash_w = 1.0 - base_w - protect_w
    nav_level = 1.0
    nav_records = [(t0, nav_level)]
    below_flags = [float(mmth_aligned.loc[t0]) < threshold]
    monthly_base_targets = [base_w]
    switches = 0
    turnovers: list[float] = []
    daily_exposures = [base_w + protect_w]
    oversold_buys = 0
    out_of_oversold_days = 0
    protect_sales = 0
    oversold_buy_fraction_total = 0.0
    max_protected_pct = 0.0
    mmfi_t0 = float(mmfi_aligned.loc[t0])
    if mmfi_t0 < oversold_threshold:
        out_of_oversold_days += 1
    pending_buy = signal_trigger(mmfi_t0)

    for pos in range(t0_pos + 1, len(prices)):
        d = prices.index[pos]
        # ---- Open: apply overnight move, then execute pending oversold buy ----
        open_factor = open_vals[pos] / close_vals[pos - 1] if close_vals[pos - 1] > 0 else 1.0
        total_open = (base_w + protect_w) * open_factor + cash_w
        nav_level *= total_open
        if total_open > 0:
            base_w = base_w * open_factor / total_open
            protect_w = protect_w * open_factor / total_open
            cash_w = cash_w / total_open

        if pending_buy:
            current_risky = base_w + protect_w
            buy = min(
                oversold_buy,
                max(0.0, cash_w),
                max(0.0, max_exposure - current_risky),
            )
            if buy > 1e-12:
                fee_frac = fee_rate * buy
                nav_level *= (1.0 - fee_frac)
                base_w = base_w / (1.0 - fee_frac)
                protect_w = (protect_w + buy) / (1.0 - fee_frac)
                cash_w = (cash_w - buy - fee_frac) / (1.0 - fee_frac)
                oversold_buys += 1
                oversold_buy_fraction_total += buy
                turnovers.append(buy)
                max_protected_pct = max(max_protected_pct, protect_w * 100.0)
            pending_buy = False

        # ---- Close: earn intraday return and daily cash return ----
        intraday_factor = close_vals[pos] / open_vals[pos] if open_vals[pos] > 0 else 1.0
        cash_factor = 1.0 + sr.DAILY_RF_RET
        growth = (base_w + protect_w) * intraday_factor + cash_w * cash_factor
        nav_level *= growth
        if growth > 0:
            base_w = base_w * intraday_factor / growth
            protect_w = protect_w * intraday_factor / growth
            cash_w = cash_w * cash_factor / growth
        nav_records.append((d, nav_level))
        daily_exposures.append(base_w + protect_w)
        max_protected_pct = max(max_protected_pct, protect_w * 100.0)

        # ---- Monthly rebalance at close (base MMTH rule) ----
        if d in rebalance_set:
            mmfi_d = float(mmfi_aligned.loc[d])
            # Sell the protected sleeve only when MMFI > 50 at a monthly rebalance.
            if protect_w > 1e-12 and mmfi_d > sell_mmfi_threshold:
                sell_w = protect_w
                fee_frac = fee_rate * sell_w
                nav_level *= (1.0 - fee_frac)
                base_w = base_w / (1.0 - fee_frac)
                cash_w = (cash_w + sell_w - fee_frac) / (1.0 - fee_frac)
                protect_w = 0.0
                protect_sales += 1
                turnovers.append(sell_w)

            b = base_target(d)
            target_base = min(b, max(0.0, max_exposure - protect_w))
            target_cash = max(0.0, 1.0 - protect_w - target_base)
            turnover = 0.5 * (
                abs(target_base - base_w) + abs(target_cash - cash_w)
            )
            turnovers.append(turnover)
            if fee_rate > 0.0 and turnover > 0:
                nav_level *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (d, nav_level)
            if b != monthly_base_targets[-1]:
                switches += 1
            base_w, cash_w = target_base, target_cash
            monthly_base_targets.append(b)
            below_flags.append(float(mmth_aligned.loc[d]) < threshold)

        # ---- Signal at close -> order for next open ----
        mmfi_value = float(mmfi_aligned.loc[d])
        if mmfi_value < oversold_threshold:
            out_of_oversold_days += 1
        pending_buy = signal_trigger(mmfi_value)

    nav = pd.Series(
        [v for _, v in nav_records],
        index=pd.DatetimeIndex([d for d, _ in nav_records]),
    )
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-9)
    annual_turnover_pct = float(np.sum(turnovers) / years * 100.0)
    return {
        "nav": nav,
        "annual_turnover_pct": annual_turnover_pct,
        "avg_exposure_pct": float(np.mean(daily_exposures)) * 100.0,
        "min_exposure_pct": float(np.min(daily_exposures)) * 100.0,
        "max_exposure_pct": float(np.max(daily_exposures)) * 100.0,
        "below_pct": float(np.mean(below_flags)) * 100.0,
        "switches": switches,
        "inception": t0,
        "n_rebalances": len(rebalance_dates),
        "below_next": [],
        "above_next": [],
        "oversold_buys": oversold_buys,
        "oversold_days": out_of_oversold_days,
        "oversold_buy_fraction_pct": oversold_buy_fraction_total * 100.0,
        "protect_sales": protect_sales,
        "max_protected_pct": max_protected_pct,
    }


def extract_adjusted_ohlc(
    provider, ticker: str, start: str, end: str
) -> tuple[pd.Series, pd.Series]:
    """Return total-return adjusted close and open series for a ticker."""
    df = provider.get_prices(ticker, start, end)
    if df is None or df.empty:
        raise ValueError(f"No price data returned for {ticker}")
    df = df.sort_index()
    adj_close = sr._extract_price_series(df, ticker).sort_index()
    raw_close = pd.to_numeric(df["Close"], errors="coerce").reindex(adj_close.index)
    raw_open = pd.to_numeric(df["Open"], errors="coerce").reindex(adj_close.index)
    adj_open = (raw_open * adj_close / raw_close.replace(0.0, np.nan)).ffill()
    return adj_close, adj_open


def run_mmth_defensive_rule(
    spy_close: pd.Series,
    spy_open: pd.Series,
    def_close: pd.Series,
    def_open: pd.Series,
    mmth_aligned: pd.Series,
    mmfi_aligned: pd.Series,
    threshold: float = THRESHOLD,
    low_def_exposure: float = 0.5,
    high_spy_exposure: float = 1.0,
    oversold_threshold: float = 10.0,
    oversold_buy: float = 0.10,
    oversold_asset: str = "spy",
    sell_mmfi_threshold: float = 50.0,
    max_exposure: float = 1.0,
    fee_rate: float = FEE_RATE,
) -> dict:
    """MMTH regime rule where the low-regime 50% stock sleeve is defensive.

    - MMTH >= 50: 100% S&P (SPY), 0% defensive, 0% cash.
    - MMTH < 50 : 50% defensive ETF, 0% SPY, 50% cash.
    - MMFI < 10 first close of an episode: buy 10% at next open into a
      protected sleeve (SPY or defensive ETF), held until MMFI > 50 at a
      monthly rebalance. Protected sleeve is not sold at normal rebalances.
    - All returns use total-return adjusted closes; opens are adjusted by
      AdjClose / Close so next-open trades also include distribution effects.
    """
    if oversold_asset not in ("spy", "def"):
        raise ValueError("oversold_asset must be 'spy' or 'def'")
    common = spy_close.index.intersection(def_close.index).sort_values()
    spy_c = spy_close.reindex(common).ffill()
    spy_o = spy_open.reindex(common).ffill()
    def_c = def_close.reindex(common).ffill()
    def_o = def_open.reindex(common).ffill()
    mmth = mmth_aligned.reindex(common).ffill()
    mmfi = mmfi_aligned.reindex(common).ffill()
    valid = (
        spy_c.notna() & spy_o.notna() & def_c.notna() & def_o.notna()
        & mmth.notna() & mmfi.notna()
    )
    common = common[valid]
    if len(common) < 30:
        raise ValueError("Not enough common history for defensive variant.")
    spy_c, spy_o = spy_c.loc[common], spy_o.loc[common]
    def_c, def_o = def_c.loc[common], def_o.loc[common]
    mmth, mmfi = mmth.loc[common], mmfi.loc[common]

    rebalance_dates = sr.get_rebalance_dates(
        common, rebalance_freq="monthly", min_history_days=0
    )
    if len(rebalance_dates) < 2:
        raise ValueError("Not enough history for monthly backtest.")
    rebalance_set = set(rebalance_dates)
    t0 = rebalance_dates[0]
    t0_pos = int(common.get_loc(t0))
    spy_cv = spy_c.to_numpy(dtype=float)
    spy_ov = spy_o.to_numpy(dtype=float)
    def_cv = def_c.to_numpy(dtype=float)
    def_ov = def_o.to_numpy(dtype=float)

    def is_low(d: pd.Timestamp) -> bool:
        return float(mmth.loc[d]) < threshold

    def base_targets(d: pd.Timestamp) -> tuple[float, float]:
        if is_low(d):
            return 0.0, float(low_def_exposure)  # (spy_base, def_base)
        return float(high_spy_exposure), 0.0

    active_episode = False

    def signal_trigger(mmfi_value: float) -> bool:
        nonlocal active_episode
        if not np.isfinite(mmfi_value):
            return False
        if mmfi_value < oversold_threshold:
            if not active_episode:
                active_episode = True
                return True
            return False
        active_episode = False
        return False

    spy_b, def_b = base_targets(t0)
    spy_p, def_p = 0.0, 0.0
    cash_w = 1.0 - spy_b - def_b
    nav_level = 1.0
    nav_records = [(t0, nav_level)]
    low_flags = [is_low(t0)]
    switches = 0
    turnovers: list[float] = []
    daily_exposures = [spy_b + def_b]
    oversold_buys = 0
    oversold_days = 0
    protect_sales = 0
    oversold_buy_fraction_total = 0.0
    max_protected_pct = 0.0
    mmfi_t0 = float(mmfi.loc[t0])
    if mmfi_t0 < oversold_threshold:
        oversold_days += 1
    pending_buy = signal_trigger(mmfi_t0)

    for pos in range(t0_pos + 1, len(common)):
        d = common[pos]
        f_spy_o = spy_ov[pos] / spy_cv[pos - 1] if spy_cv[pos - 1] > 0 else 1.0
        f_def_o = def_ov[pos] / def_cv[pos - 1] if def_cv[pos - 1] > 0 else 1.0
        total_open = (
            (spy_b + spy_p) * f_spy_o
            + (def_b + def_p) * f_def_o
            + cash_w
        )
        nav_level *= total_open
        if total_open > 0:
            spy_b = spy_b * f_spy_o / total_open
            spy_p = spy_p * f_spy_o / total_open
            def_b = def_b * f_def_o / total_open
            def_p = def_p * f_def_o / total_open
            cash_w = cash_w / total_open

        if pending_buy:
            current_risky = spy_b + spy_p + def_b + def_p
            buy = min(
                oversold_buy,
                max(0.0, cash_w),
                max(0.0, max_exposure - current_risky),
            )
            if buy > 1e-12:
                fee_frac = fee_rate * buy
                nav_level *= (1.0 - fee_frac)
                denom = 1.0 - fee_frac
                spy_b /= denom
                spy_p /= denom
                def_b /= denom
                def_p /= denom
                cash_w = (cash_w - buy - fee_frac) / denom
                if oversold_asset == "spy":
                    spy_p += buy / denom
                else:
                    def_p += buy / denom
                oversold_buys += 1
                oversold_buy_fraction_total += buy
                turnovers.append(buy)
                max_protected_pct = max(
                    max_protected_pct, (spy_p + def_p) * 100.0
                )
            pending_buy = False

        f_spy_c = spy_cv[pos] / spy_ov[pos] if spy_ov[pos] > 0 else 1.0
        f_def_c = def_cv[pos] / def_ov[pos] if def_ov[pos] > 0 else 1.0
        cash_factor = 1.0 + sr.DAILY_RF_RET
        growth = (
            (spy_b + spy_p) * f_spy_c
            + (def_b + def_p) * f_def_c
            + cash_w * cash_factor
        )
        nav_level *= growth
        if growth > 0:
            spy_b = spy_b * f_spy_c / growth
            spy_p = spy_p * f_spy_c / growth
            def_b = def_b * f_def_c / growth
            def_p = def_p * f_def_c / growth
            cash_w = cash_w * cash_factor / growth
        nav_records.append((d, nav_level))
        daily_exposures.append(spy_b + spy_p + def_b + def_p)
        max_protected_pct = max(max_protected_pct, (spy_p + def_p) * 100.0)

        if d in rebalance_set:
            mmfi_d = float(mmfi.loc[d])
            if spy_p + def_p > 1e-12 and mmfi_d > sell_mmfi_threshold:
                sell_w = spy_p + def_p
                fee_frac = fee_rate * sell_w
                nav_level *= (1.0 - fee_frac)
                denom = 1.0 - fee_frac
                spy_b /= denom
                def_b /= denom
                cash_w = (cash_w + sell_w - fee_frac) / denom
                spy_p, def_p = 0.0, 0.0
                protect_sales += 1
                turnovers.append(sell_w)

            target_spy_b, target_def_b = base_targets(d)
            protected = spy_p + def_p
            available = max(0.0, max_exposure - protected)
            target_spy_b = min(target_spy_b, available) if target_spy_b > 0 else 0.0
            target_def_b = min(target_def_b, available) if target_def_b > 0 else 0.0
            target_cash = max(0.0, 1.0 - protected - target_spy_b - target_def_b)
            turnover = 0.5 * (
                abs(target_spy_b - spy_b)
                + abs(target_def_b - def_b)
                + abs(target_cash - cash_w)
            )
            turnovers.append(turnover)
            if fee_rate > 0.0 and turnover > 0:
                nav_level *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (d, nav_level)
            if is_low(d) != low_flags[-1]:
                switches += 1
            spy_b, def_b, cash_w = target_spy_b, target_def_b, target_cash
            low_flags.append(is_low(d))

        mmfi_value = float(mmfi.loc[d])
        if mmfi_value < oversold_threshold:
            oversold_days += 1
        pending_buy = signal_trigger(mmfi_value)

    nav = pd.Series(
        [v for _, v in nav_records],
        index=pd.DatetimeIndex([d for d, _ in nav_records]),
    )
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-9)
    annual_turnover_pct = float(np.sum(turnovers) / years * 100.0)
    return {
        "nav": nav,
        "annual_turnover_pct": annual_turnover_pct,
        "avg_exposure_pct": float(np.mean(daily_exposures)) * 100.0,
        "min_exposure_pct": float(np.min(daily_exposures)) * 100.0,
        "max_exposure_pct": float(np.max(daily_exposures)) * 100.0,
        "below_pct": float(np.mean(low_flags)) * 100.0,
        "switches": switches,
        "inception": t0,
        "n_rebalances": len(rebalance_dates),
        "below_next": [],
        "above_next": [],
        "oversold_buys": oversold_buys,
        "oversold_days": oversold_days,
        "oversold_buy_fraction_pct": oversold_buy_fraction_total * 100.0,
        "protect_sales": protect_sales,
        "max_protected_pct": max_protected_pct,
    }


def run_mmth_defensive_basket_rule(
    spy_close: pd.Series,
    spy_open: pd.Series,
    def_closes: pd.DataFrame,
    def_opens: pd.DataFrame,
    mmth_aligned: pd.Series,
    mmfi_aligned: pd.Series,
    threshold: float = THRESHOLD,
    low_def_exposure: float = 0.5,
    high_spy_exposure: float = 1.0,
    rebalance_def_ew: bool = True,
    oversold_threshold: float = 10.0,
    oversold_buy: float = 0.10,
    oversold_asset: str = "spy",
    sell_mmfi_threshold: float = 50.0,
    max_exposure: float = 1.0,
    fee_rate: float = FEE_RATE,
) -> dict:
    """Defensive basket variant: equal-weight XLP/XLU/XLV replaces the 50% S&P sleeve.

    - MMTH >= 50: 100% SPY, 0% defensive basket, 0% cash.
    - MMTH < 50 : 50% equal-weight defensive basket (XLP/XLU/XLV), 50% cash.
    - MMFI < 10 first close of an episode: buy 10% at next open into a
      protected sleeve; oversold_asset = "spy" or "def_basket".
    - Protected sleeve is held until MMFI > 50 at a monthly rebalance.
    """
    if oversold_asset not in ("spy", "def_basket"):
        raise ValueError("oversold_asset must be 'spy' or 'def_basket'")
    common = spy_close.index.intersection(def_closes.index).sort_values()
    spy_c = spy_close.reindex(common).ffill()
    spy_o = spy_open.reindex(common).ffill()
    def_c = def_closes.reindex(common).ffill()
    def_o = def_opens.reindex(common).ffill()
    mmth = mmth_aligned.reindex(common).ffill()
    mmfi = mmfi_aligned.reindex(common).ffill()
    valid = (
        spy_c.notna() & spy_o.notna() & mmth.notna() & mmfi.notna()
        & def_c.notna().all(axis=1) & def_o.notna().all(axis=1)
    )
    common = common[valid]
    if len(common) < 30:
        raise ValueError("Not enough common history for defensive basket variant.")
    spy_c, spy_o = spy_c.loc[common], spy_o.loc[common]
    def_c, def_o = def_c.loc[common], def_o.loc[common]
    mmth, mmfi = mmth.loc[common], mmfi.loc[common]

    rebalance_dates = sr.get_rebalance_dates(
        common, rebalance_freq="monthly", min_history_days=0
    )
    if len(rebalance_dates) < 2:
        raise ValueError("Not enough history for monthly backtest.")
    rebalance_set = set(rebalance_dates)
    t0 = rebalance_dates[0]
    t0_pos = int(common.get_loc(t0))
    spy_cv = spy_c.to_numpy(dtype=float)
    spy_ov = spy_o.to_numpy(dtype=float)
    def_cv = def_c.to_numpy(dtype=float)
    def_ov = def_o.to_numpy(dtype=float)
    n_def = def_c.shape[1]

    def is_low(d: pd.Timestamp) -> bool:
        return float(mmth.loc[d]) < threshold

    active_episode = False

    def signal_trigger(mmfi_value: float) -> bool:
        nonlocal active_episode
        if not np.isfinite(mmfi_value):
            return False
        if mmfi_value < oversold_threshold:
            if not active_episode:
                active_episode = True
                return True
            return False
        active_episode = False
        return False

    if is_low(t0):
        spy_b = 0.0
        def_b = np.full(n_def, low_def_exposure / n_def, dtype=float)
    else:
        spy_b = float(high_spy_exposure)
        def_b = np.zeros(n_def, dtype=float)
    spy_p = 0.0
    def_p = np.zeros(n_def, dtype=float)
    cash_w = 1.0 - spy_b - float(def_b.sum())
    nav_level = 1.0
    nav_records = [(t0, nav_level)]
    low_flags = [is_low(t0)]
    switches = 0
    turnovers: list[float] = []
    daily_exposures = [spy_b + float(def_b.sum())]
    oversold_buys = 0
    oversold_days = 0
    protect_sales = 0
    oversold_buy_fraction_total = 0.0
    max_protected_pct = 0.0
    mmfi_t0 = float(mmfi.loc[t0])
    if mmfi_t0 < oversold_threshold:
        oversold_days += 1
    pending_buy = signal_trigger(mmfi_t0)

    for pos in range(t0_pos + 1, len(common)):
        d = common[pos]
        f_spy_o = spy_ov[pos] / spy_cv[pos - 1] if spy_cv[pos - 1] > 0 else 1.0
        f_def_o = np.where(def_cv[pos - 1] > 0, def_ov[pos] / def_cv[pos - 1], 1.0)
        total_open = (
            (spy_b + spy_p) * f_spy_o
            + float(np.dot(def_b + def_p, f_def_o))
            + cash_w
        )
        nav_level *= total_open
        if total_open > 0:
            spy_b = spy_b * f_spy_o / total_open
            spy_p = spy_p * f_spy_o / total_open
            def_b = def_b * f_def_o / total_open
            def_p = def_p * f_def_o / total_open
            cash_w = cash_w / total_open

        if pending_buy:
            current_risky = spy_b + spy_p + float(def_b.sum() + def_p.sum())
            buy = min(
                oversold_buy,
                max(0.0, cash_w),
                max(0.0, max_exposure - current_risky),
            )
            if buy > 1e-12:
                fee_frac = fee_rate * buy
                nav_level *= (1.0 - fee_frac)
                denom = 1.0 - fee_frac
                spy_b /= denom
                spy_p /= denom
                def_b = def_b / denom
                def_p = def_p / denom
                cash_w = (cash_w - buy - fee_frac) / denom
                if oversold_asset == "spy":
                    spy_p += buy / denom
                else:
                    def_p = def_p + (buy / denom) / n_def
                oversold_buys += 1
                oversold_buy_fraction_total += buy
                turnovers.append(buy)
                max_protected_pct = max(
                    max_protected_pct, (spy_p + float(def_p.sum())) * 100.0
                )
            pending_buy = False

        f_spy_c = spy_cv[pos] / spy_ov[pos] if spy_ov[pos] > 0 else 1.0
        f_def_c = np.where(def_ov[pos] > 0, def_cv[pos] / def_ov[pos], 1.0)
        cash_factor = 1.0 + sr.DAILY_RF_RET
        growth = (
            (spy_b + spy_p) * f_spy_c
            + float(np.dot(def_b + def_p, f_def_c))
            + cash_w * cash_factor
        )
        nav_level *= growth
        if growth > 0:
            spy_b = spy_b * f_spy_c / growth
            spy_p = spy_p * f_spy_c / growth
            def_b = def_b * f_def_c / growth
            def_p = def_p * f_def_c / growth
            cash_w = cash_w * cash_factor / growth
        nav_records.append((d, nav_level))
        daily_exposures.append(spy_b + spy_p + float(def_b.sum() + def_p.sum()))
        max_protected_pct = max(
            max_protected_pct, (spy_p + float(def_p.sum())) * 100.0
        )

        if d in rebalance_set:
            mmfi_d = float(mmfi.loc[d])
            protected_total = spy_p + float(def_p.sum())
            if protected_total > 1e-12 and mmfi_d > sell_mmfi_threshold:
                sell_w = protected_total
                fee_frac = fee_rate * sell_w
                nav_level *= (1.0 - fee_frac)
                denom = 1.0 - fee_frac
                spy_b /= denom
                def_b = def_b / denom
                cash_w = (cash_w + sell_w - fee_frac) / denom
                spy_p = 0.0
                def_p = np.zeros(n_def, dtype=float)
                protect_sales += 1
                turnovers.append(sell_w)

            protected_total = spy_p + float(def_p.sum())
            available = max(0.0, max_exposure - protected_total)
            if is_low(d):
                def_total = min(float(low_def_exposure), available)
                target_spy = 0.0
                if rebalance_def_ew or float(def_b.sum()) <= 1e-12:
                    target_def = np.full(n_def, def_total / n_def, dtype=float)
                else:
                    target_def = (def_b / float(def_b.sum())) * def_total
            else:
                target_spy = min(float(high_spy_exposure), available)
                target_def = np.zeros(n_def, dtype=float)
            target_cash = max(
                0.0, 1.0 - protected_total - target_spy - float(target_def.sum())
            )
            turnover = 0.5 * (
                abs(target_spy - spy_b)
                + float(np.abs(target_def - def_b).sum())
                + abs(target_cash - cash_w)
            )
            turnovers.append(turnover)
            if fee_rate > 0.0 and turnover > 0:
                nav_level *= (1.0 - 2.0 * fee_rate * turnover)
                nav_records[-1] = (d, nav_level)
            if is_low(d) != low_flags[-1]:
                switches += 1
            spy_b, def_b, cash_w = target_spy, target_def, target_cash
            low_flags.append(is_low(d))

        mmfi_value = float(mmfi.loc[d])
        if mmfi_value < oversold_threshold:
            oversold_days += 1
        pending_buy = signal_trigger(mmfi_value)

    nav = pd.Series(
        [v for _, v in nav_records],
        index=pd.DatetimeIndex([d for d, _ in nav_records]),
    )
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-9)
    annual_turnover_pct = float(np.sum(turnovers) / years * 100.0)
    return {
        "nav": nav,
        "annual_turnover_pct": annual_turnover_pct,
        "avg_exposure_pct": float(np.mean(daily_exposures)) * 100.0,
        "min_exposure_pct": float(np.min(daily_exposures)) * 100.0,
        "max_exposure_pct": float(np.max(daily_exposures)) * 100.0,
        "below_pct": float(np.mean(low_flags)) * 100.0,
        "switches": switches,
        "inception": t0,
        "n_rebalances": len(rebalance_dates),
        "below_next": [],
        "above_next": [],
        "oversold_buys": oversold_buys,
        "oversold_days": oversold_days,
        "oversold_buy_fraction_pct": oversold_buy_fraction_total * 100.0,
        "protect_sales": protect_sales,
        "max_protected_pct": max_protected_pct,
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
        "Below Signal Months (%)": round(res["below_pct"], 2),
        "Regime Switches": res["switches"],
    })
    return row


# ==============================================================================
# 3b. STATISTICAL SIGNIFICANCE HELPERS
# ==============================================================================
def monthly_returns_from_nav(nav: pd.Series) -> pd.Series:
    """Convert a daily NAV series into calendar-month-end returns."""
    monthly_nav = nav.groupby(nav.index.to_period("M")).last()
    return monthly_nav.pct_change().dropna()


def max_drawdown_from_returns(rets: np.ndarray) -> float:
    """Maximum drawdown (negative decimal) of a return path."""
    arr = np.asarray(rets, dtype=float)
    nav = np.concatenate([[1.0], np.cumprod(1.0 + arr)])
    peaks = np.maximum.accumulate(nav)
    return float((nav / peaks - 1.0).min())


def build_conditional_frame(
    prices: pd.Series, mmth_aligned: pd.Series, threshold: float
) -> pd.DataFrame:
    """Monthly non-overlapping returns paired with MMTH at the signal date."""
    rebalance_dates = sr.get_rebalance_dates(
        prices.index, rebalance_freq="monthly", min_history_days=0
    )
    rows = []
    for k in range(len(rebalance_dates) - 1):
        d0, d1 = rebalance_dates[k], rebalance_dates[k + 1]
        if d0 not in prices.index or d1 not in prices.index:
            continue
        rows.append({
            "date": d0,
            "ret": float(prices.loc[d1] / prices.loc[d0] - 1.0),
            "mmth": float(mmth_aligned.loc[d0]),
            "low": float(mmth_aligned.loc[d0]) < threshold,
        })
    return pd.DataFrame(rows)


def circular_shift_permutation_pvalue(
    ret: np.ndarray, low: np.ndarray, reps: int = 5000, seed: int = BOOTSTRAP_SEED
) -> float:
    """Two-sided permutation p-value for mean diff, rotating the signal vs returns."""
    ret = np.asarray(ret, dtype=float)
    low = np.asarray(low, dtype=bool)
    obs = ret[low].mean() - ret[~low].mean()
    rng = np.random.default_rng(seed)
    n = len(ret)
    count = 0
    for _ in range(reps):
        shifted = np.roll(low, int(rng.integers(1, n)))
        if shifted.sum() == 0 or shifted.sum() == n:
            continue
        diff = ret[shifted].mean() - ret[~shifted].mean()
        if abs(diff) >= abs(obs):
            count += 1
    return count / reps


def capm_alpha_stats(
    strategy_rets: pd.Series,
    benchmark_rets: pd.Series,
    rf_rate: float = sr.RISK_FREE_RATE,
    maxlags: int = 6,
) -> dict:
    """CAPM alpha/beta with Newey-West HAC standard errors on monthly returns."""
    df = pd.concat(
        [strategy_rets.rename("strategy"), benchmark_rets.rename("benchmark")], axis=1
    ).dropna()
    rf_monthly = (1.0 + rf_rate) ** (1.0 / 12.0) - 1.0
    ex_s = df["strategy"] - rf_monthly
    ex_b = (df["benchmark"] - rf_monthly).rename("mkt_ex")
    X = sm.add_constant(ex_b)
    fit = sm.OLS(ex_s, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    alpha = float(fit.params["const"])
    return {
        "alpha_ann_pct": alpha * 12.0 * 100.0,
        "alpha_t": float(fit.tvalues["const"]),
        "alpha_p": float(fit.pvalues["const"]),
        "beta": float(fit.params["mkt_ex"]),
        "n_months": len(df),
    }


def jobson_korkie_sharpe_test(r1: pd.Series, r2: pd.Series) -> dict:
    """Approximate Jobson-Korkie / Memmel test for difference in Sharpe ratios."""
    df = pd.concat([r1.rename("r1"), r2.rename("r2")], axis=1).dropna()
    n = len(df)
    sr1 = float(df["r1"].mean() / df["r1"].std(ddof=1))
    sr2 = float(df["r2"].mean() / df["r2"].std(ddof=1))
    rho = float(df["r1"].corr(df["r2"]))
    var = (1.0 / n) * (
        2.0 * (1.0 - rho)
        + 0.5 * (sr1 ** 2 + sr2 ** 2 - 2.0 * sr1 * sr2 * rho ** 2)
    )
    z = (sr1 - sr2) / np.sqrt(var) if var > 0 else float("nan")
    p = float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else float("nan")
    return {
        "sharpe_diff_ann": (sr1 - sr2) * np.sqrt(12.0),
        "z": float(z),
        "p": p,
        "rho": rho,
        "sr1_ann": sr1 * np.sqrt(12.0),
        "sr2_ann": sr2 * np.sqrt(12.0),
    }


def block_bootstrap_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block-bootstrap index of length n with blocks of block_len."""
    out: list[int] = []
    while len(out) < n:
        start = int(rng.integers(0, n))
        out.extend(((start + np.arange(block_len)) % n).tolist())
    return np.asarray(out[:n], dtype=int)


def block_bootstrap_performance(
    strategy_rets: pd.Series,
    benchmark_rets: pd.Series,
    reps: int = BOOTSTRAP_REPS,
    block_len: int = BOOTSTRAP_BLOCK_MONTHS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Paired circular block bootstrap for Sharpe and MDD differences."""
    df = pd.concat(
        [strategy_rets.rename("s"), benchmark_rets.rename("b")], axis=1
    ).dropna()
    s = df["s"].to_numpy()
    b = df["b"].to_numpy()
    n = len(s)
    rng = np.random.default_rng(seed)

    def _sharpe(x: np.ndarray) -> float:
        return float(x.mean() / x.std(ddof=1) * np.sqrt(12.0))

    sharpe_diffs = np.empty(reps)
    mdd_diffs = np.empty(reps)
    for i in range(reps):
        idx = block_bootstrap_indices(n, block_len, rng)
        ss, bb = s[idx], b[idx]
        sharpe_diffs[i] = _sharpe(ss) - _sharpe(bb)
        mdd_diffs[i] = (max_drawdown_from_returns(ss) - max_drawdown_from_returns(bb)) * 100.0
    obs_sharpe = _sharpe(s) - _sharpe(b)
    obs_mdd = (max_drawdown_from_returns(s) - max_drawdown_from_returns(b)) * 100.0
    return {
        "obs_sharpe_diff": obs_sharpe,
        "sharpe_ci": np.percentile(sharpe_diffs, [2.5, 97.5]),
        "prob_sharpe_le_zero": float(np.mean(sharpe_diffs <= 0)),
        "obs_mdd_diff_pct": obs_mdd,
        "mdd_ci": np.percentile(mdd_diffs, [2.5, 97.5]),
        "prob_mdd_le_zero": float(np.mean(mdd_diffs <= 0)),
    }


def run_significance_tests(
    prices: pd.Series,
    mmth_aligned: pd.Series,
    res_50: dict,
    res_50_const: dict,
    bench_nav: pd.Series,
    threshold: float = THRESHOLD,
) -> pd.DataFrame:
    """Run conditional-return, episode, alpha, Sharpe and bootstrap tests."""
    cond = build_conditional_frame(prices, mmth_aligned, threshold)
    lo = cond.loc[cond["low"], "ret"]
    hi = cond.loc[~cond["low"], "ret"]
    records: list[dict] = []

    def add(test: str, statistic=None, p_value=None, detail: str = "") -> None:
        records.append({
            "Test": test,
            "Statistic": statistic,
            "p_value": p_value,
            "Detail": detail,
        })

    # ---- Conditional mean / median / hit rate / variance ----
    diff_pct = (lo.mean() - hi.mean()) * 100.0
    welch = stats.ttest_ind(lo, hi, equal_var=False)
    mw = stats.mannwhitneyu(lo, hi)
    add(
        "Conditional mean difference (low - high), monthly %",
        diff_pct, float(welch.pvalue),
        f"Welch t={float(welch.statistic):.2f}; low n={len(lo)}, mean={lo.mean()*100:.3f}%; "
        f"high n={len(hi)}, mean={hi.mean()*100:.3f}%",
    )
    add("Mann-Whitney U (next-month return, low vs high)",
        float(mw.statistic), float(mw.pvalue),
        f"median low={lo.median()*100:.2f}%, high={hi.median()*100:.2f}%")

    # HAC / Newey-West regression: ret_{t+1} = a + b * 1[MMTH_t < threshold]
    X = sm.add_constant(cond["low"].astype(float))
    for lag in (3, 6, 12, 24):
        fit = sm.OLS(cond["ret"].astype(float), X).fit(
            cov_type="HAC", cov_kwds={"maxlags": lag}
        )
        add(
            f"HAC Newey-West regression (lag={lag}): low dummy",
            float(fit.params["low"]) * 100.0, float(fit.pvalues["low"]),
            f"b=%/month; t={float(fit.tvalues['low']):.2f}",
        )

    perm_p = circular_shift_permutation_pvalue(
        cond["ret"].to_numpy(), cond["low"].to_numpy(), reps=5000
    )
    add("Circular-shift permutation test (mean difference)",
        diff_pct, perm_p, "5000 signal rotations; preserves regime clustering")

    # Hit-rate Fisher exact
    table = [
        [int((lo > 0).sum()), int((lo <= 0).sum())],
        [int((hi > 0).sum()), int((hi <= 0).sum())],
    ]
    fisher = stats.fisher_exact(table)
    add(
        "Fisher exact test (positive-month hit rate)",
        float(fisher.statistic), float(fisher.pvalue),
        f"hit low={(lo > 0).mean()*100:.1f}%, high={(hi > 0).mean()*100:.1f}%",
    )

    # Variance / volatility difference
    levene = stats.levene(lo, hi, center="median")
    add(
        "Levene test (monthly return variance, low vs high)",
        float(levene.statistic), float(levene.pvalue),
        f"std low={lo.std(ddof=1)*100:.2f}%/mo, high={hi.std(ddof=1)*100:.2f}%/mo",
    )

    # Episode-level test: contiguous MMTH-low / MMTH-high episodes
    ep_df = cond.copy()
    ep_df["episode"] = (ep_df["low"] != ep_df["low"].shift(1)).cumsum()
    ep = ep_df.groupby("episode").agg(
        low=("low", "first"),
        mean_ret=("ret", "mean"),
        total_ret=("ret", lambda x: float((1.0 + x).prod() - 1.0)),
        n=("ret", "size"),
    )
    ep_lo = ep.loc[ep["low"], "total_ret"]
    ep_hi = ep.loc[~ep["low"], "total_ret"]
    ep_welch = stats.ttest_ind(ep_lo, ep_hi, equal_var=False)
    add(
        "Episode-level Welch t-test (total return, low vs high episodes)",
        float(ep_welch.statistic), float(ep_welch.pvalue),
        f"low episodes={len(ep_lo)} (avg {ep.loc[ep['low'], 'n'].mean():.1f} months, "
        f"avg total={ep_lo.mean()*100:.2f}%); high episodes={len(ep_hi)} "
        f"(avg {ep.loc[~ep['low'], 'n'].mean():.1f} months, "
        f"avg total={ep_hi.mean()*100:.2f}%)",
    )

    # ---- Strategy performance: CAPM alpha, Sharpe diff, bootstrap MDD/Sharpe ----
    strat_m = monthly_returns_from_nav(res_50["nav"])
    const_m = monthly_returns_from_nav(res_50_const["nav"])
    bench_m = monthly_returns_from_nav(bench_nav)

    capm_bh = capm_alpha_stats(strat_m, bench_m)
    add(
        "CAPM alpha: requested strategy vs ^GSPC (HAC lag 6)",
        capm_bh["alpha_ann_pct"], capm_bh["alpha_p"],
        f"alpha={capm_bh['alpha_ann_pct']:.2f}%/yr, t={capm_bh['alpha_t']:.2f}, "
        f"beta={capm_bh['beta']:.2f}, n={capm_bh['n_months']}",
    )
    capm_const = capm_alpha_stats(strat_m, const_m)
    add(
        "CAPM alpha: requested strategy vs constant 50/50 (HAC lag 6)",
        capm_const["alpha_ann_pct"], capm_const["alpha_p"],
        f"alpha={capm_const['alpha_ann_pct']:.2f}%/yr, t={capm_const['alpha_t']:.2f}, "
        f"beta={capm_const['beta']:.2f}",
    )

    jk = jobson_korkie_sharpe_test(strat_m, bench_m)
    add(
        "Sharpe difference vs ^GSPC (Jobson-Korkie approx)",
        jk["sharpe_diff_ann"], jk["p"],
        f"ann. Sharpe diff={jk['sharpe_diff_ann']:.3f}, z={jk['z']:.2f}, rho={jk['rho']:.2f}",
    )

    boot = block_bootstrap_performance(strat_m, bench_m)
    add(
        "Block bootstrap Sharpe difference vs ^GSPC (ann.)",
        boot["obs_sharpe_diff"], None,
        f"95% CI [{boot['sharpe_ci'][0]:.3f}, {boot['sharpe_ci'][1]:.3f}]; "
        f"P(diff<=0)={boot['prob_sharpe_le_zero']:.3f}; "
        f"block={BOOTSTRAP_BLOCK_MONTHS}m, reps={BOOTSTRAP_REPS}",
    )
    add(
        "Block bootstrap MDD difference vs ^GSPC (monthly, pp)",
        boot["obs_mdd_diff_pct"], None,
        f"positive = shallower drawdown; 95% CI "
        f"[{boot['mdd_ci'][0]:.2f}, {boot['mdd_ci'][1]:.2f}] pp; "
        f"P(diff<=0)={boot['prob_mdd_le_zero']:.3f}",
    )

    return pd.DataFrame(records)
def main() -> None:
    provider = build_price_provider()
    end_date = MarketClock(TICKER).latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    print("Fetching MMTH (TradingView INDEX:MMTH) ...")
    mmth_close, mmth_source = sr.fetch_mmth_close("2002-01-01", request_end)
    print("Fetching MMFI (TradingView INDEX:MMFI) ...")
    mmfi_close, mmfi_source = fetch_mmfi_close("2002-01-01", request_end)
    price_df_full = provider.get_prices(
        TICKER, sr.PRICE_HISTORY_START, request_end
    ).sort_index()
    prices_full = sr._extract_price_series(price_df_full, TICKER).sort_index()
    prices_open_full = pd.to_numeric(price_df_full["Open"], errors="coerce")
    prices_open_full = prices_open_full.reindex(prices_full.index).ffill()
    sma200_signal_full = (
        prices_full - prices_full.rolling(200, min_periods=200).mean()
    )
    prices = prices_full
    print(f"MMTH source: {mmth_source}")
    print(f"MMTH: {mmth_close.index[0]:%Y-%m-%d} to {mmth_close.index[-1]:%Y-%m-%d} "
          f"({len(mmth_close)} rows); last close = {float(mmth_close.iloc[-1]):.2f}")
    print(f"MMFI source: {mmfi_source}")
    print(f"MMFI: {mmfi_close.index[0]:%Y-%m-%d} to {mmfi_close.index[-1]:%Y-%m-%d} "
          f"({len(mmfi_close)} rows); last close = {float(mmfi_close.iloc[-1]):.2f}")

    # Align to common window (MMTH/MMFI start in 2002; trim to earliest end if needed).
    mmth_common = mmth_close.sort_index().reindex(prices.index).ffill()
    mmfi_common = mmfi_close.sort_index().reindex(prices.index).ffill()
    common_start = max(
        prices.index[0],
        mmth_close.index[0],
        mmfi_close.index[0],
        mmth_common.first_valid_index(),
        mmfi_common.first_valid_index(),
    )
    common_end = min(prices.index[-1], mmth_close.index[-1], mmfi_close.index[-1])
    prices = prices.loc[common_start:common_end]
    prices_open = prices_open_full.reindex(prices.index).ffill()
    mmth_aligned = mmth_close.reindex(prices.index).ffill()
    mmfi_aligned = mmfi_close.reindex(prices.index).ffill()
    sma200_signal = sma200_signal_full.reindex(prices.index)
    print(f"^GSPC backtest window: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d} "
          f"({len(prices)} rows)")

    # Requested strategy + original 0/100 filter.
    res_50 = run_exposure_rule(prices, mmth_aligned, threshold=THRESHOLD,
                               low_exposure=0.5, high_exposure=1.0)
    res_0 = run_exposure_rule(prices, mmth_aligned, threshold=THRESHOLD,
                              low_exposure=0.0, high_exposure=1.0)
    res_50_const = run_exposure_rule(prices, mmth_aligned, threshold=THRESHOLD,
                                     low_exposure=0.5, high_exposure=0.5)
    res_sma0 = run_sma200_rule(prices, sma200_signal, low_exposure=0.0, high_exposure=1.0)
    res_sma50 = run_sma200_rule(prices, sma200_signal, low_exposure=0.5, high_exposure=1.0)
    res_over_protected = run_mmth_oversold_rule(
        prices, prices_open, mmth_aligned, mmfi_aligned
    )
    res_over_protected_cash = run_mmth_oversold_rule(
        prices, prices_open, mmth_aligned, mmfi_aligned,
        low_exposure=0.0, high_exposure=1.0,
    )

    t0 = res_50["inception"]
    bench = prices.loc[t0:]
    bench_nav = bench / bench.iloc[0]
    bench_monthly = monthly_returns_from_nav(bench_nav)
    bh = sr.summarize_series(bench_nav)
    bench_row = {
        "Strategy": "Buy & hold ^GSPC",
        "Target_Vol": np.nan,
        "CAGR (%)": bh["CAGR (%)"],
        "Ann Vol (%)": bh["Ann Vol (%)"],
        "Sharpe": bh["Sharpe"],
        "Sortino": bh["Sortino"],
        "MDD (%)": bh["MDD (%)"],
        "Calmar": bh["Calmar"],
        "Turnover (%/yr)": 0.0,
        "Avg Exposure (%)": 100.0,
        "Below Signal Months (%)": round(res_50["below_pct"], 2),
        "Regime Switches": 0,
    }

    oversold_protected_row = metrics_row(
        "MMTH<50: 50/100 + MMFI<10 buy 10% (held until MMFI>50 at monthly rebalance)",
        res_over_protected,
    )
    oversold_protected_row["Oversold Buys"] = res_over_protected["oversold_buys"]
    oversold_protected_row["Oversold Days"] = res_over_protected["oversold_days"]
    oversold_protected_row["Protect Sales"] = res_over_protected["protect_sales"]
    oversold_protected_row["Max Protected (%)"] = round(
        res_over_protected["max_protected_pct"], 2
    )
    oversold_protected_row["Total Oversold Buy (%)"] = round(
        res_over_protected["oversold_buy_fraction_pct"], 2
    )
    oversold_protected_cash_row = metrics_row(
        "MMTH<50: 0% exposure (100% cash), else 100% (50/100 base replaced by cash) + MMFI protected oversold",
        res_over_protected_cash,
    )
    oversold_protected_cash_row["Oversold Buys"] = res_over_protected_cash["oversold_buys"]
    oversold_protected_cash_row["Oversold Days"] = res_over_protected_cash["oversold_days"]
    oversold_protected_cash_row["Protect Sales"] = res_over_protected_cash["protect_sales"]
    oversold_protected_cash_row["Max Protected (%)"] = round(
        res_over_protected_cash["max_protected_pct"], 2
    )
    oversold_protected_cash_row["Total Oversold Buy (%)"] = round(
        res_over_protected_cash["oversold_buy_fraction_pct"], 2
    )

    rows = [
        metrics_row("MMTH<50: 50% exposure, else 100% (requested)", res_50),
        oversold_protected_row,
        oversold_protected_cash_row,
        metrics_row("MMTH<50: 0% exposure, else 100% (original filter)", res_0),
        metrics_row("SMA200: 100% above, 0% below (classic)", res_sma0),
        metrics_row("SMA200: 100% above, 50% below", res_sma50),
        metrics_row("Constant 50% S&P / 50% cash (monthly rebalance)", res_50_const),
        bench_row,
    ]
    results = pd.DataFrame(rows)
    print(f"\n=== S&P 500 MMTH test (monthly, net of 0.1%/leg fee) ===")
    print(f"Backtest window: {t0:%Y-%m-%d} to {res_50['nav'].index[-1]:%Y-%m-%d} "
          f"({res_50['n_rebalances']} monthly rebalances)")
    print(results.to_string(index=False))
    os.makedirs(RESULT_DIR, exist_ok=True)
    results.to_csv(OUTPUT_RESULTS, index=False)

    # ---- Conditional next-month S&P return by regime ----
    print("\n=== Conditional next-month ^GSPC return by MMTH regime at signal month ===")
    for label, vals in [("MMTH < 50", res_50["below_next"]), ("MMTH >= 50", res_50["above_next"])]:
        if vals:
            arr = np.array(vals)
            hit = float(np.mean(arr > 0) * 100.0)
            print(f"{label}: n={len(arr)}, avg={arr.mean()*100:.2f}%/month, "
                  f"median={np.median(arr)*100:.2f}%, hit_rate={hit:.1f}%")
        else:
            print(f"{label}: no observations")

    # ---- Threshold / low-exposure sensitivity grid ----
    grid_rows = []
    for low in (0.0, 0.5):
        for th in THRESHOLD_GRID:
            res = run_exposure_rule(prices, mmth_aligned, threshold=th,
                                    low_exposure=low, high_exposure=1.0)
            row = metrics_row(
                f"Low {low:.0%} when MMTH<{th:.0f}", res,
                Threshold=th, Low_Exposure=low,
            )
            alpha = capm_alpha_stats(
                monthly_returns_from_nav(res["nav"]), bench_monthly
            )
            row["Alpha (%/yr)"] = alpha["alpha_ann_pct"]
            row["Alpha p (HAC)"] = alpha["alpha_p"]
            row["Alpha p (Bonf x10)"] = min(1.0, alpha["alpha_p"] * 10.0)
            grid_rows.append(row)
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(OUTPUT_GRID, index=False)
    print("\n=== Threshold sensitivity ===")
    print(grid[["Strategy", "Threshold", "Low_Exposure", "CAGR (%)", "Ann Vol (%)",
                "Sharpe", "MDD (%)", "Calmar", "Turnover (%/yr)", "Below Signal Months (%)",
                "Alpha (%/yr)", "Alpha p (HAC)", "Alpha p (Bonf x10)"]].to_string(index=False))

    # ---- Statistical significance tests ----
    print("\n=== Statistical significance tests ===")
    sig = run_significance_tests(
        prices, mmth_aligned, res_50, res_50_const, bench_nav, threshold=THRESHOLD
    )
    print(sig.to_string(index=False))
    sig.to_csv(OUTPUT_SIG, index=False)

    # ---- Out-of-sample split ----
    oos_rows = []
    split_date = pd.Timestamp(OOS_SPLIT)
    period_frames = [
        ("2002-2014", prices.loc[prices.index < split_date]),
        ("2015-2026", prices.loc[prices.index >= split_date]),
    ]
    print("\n=== Out-of-sample split (requested rule) ===")
    for label, p_sub in period_frames:
        if len(p_sub) < 30:
            continue
        m_sub = mmth_aligned.reindex(p_sub.index).ffill()
        r_sub = run_exposure_rule(p_sub, m_sub, threshold=THRESHOLD,
                                  low_exposure=0.5, high_exposure=1.0)
        row = metrics_row(f"{label} requested (50/100)", r_sub)
        row["Period"] = label
        oos_rows.append(row)
        b_nav = p_sub.loc[r_sub["inception"]:]
        b_nav = b_nav / b_nav.iloc[0]
        b_stats = sr.summarize_series(b_nav)
        oos_rows.append({
            "Strategy": f"{label} buy & hold ^GSPC",
            "Period": label,
            "CAGR (%)": b_stats["CAGR (%)"],
            "Ann Vol (%)": b_stats["Ann Vol (%)"],
            "Sharpe": b_stats["Sharpe"],
            "Sortino": b_stats["Sortino"],
            "MDD (%)": b_stats["MDD (%)"],
            "Calmar": b_stats["Calmar"],
            "Turnover (%/yr)": 0.0,
            "Avg Exposure (%)": 100.0,
            "Below Signal Months (%)": round(r_sub["below_pct"], 2),
            "Regime Switches": 0,
        })
    oos = pd.DataFrame(oos_rows)
    if not oos.empty:
        oos.to_csv(OUTPUT_OOS, index=False)
        cols = ["Period", "Strategy", "CAGR (%)", "Ann Vol (%)", "Sharpe",
                "Sortino", "MDD (%)", "Calmar", "Turnover (%/yr)", "Avg Exposure (%)"]
        print(oos[[c for c in cols if c in oos.columns]].to_string(index=False))

    # ---- Defensive ETF variant (USMV) on the common post-inception window ----
    import matplotlib.pyplot as plt

    DEF_TICKER = "USMV"
    print(f"\n=== Defensive ETF variant ({DEF_TICKER} when MMTH < 50) ===")
    spy_close, spy_open = extract_adjusted_ohlc(
        provider, TICKER_SPY, "2011-01-01", request_end
    )
    def_close, def_open = extract_adjusted_ohlc(
        provider, DEF_TICKER, "2011-01-01", request_end
    )
    common_idx = spy_close.index.intersection(def_close.index)
    common_idx = common_idx[
        (common_idx >= max(spy_close.index[0], def_close.index[0]))
        & (common_idx <= min(spy_close.index[-1], def_close.index[-1]))
    ]
    mmth_def = mmth_aligned.reindex(common_idx).ffill()
    mmfi_def = mmfi_aligned.reindex(common_idx).ffill()
    valid = (
        spy_close.reindex(common_idx).notna()
        & spy_open.reindex(common_idx).notna()
        & def_close.reindex(common_idx).notna()
        & def_open.reindex(common_idx).notna()
        & mmth_def.notna()
        & mmfi_def.notna()
    )
    common_idx = common_idx[valid]
    spy_close = spy_close.reindex(common_idx)
    spy_open = spy_open.reindex(common_idx)
    def_close = def_close.reindex(common_idx)
    def_open = def_open.reindex(common_idx)
    mmth_def = mmth_def.reindex(common_idx)
    mmfi_def = mmfi_def.reindex(common_idx)
    print(f"Common window: {common_idx[0]:%Y-%m-%d} to {common_idx[-1]:%Y-%m-%d} "
          f"({len(common_idx)} trading days; USMV starts {def_close.index[0]:%Y-%m-%d})")

    spy_base_win = run_exposure_rule(
        spy_close, mmth_def, threshold=THRESHOLD, low_exposure=0.5, high_exposure=1.0
    )
    spy_os_win = run_mmth_oversold_rule(
        spy_close, spy_open, mmth_def, mmfi_def
    )
    def_no_os = run_mmth_defensive_rule(
        spy_close, spy_open, def_close, def_open, mmth_def, mmfi_def,
        oversold_threshold=-1.0, oversold_asset="spy",
    )
    def_os_spy = run_mmth_defensive_rule(
        spy_close, spy_open, def_close, def_open, mmth_def, mmfi_def,
        oversold_asset="spy",
    )
    def_os_def = run_mmth_defensive_rule(
        spy_close, spy_open, def_close, def_open, mmth_def, mmfi_def,
        oversold_asset="def",
    )

    def_win_rows = [
        metrics_row("S&P 500 MMTH 50/100 (same window, no oversold)", spy_base_win),
        metrics_row("S&P 500 MMTH 50/100 + MMFI protected oversold", spy_os_win),
        metrics_row("Defensive variant: 50% USMV when MMTH<50, else 100% SPY (no oversold)", def_no_os),
        metrics_row("Defensive variant + MMFI protected oversold (buy SPY)", def_os_spy),
        metrics_row("Defensive variant + MMFI protected oversold (buy USMV)", def_os_def),
    ]
    for row, res in zip(def_win_rows[1:5], [spy_os_win, def_no_os, def_os_spy, def_os_def]):
        if "oversold_buys" in res:
            row["Oversold Buys"] = res["oversold_buys"]
            row["Oversold Days"] = res["oversold_days"]
            row["Protect Sales"] = res["protect_sales"]
            row["Max Protected (%)"] = round(res["max_protected_pct"], 2)

    t0_def = def_os_spy["inception"]
    spy_bh_nav = spy_close.loc[t0_def:] / spy_close.loc[t0_def:].iloc[0]
    def_bh_nav = def_close.loc[t0_def:] / def_close.loc[t0_def:].iloc[0]

    def _bh_row(label: str, nav: pd.Series) -> dict:
        s = sr.summarize_series(nav)
        return {
            "Strategy": label,
            "CAGR (%)": s["CAGR (%)"],
            "Ann Vol (%)": s["Ann Vol (%)"],
            "Sharpe": s["Sharpe"],
            "Sortino": s["Sortino"],
            "MDD (%)": s["MDD (%)"],
            "Calmar": s["Calmar"],
            "Turnover (%/yr)": 0.0,
            "Avg Exposure (%)": 100.0,
            "Below Signal Months (%)": np.nan,
            "Regime Switches": 0,
        }

    def_win_rows.append(_bh_row("Buy & hold SPY", spy_bh_nav))
    def_win_rows.append(_bh_row(f"Buy & hold {DEF_TICKER}", def_bh_nav))
    def_win = pd.DataFrame(def_win_rows)
    def_win.to_csv(OUTPUT_DEFENSIVE, index=False)
    print(def_win.to_string(index=False))

    def_fig, def_ax = plt.subplots(figsize=(12, 6.5))
    def_ax.plot(spy_bh_nav.index, spy_bh_nav, label="Buy & hold SPY", color="black", linewidth=1.5)
    def_ax.plot(def_bh_nav.index, def_bh_nav, label=f"Buy & hold {DEF_TICKER}", color="tab:purple", linewidth=1.5)
    def_ax.plot(def_no_os["nav"].index, def_no_os["nav"], label="Defensive variant (no oversold)", color="tab:orange", linewidth=1.2, linestyle="--")
    def_ax.plot(def_os_spy["nav"].index, def_os_spy["nav"], label="Defensive variant + oversold buy SPY", color="tab:blue", linewidth=1.3)
    def_ax.plot(def_os_def["nav"].index, def_os_def["nav"], label=f"Defensive variant + oversold buy {DEF_TICKER}", color="tab:green", linewidth=1.3)
    def_ax.plot(spy_os_win["nav"].index, spy_os_win["nav"], label="S&P 500 + MMTH + oversold", color="tab:red", linewidth=1.0, linestyle=":")
    def_ax.set_title(f"S&P 500 vs defensive ETF variant ({DEF_TICKER}), common window from {t0_def:%Y-%m-%d}")
    def_ax.set_ylabel("NAV (start = 1.0)")
    def_ax.set_yscale("log")
    def_ax.grid(alpha=0.25)
    def_ax.legend(fontsize=8, loc="upper left")
    def_fig.tight_layout()
    def_fig.savefig(OUTPUT_DEFENSIVE_FIG, dpi=150)
    plt.close(def_fig)
    print(f"Saved defensive variant outputs: {OUTPUT_DEFENSIVE}, {OUTPUT_DEFENSIVE_FIG}")

    # ---- Equal-weight XLP/XLU/XLV defensive basket variant (2002-2026) ----
    BASKET = ["XLP", "XLU", "XLV"]
    print("\n=== Equal-weight defensive basket variant (XLP/XLU/XLV when MMTH < 50) ===")
    spy_b_close, spy_b_open = extract_adjusted_ohlc(
        provider, "SPY", sr.PRICE_HISTORY_START, request_end
    )
    basket_closes, basket_opens = {}, {}
    for ticker in BASKET:
        c, o = extract_adjusted_ohlc(
            provider, ticker, sr.PRICE_HISTORY_START, request_end
        )
        basket_closes[ticker] = c
        basket_opens[ticker] = o
    def_close_df = pd.DataFrame(basket_closes)
    def_open_df = pd.DataFrame(basket_opens)
    common_b = spy_b_close.index
    for c in basket_closes.values():
        common_b = common_b.intersection(c.index)
    common_b = common_b.sort_values()
    common_b = common_b[common_b >= mmth_aligned.index[0]]
    mmth_b = mmth_aligned.reindex(common_b).ffill()
    mmfi_b = mmfi_aligned.reindex(common_b).ffill()
    valid_b = (
        spy_b_close.reindex(common_b).notna()
        & spy_b_open.reindex(common_b).notna()
        & def_close_df.reindex(common_b).notna().all(axis=1)
        & def_open_df.reindex(common_b).notna().all(axis=1)
        & mmth_b.notna() & mmfi_b.notna()
    )
    common_b = common_b[valid_b]
    spy_b_close = spy_b_close.reindex(common_b)
    spy_b_open = spy_b_open.reindex(common_b)
    def_close_df = def_close_df.reindex(common_b)
    def_open_df = def_open_df.reindex(common_b)
    mmth_b = mmth_b.reindex(common_b)
    mmfi_b = mmfi_b.reindex(common_b)
    print(f"Common window: {common_b[0]:%Y-%m-%d} to {common_b[-1]:%Y-%m-%d} "
          f"({len(common_b)} trading days)")

    spy_base_b = run_exposure_rule(
        spy_b_close, mmth_b, threshold=THRESHOLD, low_exposure=0.5, high_exposure=1.0
    )
    spy_os_b = run_mmth_oversold_rule(
        spy_b_close, spy_b_open, mmth_b, mmfi_b
    )
    basket_no_os = run_mmth_defensive_basket_rule(
        spy_b_close, spy_b_open, def_close_df, def_open_df, mmth_b, mmfi_b,
        oversold_threshold=-1.0, oversold_asset="spy",
    )
    basket_os_spy = run_mmth_defensive_basket_rule(
        spy_b_close, spy_b_open, def_close_df, def_open_df, mmth_b, mmfi_b,
        oversold_asset="spy",
    )
    basket_os_def = run_mmth_defensive_basket_rule(
        spy_b_close, spy_b_open, def_close_df, def_open_df, mmth_b, mmfi_b,
        oversold_asset="def_basket",
    )
    basket_no_ew_no_os = run_mmth_defensive_basket_rule(
        spy_b_close, spy_b_open, def_close_df, def_open_df, mmth_b, mmfi_b,
        oversold_threshold=-1.0, oversold_asset="spy", rebalance_def_ew=False,
    )
    basket_no_ew_os = run_mmth_defensive_basket_rule(
        spy_b_close, spy_b_open, def_close_df, def_open_df, mmth_b, mmfi_b,
        oversold_asset="spy", rebalance_def_ew=False,
    )

    basket_rows = [
        metrics_row("S&P 500 MMTH 50/100 (same window, no oversold)", spy_base_b),
        metrics_row("S&P 500 MMTH 50/100 + MMFI protected oversold", spy_os_b),
        metrics_row("Defensive basket: 50% EW XLP/XLU/XLV when MMTH<50, else 100% SPY (no oversold)", basket_no_os),
        metrics_row("Defensive basket + MMFI protected oversold (buy SPY)", basket_os_spy),
        metrics_row("Defensive basket + MMFI protected oversold (buy XLP/XLU/XLV)", basket_os_def),
        metrics_row("Defensive basket, NO EW rebalance (no oversold)", basket_no_ew_no_os),
        metrics_row("Defensive basket, NO EW rebalance + MMFI protected oversold (buy SPY)", basket_no_ew_os),
    ]
    for row, res in zip(basket_rows[2:], [basket_no_os, basket_os_spy, basket_os_def, basket_no_ew_no_os, basket_no_ew_os]):
        if "oversold_buys" in res:
            row["Oversold Buys"] = res["oversold_buys"]
            row["Oversold Days"] = res["oversold_days"]
            row["Protect Sales"] = res["protect_sales"]
            row["Max Protected (%)"] = round(res["max_protected_pct"], 2)

    t0_b = basket_os_spy["inception"]
    spy_bh_b = spy_b_close.loc[t0_b:] / spy_b_close.loc[t0_b:].iloc[0]
    ew_rets = pd.concat(
        [def_close_df[c].pct_change(fill_method=None) for c in BASKET], axis=1
    ).mean(axis=1).fillna(0.0)
    ew_nav = (1.0 + ew_rets.loc[t0_b:]).cumprod()
    ew_nav = ew_nav / ew_nav.iloc[0]
    basket_rows.append(_bh_row("Buy & hold SPY", spy_bh_b))
    basket_rows.append(_bh_row("Buy & hold EW XLP/XLU/XLV (daily rebalanced, no fee)", ew_nav))
    basket_df = pd.DataFrame(basket_rows)
    basket_df.to_csv(OUTPUT_DEFENSIVE_BASKET, index=False)
    print(basket_df.to_string(index=False))

    basket_fig, basket_ax = plt.subplots(figsize=(12, 6.5))
    basket_ax.plot(spy_bh_b.index, spy_bh_b, label="Buy & hold SPY", color="black", linewidth=1.5)
    basket_ax.plot(ew_nav.index, ew_nav, label="Buy & hold EW XLP/XLU/XLV", color="tab:purple", linewidth=1.5)
    basket_ax.plot(basket_no_os["nav"].index, basket_no_os["nav"], label="Defensive basket (no oversold)", color="tab:orange", linewidth=1.2, linestyle="--")
    basket_ax.plot(basket_os_spy["nav"].index, basket_os_spy["nav"], label="Defensive basket + oversold buy SPY", color="tab:blue", linewidth=1.3)
    basket_ax.plot(basket_os_def["nav"].index, basket_os_def["nav"], label="Defensive basket + oversold buy XLP/XLU/XLV", color="tab:green", linewidth=1.3)
    basket_ax.plot(spy_os_b["nav"].index, spy_os_b["nav"], label="S&P 500 + MMTH + oversold", color="tab:red", linewidth=1.0, linestyle=":")
    basket_ax.plot(basket_no_ew_os["nav"].index, basket_no_ew_os["nav"], label="Defensive basket NO EW rebal + oversold", color="tab:cyan", linewidth=1.2, linestyle="--")
    basket_ax.set_title("S&P 500 vs equal-weight defensive basket (XLP/XLU/XLV), 2002-2026")
    basket_ax.set_ylabel("NAV (start = 1.0)")
    basket_ax.set_yscale("log")
    basket_ax.grid(alpha=0.25)
    basket_ax.legend(fontsize=8, loc="upper left")
    basket_fig.tight_layout()
    basket_fig.savefig(OUTPUT_DEFENSIVE_BASKET_FIG, dpi=150)
    plt.close(basket_fig)
    print(f"Saved defensive basket outputs: {OUTPUT_DEFENSIVE_BASKET}, {OUTPUT_DEFENSIVE_BASKET_FIG}")

    # ---- NAV plot ----
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.plot(bench_nav.index, bench_nav, label="Buy & hold ^GSPC", color="black", linewidth=1.6)
    ax.plot(res_50["nav"].index, res_50["nav"], label="MMTH<50: 50%, else 100%", color="tab:blue", linewidth=1.4)
    ax.plot(res_0["nav"].index, res_0["nav"], label="MMTH<50: 0%, else 100%", color="tab:orange", linewidth=1.2)
    ax.plot(res_sma0["nav"].index, res_sma0["nav"], label="SMA200: 0% below, 100% above", color="tab:purple", linewidth=1.2, linestyle=":")
    ax.plot(res_sma50["nav"].index, res_sma50["nav"], label="SMA200: 50% below, 100% above", color="tab:brown", linewidth=1.2, linestyle="-.")
    ax.plot(res_over_protected["nav"].index, res_over_protected["nav"], label="MMTH + MMFI<10 10% protected sleeve", color="tab:cyan", linewidth=1.2, linestyle="--")
    ax.plot(res_over_protected_cash["nav"].index, res_over_protected_cash["nav"], label="MMTH<50 100% cash + MMFI protected oversold", color="tab:olive", linewidth=1.1, linestyle=":")
    ax.plot(res_50_const["nav"].index, res_50_const["nav"], label="Constant 50/50", color="tab:gray", linewidth=1.2, linestyle="--")
    ax.set_title("S&P 500: MMTH regime exposure vs buy-and-hold (monthly, net of 0.1%/leg fee)")
    ax.set_ylabel("NAV (start = 1.0)")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG, dpi=150)
    plt.close(fig)
    print(f"\nSaved outputs: {OUTPUT_RESULTS}, {OUTPUT_GRID}, {OUTPUT_SIG}, {OUTPUT_OOS}, {OUTPUT_DEFENSIVE}, {OUTPUT_DEFENSIVE_FIG}, {OUTPUT_DEFENSIVE_BASKET}, {OUTPUT_DEFENSIVE_BASKET_FIG}, {OUTPUT_FIG}")


if __name__ == "__main__":
    main()
