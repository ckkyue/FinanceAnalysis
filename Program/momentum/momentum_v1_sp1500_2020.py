"""2020+ SP1500 test of the stock-selection strategy in Program/notebooks/momentum_v1.ipynb.

Universe/filters:
  * point-in-time SP1500, monthly rebalance
  * market cap > $1B (shares-outstanding * raw Close, 45-day reporting lag)
  * EPS_thisY_growth > 0 (trailing 4 quarters vs prior 4 quarters, 45-day lag)

Selection (adapted from momentum_v1.ipynb):
  * 252d/21d momentum, 60d volatility, beta-adjusted idio momentum,
    weekly-return z-score (|z| <= 2), Ward clustering on 126d correlation,
    vol-adjusted momentum ranking.
  * Three configs: hca (one per cluster, cluster cap 40%),
    nohca_cap40 (max 2 per cluster, cluster cap 40%),
    nohca_nocap (inverse-vol weights, no cluster cap).
  * 5 stocks, inverse-vol target weights, CVXPY cluster cap where used.
  * Monthly close-to-close returns, 0.1% transaction fee.
Primitive approximation: MMTH/EWMA-vol overlay and stop-loss are not applied.
"""
from __future__ import annotations

import glob
import math
import sys
from collections import defaultdict
from pathlib import Path

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Program" / "constituents"))
sys.path.insert(0, str(ROOT / "Program" / "momentum"))
import sp1500_dead_stocks as dead_mod  # noqa: E402
import momentum_12_1 as base  # noqa: E402
import minervini_sp1500 as msp  # noqa: E402
import momentum_hrp5_eps_2020 as mhe  # noqa: E402
import fundamental_coverage as fc  # noqa: E402
import results_store as store  # noqa: E402

START_DATE = pd.Timestamp("2020-01-31")
FUND_LAG_DAYS = 45
MIN_MARKET_CAP = 1_000_000_000.0
TOP_N = 5
N_CLUSTERS = 5
FEE_RATE = 0.001
RF = 0.03
BASE_CONFIGS = [
    ("MV1_HCA", True, 0.4),
    ("MV1_NoHCA_Cap40", False, 0.4),
    ("MV1_NoHCA_NoCap", False, None),
]
IDIO_CONFIGS = [
    ("MV1_Idio_HCA", True, 0.4),
    ("MV1_Idio_NoHCA_Cap40", False, 0.4),
    ("MV1_Idio_NoHCA_NoCap", False, None),
]
CONFIGS = BASE_CONFIGS + IDIO_CONFIGS
MODES = [mode for mode, _, _ in CONFIGS]


def select_portfolio(df: pd.DataFrame, use_hca: bool, cluster_cap: float | None,
                     rank_col: str = "Vol-adj Momentum"):
    """Adapted from momentum_v1.select_top_stocks_with_weights."""
    if df.empty:
        return pd.DataFrame()
    d = df.sort_values(rank_col, ascending=False).copy()
    d["Intra-cluster Rank"] = d.groupby("Cluster").cumcount()
    if use_hca:
        top = d.sort_values(
            by=["Intra-cluster Rank", rank_col], ascending=[True, False]
        ).head(TOP_N)
    else:
        max_per_cluster = math.ceil(TOP_N * (cluster_cap if cluster_cap else 1.0))
        top = d[d["Intra-cluster Rank"] < max_per_cluster].head(TOP_N)
    if top.empty:
        return pd.DataFrame()
    vol = top["Volatility"].astype(float).replace(0.0, np.nan)
    if vol.isna().any():
        vol = vol.fillna(vol.median())
    if vol.isna().any() or vol.empty:
        target = pd.Series(1.0 / len(top), index=top["Stock"].values)
    else:
        inv = 1.0 / vol.values
        target = pd.Series(inv / inv.sum(), index=top["Stock"].values)

    weights = target.values.astype(float)
    if cluster_cap is not None:
        clusters = top["Cluster"].values
        unique_clusters = np.unique(clusters)
        if len(unique_clusters) * cluster_cap >= 1.0:
            n = len(top)
            w = cp.Variable(n)
            constraints = [cp.sum(w) == 1.0, w >= 0]
            for cl in unique_clusters:
                idx = [i for i, cval in enumerate(clusters) if cval == cl]
                constraints.append(cp.sum(w[idx]) <= cluster_cap)
            prob = cp.Problem(cp.Minimize(cp.sum_squares(w - target.values)), constraints)
            try:
                prob.solve(solver=cp.OSQP)
                if w.value is not None:
                    weights = np.asarray(w.value, dtype=float)
                    weights = weights / weights.sum()
            except Exception:
                weights = target.values.astype(float)

    return pd.DataFrame({
        "Cluster": top["Cluster"].values,
        "Stock": top["Stock"].values,
        "Volatility": top["Volatility"].values,
        "Vol-adj Momentum": top["Vol-adj Momentum"].values,
        "Z-Score": top["Z-Score"].values,
        "Weight": weights,
    }).reset_index(drop=True)


def load_tv_series(pattern: str) -> pd.Series:
    files = sorted(glob.glob(str(ROOT / pattern)))
    if not files:
        raise FileNotFoundError(pattern)
    df = pd.read_csv(files[-1], parse_dates=["Datetime"])
    s = pd.to_numeric(df["Close"], errors="coerce")
    s.index = pd.to_datetime(df["Datetime"])
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def apply_mmth_mmfi_overlay(base_equity: pd.Series, months: pd.DatetimeIndex,
                            mmth: pd.Series, mmfi: pd.Series,
                            fee_rate: float = FEE_RATE) -> pd.Series:
    """Apply monthly approximation of MMTH/MMFI rule from sp500_mmth_test.

    MMTH < 50 -> 50% momentum + 50% cash, else 100% momentum.
    MMFI < 10 at month-end -> add a 10% protected momentum sleeve from cash
    (if room); sell it only when MMFI > 50 at a month-end.
    """
    mom_rets = base_equity.pct_change().fillna(0.0)
    rf_month = (1.0 + RF) ** (1.0 / 12.0) - 1.0
    out = pd.Series(index=months, dtype=float)
    nav = 1.0
    out.loc[months[0]] = nav
    protect = 0.0
    prev_total = None
    for k, t in enumerate(months[:-1]):
        hist_mmth = mmth.loc[:t]
        hist_mmfi = mmfi.loc[:t]
        mmth_val = float(hist_mmth.iloc[-1]) if len(hist_mmth) else np.nan
        mmfi_val = float(hist_mmfi.iloc[-1]) if len(hist_mmfi) else np.nan
        if np.isfinite(mmfi_val) and mmfi_val > 50.0:
            protect = 0.0
        base_e = 0.5 if (not np.isfinite(mmth_val) or mmth_val < 50.0) else 1.0
        if protect == 0.0 and np.isfinite(mmfi_val) and mmfi_val < 10.0:
            protect = min(0.10, max(0.0, 1.0 - base_e))
        base_w = min(base_e, max(0.0, 1.0 - protect))
        total_w = base_w + protect
        cash_w = max(0.0, 1.0 - total_w)
        if prev_total is not None and fee_rate > 0:
            nav *= (1.0 - fee_rate * abs(total_w - prev_total))
        prev_total = total_w
        r_next = float(mom_rets.loc[months[k + 1]])
        growth = total_w * (1.0 + r_next) + cash_w * (1.0 + rf_month)
        nav *= growth
        out.loc[months[k + 1]] = nav
    return out


def compute_daily_metrics(nav_series: pd.Series) -> dict:
    rets = nav_series.pct_change().dropna()
    total_return = nav_series.iloc[-1] / nav_series.iloc[0] - 1.0
    years = (nav_series.index[-1] - nav_series.index[0]).days / 365.25
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 else np.nan
    vol = rets.std(ddof=1) * np.sqrt(252)
    sharpe = (cagr - RF) / vol if vol > 0 else np.nan
    dd = nav_series / nav_series.cummax() - 1.0
    mdd = dd.min()
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan
    return {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Max Drawdown": mdd,
        "Calmar": calmar,
        "Final NAV": nav_series.iloc[-1],
    }


def apply_mmth_mmfi_overlay_daily(base_equity: pd.Series, months: pd.DatetimeIndex,
                                  mmth: pd.Series, mmfi: pd.Series,
                                  fee_rate: float = FEE_RATE) -> pd.Series:
    """MMTH monthly exposure + daily MMFI oversold protected-sleeve rule.

    - Base exposure set at month-end: MMTH < 50 -> 50% momentum/50% cash, else 100%.
    - Daily MMFI close < 10 (first day of each episode) -> buy next day an extra
      10% protected momentum sleeve from cash (total exposure capped at 100%).
    - Protected sleeve is not sold at normal monthly rebalances; sold only when
      MMFI > 50 at a month-end rebalance.
    """
    trading_days = base_equity.index
    base_rets = base_equity.pct_change().fillna(0.0).to_numpy(dtype=float)
    rf_daily = (1.0 + RF) ** (1.0 / 252.0) - 1.0
    mmth_d = mmth.reindex(trading_days).ffill()
    mmfi_d = mmfi.reindex(trading_days).ffill()

    def map_day(t: pd.Timestamp):
        idx = trading_days.searchsorted(pd.Timestamp(t), side="right") - 1
        return trading_days[max(idx, 0)]

    month_rebalance_days = {map_day(t) for t in months[1:-1]}
    out = pd.Series(index=trading_days, dtype=float)
    nav = 1.0
    out.iloc[0] = 1.0

    first_mmth = float(mmth_d.iloc[0]) if len(mmth_d) and np.isfinite(mmth_d.iloc[0]) else np.nan
    base_w = 0.5 if (not np.isfinite(first_mmth) or first_mmth < 50.0) else 1.0
    protect_w = 0.0
    cash_w = 1.0 - base_w
    active_episode = False
    pending_buy = False

    def check_mmfi_signal(d):
        nonlocal active_episode, pending_buy
        val = float(mmfi_d.loc[d]) if d in mmfi_d.index and np.isfinite(mmfi_d.loc[d]) else np.nan
        if not np.isfinite(val):
            return
        if val < 10.0:
            if not active_episode:
                active_episode = True
                pending_buy = True
        elif val >= 10.0:
            active_episode = False

    # Signal at first day close (buy executes at start of next trading day).
    check_mmfi_signal(trading_days[0])

    for pos in range(1, len(trading_days)):
        d = trading_days[pos]
        # Execute pending MMFI protected-sleeve buy before today's return.
        if pending_buy:
            current_risky = base_w + protect_w
            buy = min(0.10, max(0.0, cash_w), max(0.0, 1.0 - current_risky))
            if buy > 1e-12:
                fee_frac = fee_rate * buy
                nav *= (1.0 - fee_frac)
                base_w = base_w / (1.0 - fee_frac)
                protect_w = (protect_w + buy) / (1.0 - fee_frac)
                cash_w = (cash_w - buy - fee_frac) / (1.0 - fee_frac)
            pending_buy = False

        # Daily close-to-close return.
        r = base_rets[pos]
        growth = (base_w + protect_w) * (1.0 + r) + cash_w * (1.0 + rf_daily)
        nav *= growth
        if growth > 0:
            base_w = base_w * (1.0 + r) / growth
            protect_w = protect_w * (1.0 + r) / growth
            cash_w = cash_w * (1.0 + rf_daily) / growth
        out.loc[d] = nav

        # Monthly rebalance at close.
        if d in month_rebalance_days:
            mmfi_val = float(mmfi_d.loc[d]) if d in mmfi_d.index and np.isfinite(mmfi_d.loc[d]) else np.nan
            if protect_w > 1e-12 and np.isfinite(mmfi_val) and mmfi_val > 50.0:
                sell_w = protect_w
                fee_frac = fee_rate * sell_w
                nav *= (1.0 - fee_frac)
                base_w = base_w / (1.0 - fee_frac)
                cash_w = (cash_w + sell_w - fee_frac) / (1.0 - fee_frac)
                protect_w = 0.0
            mmth_val = float(mmth_d.loc[d]) if d in mmth_d.index and np.isfinite(mmth_d.loc[d]) else np.nan
            target_e = 0.5 if (not np.isfinite(mmth_val) or mmth_val < 50.0) else 1.0
            target_base = min(target_e, max(0.0, 1.0 - protect_w))
            target_cash = max(0.0, 1.0 - protect_w - target_base)
            turnover = 0.5 * (abs(target_base - base_w) + abs(target_cash - cash_w))
            if turnover > 0 and fee_rate > 0:
                nav *= (1.0 - 2.0 * fee_rate * turnover)
            base_w, cash_w = target_base, target_cash

        # Daily MMFI signal at close -> buy at next day's open (approximated next day start).
        check_mmfi_signal(d)

    return out


def tech_monthly(ohlc, monthly_index: pd.DatetimeIndex) -> pd.Series:
    """Close > SMA50 > SMA200 at month-end, computed on daily raw Close."""
    close = ohlc[0].dropna()
    if len(close) < 2:
        return pd.Series(index=monthly_index, dtype=bool)
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    cond = (close > sma50) & (sma50 > sma200)
    return cond.resample("ME").last().reindex(monthly_index).fillna(False)


def main() -> None:
    snaps = dead_mod.read_snapshots(dead_mod.INPUT_FILE)
    snaps["Ticker"] = snaps.apply(dead_mod.recover_ticker, axis=1)
    snaps["security_key"] = snaps.apply(dead_mod.security_key, axis=1)
    snaps["snapshot_date"] = pd.to_datetime(snaps["snapshot_date"])

    keys_universe = set(snaps.loc[snaps["snapshot_date"] >= START_DATE, "security_key"])
    meta = {}
    for key, group in snaps.groupby("security_key", sort=False):
        if key not in keys_universe:
            continue
        group = group.sort_values("snapshot_date")
        meta[key] = {
            "Ticker": dead_mod.last_nonempty(group["Ticker"]),
            "Bloomberg Name": dead_mod.last_nonempty(group["Bloomberg Name"]),
            "Company Name": dead_mod.last_nonempty(group["Company Name"]),
            "ISIN": dead_mod.last_nonempty(group["ISIN"]),
            "tickers": list(dict.fromkeys(t.strip() for t in group["Ticker"].astype(str) if t.strip())),
            "bbg_names": list(dict.fromkeys(t.strip() for t in group["Bloomberg Name"].astype(str) if t.strip())),
            "isins": list(dict.fromkeys(t.strip() for t in group["ISIN"].astype(str) if t.strip())),
        }
    print(f"2020+ unique securities: {len(meta):,}", flush=True)

    original_index = base.build_parquet_index(base.PARQUET_DIR)
    bloomberg_index = base.build_parquet_index(base.BLOOMBERG_DIR)
    bench_path = original_index.get("^GSPC")
    if bench_path is None:
        raise FileNotFoundError("^GSPC")
    benchmark_daily = base.read_adjusted_series(bench_path, ["Adj Close", "Close"])
    if benchmark_daily is None:
        raise ValueError("^GSPC")
    benchmark_daily = benchmark_daily[~benchmark_daily.index.duplicated(keep="last")].sort_index()

    spy_path = original_index.get("SPY")
    qqq_path = original_index.get("QQQ")
    spy_series = base.read_adjusted_series(spy_path, ["Adj Close", "Close"])
    qqq_series = base.read_adjusted_series(qqq_path, ["Adj Close", "Close"])

    last_limit = min(benchmark_daily.index.max(), spy_series.index.max(), qqq_series.index.max())
    end_period = last_limit.to_period("M")
    if last_limit < (last_limit + pd.offsets.MonthEnd(0)):
        end_period -= 1
    end_month = end_period.to_timestamp(how="end").normalize()
    monthly_index = pd.date_range(
        start=(START_DATE - pd.DateOffset(months=13)), end=end_month, freq="ME"
    )
    months = monthly_index[monthly_index >= START_DATE]
    calendar = benchmark_daily.loc[:end_month].index
    calendar = calendar[calendar >= START_DATE - pd.DateOffset(years=2)]
    print(f"Backtest period: {months[0].date()} to {months[-1].date()} ({len(months)} months)", flush=True)

    daily_price_dict = {}
    raw_close_cols = {}
    tech_cols = {}
    skipped = defaultdict(int)
    for n, (key, info) in enumerate(meta.items(), 1):
        series = ohlc = None
        for ticker in reversed(info["tickers"]):
            path = original_index.get(dead_mod.normalize_ticker(ticker))
            if path is not None:
                cand, cand_ohlc, _ = msp.read_daily(path, ["Adj Close", "Close"])
                if cand is not None:
                    series, ohlc = cand, cand_ohlc
                    break
        if series is None:
            for bkey in base.bbg_key_candidates(info["bbg_names"], info["isins"]):
                path = bloomberg_index.get(bkey)
                if path is not None:
                    cand, cand_ohlc, _ = msp.read_daily(path, ["Total Return", "Close"])
                    if cand is not None:
                        series, ohlc = cand, cand_ohlc
                        break
        if series is None:
            skipped["no_price_data"] += 1
            continue
        if len(series) < 2:
            skipped["one_row_only" if len(series) == 1 else "too_few_rows"] += 1
            continue
        if (series <= 0).any():
            skipped["non_positive_price"] += 1
            continue
        daily_abs = series.pct_change().replace([np.inf, -np.inf], np.nan).abs()
        if daily_abs.max() > base.MAX_ABS_DAILY_RETURN:
            skipped["extreme_daily_return"] += 1
            continue
        s_trim = series.loc[:end_month]
        if s_trim.empty:
            skipped["no_monthly_data"] += 1
            continue
        daily_price_dict[key] = s_trim.reindex(calendar).ffill(limit=5)
        raw_close_cols[key] = ohlc[0].resample("ME").last().reindex(monthly_index)
        tech_cols[key] = tech_monthly(ohlc, monthly_index)
        if n % 500 == 0:
            print(f"  loaded {n:,}/{len(meta):,} securities", flush=True)

    daily_prices = pd.DataFrame(daily_price_dict).sort_index()
    monthly_prices = daily_prices.resample("ME").last().reindex(monthly_index)
    raw_closes = pd.DataFrame(raw_close_cols).reindex(index=monthly_index, columns=monthly_prices.columns)
    monthly_tech = pd.DataFrame(tech_cols).reindex(index=monthly_index, columns=monthly_prices.columns).fillna(False)
    monthly_returns = monthly_prices.pct_change(fill_method=None)
    print(f"Loaded: {len(monthly_prices.columns):,}; skipped={dict(skipped)}; daily={daily_prices.shape}", flush=True)

    print("Loading EPS / shares fundamentals...", flush=True)
    fund_files = fc.load_fundamental_tickers()
    eps_series, shares_series = mhe.load_fundamentals_for_screen(meta, fund_files)
    print(f"Securities with EPS: {len(eps_series):,}/{len(meta):,}; shares: {len(shares_series):,}/{len(meta):,}", flush=True)

    members_by_date = {pd.Timestamp(d): set(g["security_key"]) for d, g in snaps.groupby("snapshot_date")}
    snap_dates = np.array(sorted(members_by_date), dtype="datetime64[ns]")

    def members_at(t: pd.Timestamp) -> set[str]:
        idx = np.searchsorted(snap_dates, np.datetime64(t), side="right") - 1
        if idx < 0:
            return set()
        return members_by_date[pd.Timestamp(snap_dates[idx])]

    bench_ret_daily = benchmark_daily.pct_change(fill_method=None)
    funnel = {k: [] for k in ["members", "cap", "eps", "tech", "valid_price", "zfilter", "selected"]}
    trading_days = daily_prices.index

    def last_trading_day(t: pd.Timestamp):
        idx = trading_days.searchsorted(pd.Timestamp(t), side="right") - 1
        return trading_days[max(idx, 0)]

    def select_for_date(t: pd.Timestamp):
        empty = {mode: pd.DataFrame() for mode in MODES}
        members = [m for m in members_at(t) if m in monthly_prices.columns]
        funnel["members"].append(len(members))
        pos = monthly_index.get_loc(t)
        cap_ok, eps_ok = set(), set()
        for m in members:
            sh = mhe.shares_at(shares_series.get(m), t)
            px = float(raw_closes.iloc[pos].get(m, np.nan))
            if np.isfinite(sh) and np.isfinite(px) and px > 0 and sh * 1e6 * px >= MIN_MARKET_CAP:
                cap_ok.add(m)
            g = mhe.eps_growth_at(eps_series.get(m), t)
            if np.isfinite(g) and g > 0:
                eps_ok.add(m)
        funnel["cap"].append(len(cap_ok))
        funnel["eps"].append(len(eps_ok))
        tech_row = monthly_tech.iloc[pos]
        tech_ok = {m for m in (cap_ok & eps_ok) if bool(tech_row.get(m, False))}
        funnel["tech"].append(len(tech_ok))
        universe = sorted(tech_ok)
        hist_to_t = daily_prices.loc[:t]
        if hist_to_t.empty:
            universe = []
        else:
            nonna = hist_to_t.tail(300).notna().sum()
            universe = [m for m in universe if int(nonna.get(m, 0)) >= 252]
        funnel["valid_price"].append(len(universe))
        if len(universe) < 2:
            funnel["zfilter"].append(0)
            return empty
        prices253 = hist_to_t.tail(253)[universe]
        if len(prices253) < 252:
            funnel["zfilter"].append(0)
            return empty
        momentum = prices253.iloc[-21] / prices253.iloc[-252] - 1.0
        vol = prices253.pct_change(fill_method=None).tail(60).std(ddof=1)
        ret253 = prices253.pct_change(fill_method=None)
        bench_window = benchmark_daily.reindex(prices253.index).ffill()
        bench_ret_w = bench_window.pct_change(fill_method=None)
        x = bench_ret_w.to_numpy(dtype=float)
        y = ret253.to_numpy(dtype=float)
        x_mean = np.nanmean(x)
        y_mean = np.nanmean(y, axis=0)
        denom = np.nanvar(x, ddof=1)
        if np.isfinite(denom) and denom > 0:
            cov = np.nanmean((y - y_mean[None, :]) * (x[:, None] - x_mean), axis=0)
            n_valid = np.sum(np.isfinite(y) & np.isfinite(x)[:, None], axis=0)
            cov *= n_valid / np.maximum(n_valid - 1, 1)
            beta = pd.Series(cov / denom, index=universe)
        else:
            beta = pd.Series(np.nan, index=universe)
        bench_return = float(bench_window.iloc[-21] / bench_window.iloc[-252] - 1.0)
        idio = momentum - beta.reindex(universe) * bench_return
        tail258 = hist_to_t.tail(258)[universe].iloc[::-1].iloc[::5].iloc[::-1]
        weekly = tail258.pct_change(fill_method=None).dropna(how="all")
        if len(weekly) >= 3:
            hist_w = weekly.iloc[:-1]
            recent = weekly.iloc[-1]
            z = (recent - hist_w.mean()) / hist_w.std(ddof=1)
            z = z.replace([np.inf, -np.inf], np.nan).dropna()
        else:
            z = pd.Series(dtype=float)
        prices126 = hist_to_t.tail(126)[universe]
        rets126 = prices126.pct_change(fill_method=None)
        corr = rets126.corr().fillna(0.0)
        if len(corr) >= 2:
            dist_arr = np.sqrt(np.clip(2.0 * (1.0 - corr.to_numpy(dtype=float)), 0.0, None)).copy()
            np.fill_diagonal(dist_arr, 0.0)
            dist_arr = 0.5 * (dist_arr + dist_arr.T)
            dist = pd.DataFrame(dist_arr, index=corr.index, columns=corr.columns)
            try:
                link = linkage(squareform(dist, checks=False), method="ward")
                labels = fcluster(link, t=N_CLUSTERS, criterion="maxclust")
                cluster_map = pd.Series(labels, index=corr.columns)
            except Exception:
                cluster_map = pd.Series(1, index=corr.columns)
        else:
            cluster_map = pd.Series(1, index=corr.columns)
        df_all = pd.DataFrame({
            "Stock": universe,
            "Cluster": cluster_map.reindex(universe).fillna(1).astype(int).values,
            "Momentum": momentum.reindex(universe).values,
            "Volatility": vol.reindex(universe).values,
            "Idio Momentum": idio.reindex(universe).values,
            "Z-Score": z.reindex(universe).values,
        }).dropna(subset=["Momentum", "Volatility", "Idio Momentum", "Z-Score"])
        df_all = df_all[(df_all["Volatility"] > 0)]
        df_all["Vol-adj Momentum"] = df_all["Momentum"] / df_all["Volatility"]
        df_all["Vol-adj Idio Momentum"] = df_all["Idio Momentum"] / df_all["Volatility"]
        df_filtered = df_all[np.abs(df_all["Z-Score"]) <= 2.0].copy()
        funnel["zfilter"].append(len(df_filtered))
        if df_filtered.empty:
            return empty
        selected = {}
        for mode, use_hca, cap in CONFIGS:
            rank_col = "Vol-adj Idio Momentum" if "Idio" in mode else "Vol-adj Momentum"
            port = select_portfolio(df_filtered, use_hca, cap, rank_col=rank_col)
            selected[mode] = port
            funnel["selected"].append(len(port))
        return selected

    daily_returns = daily_prices.pct_change(fill_method=None)
    rebalance_dates = months[:-1]
    start_all = last_trading_day(months[0])
    end_all = last_trading_day(months[-1])
    daily_index = trading_days[(trading_days >= start_all) & (trading_days <= end_all)]
    equity = {mode: pd.Series(index=daily_index, dtype=float) for mode in MODES}
    nav = {mode: 1.0 for mode in MODES}
    weights_live = {mode: pd.Series(dtype=float) for mode in MODES}
    holdings_latest = {}
    latest_date = None
    holdings_history_rows = []

    def record_holdings(selected_by_mode, t_signal):
        for mode, dfp in selected_by_mode.items():
            if dfp is None or dfp.empty:
                continue
            for _, r in dfp.iterrows():
                key = str(r["Stock"])
                info = meta.get(key, {})
                holdings_history_rows.append({
                    "Date": t_signal,
                    "Strategy": mode,
                    "Ticker": info.get("Ticker", key),
                    "Company Name": info.get("Company Name", ""),
                    "Weight": float(r["Weight"]),
                })

    for k, t in enumerate(rebalance_dates):
        selected_by_mode = select_for_date(t)
        start_day = last_trading_day(t)
        end_day = last_trading_day(months[k + 1])

        for mode, _, _ in CONFIGS:
            port = selected_by_mode.get(mode, pd.DataFrame())
            if port.empty:
                target = pd.Series(dtype=float)
            else:
                target = pd.Series(port["Weight"].values, index=port["Stock"].values, dtype=float)
            all_keys = weights_live[mode].index.union(target.index)
            delta = target.reindex(all_keys, fill_value=0.0) - weights_live[mode].reindex(all_keys, fill_value=0.0)
            nav[mode] *= (1.0 - FEE_RATE * float(delta.abs().sum()))
            equity[mode].loc[start_day] = 1.0 if k == 0 else nav[mode]
            weights_live[mode] = target
        holdings_latest = selected_by_mode
        latest_date = start_day
        record_holdings(selected_by_mode, t)

        days = trading_days[(trading_days > start_day) & (trading_days <= end_day)]
        for d in days:
            r_all = daily_returns.loc[d]
            for mode, _, _ in CONFIGS:
                w = weights_live[mode]
                if w.empty:
                    growth = 1.0
                else:
                    r = r_all.reindex(w.index).fillna(0.0).to_numpy(dtype=float)
                    gross = float(np.dot(w.to_numpy(dtype=float), 1.0 + r))
                    growth = gross if np.isfinite(gross) and gross > 0 else 1.0
                    if gross > 0:
                        weights_live[mode] = w * (1.0 + r) / gross
                nav[mode] *= growth
                equity[mode].loc[d] = nav[mode]
        if (k + 1) % 20 == 0:
            print(f"  processed {k + 1}/{len(rebalance_dates)} months (daily)", flush=True)

    # Latest completed month-end signal (current holdings); no next-month return required.
    latest_signal = select_for_date(months[-1])
    if latest_signal and any((dfp is not None and not dfp.empty) for dfp in latest_signal.values()):
        holdings_latest = latest_signal
        latest_date = last_trading_day(months[-1])
        record_holdings(latest_signal, months[-1])
        print(f"Latest signal rebalance: {latest_date.date()}", flush=True)

    equity_df = pd.DataFrame({mode: equity[mode] for mode in MODES}, index=daily_index)
    for name, series in [("SPY", spy_series), ("QQQ", qqq_series)]:
        b = series.reindex(daily_index).ffill()
        equity_df[f"{name}_2020"] = b / b.iloc[0]
    mmth = load_tv_series("Price data/MMTH_*.csv")
    mmfi = load_tv_series("Price data/MMFI_*.csv")
    for mode in MODES:
        equity_df[f"{mode}_MMTH"] = apply_mmth_mmfi_overlay_daily(
            equity_df[mode], months, mmth, mmfi
        )
    metrics = pd.DataFrame([
        {"Portfolio": col, **compute_daily_metrics(equity_df[col])}
        for col in equity_df.columns
    ])
    print("\nMetrics (daily returns, annualized sqrt(252)):")
    print(metrics.to_string(index=False))
    print("\nFilter funnel (monthly min/median/max):")
    for name, vals in funnel.items():
        if vals:
            print(f"  {name}: {min(vals)}/{int(np.median(vals))}/{max(vals)}")
    if holdings_latest:
        print(f"\nLatest rebalance {latest_date.date()}:")
        for mode in MODES:
            dfp = holdings_latest.get(mode)
            if dfp is not None and not dfp.empty:
                print(f"  {mode}: " + ", ".join(f"{r['Stock']}({r['Weight']:.0%})" for _, r in dfp.iterrows()))

    holdings_rows = []
    if latest_date is not None:
        for mode, dfp in holdings_latest.items():
            if dfp is None or dfp.empty:
                continue
            for _, r in dfp.iterrows():
                key = str(r["Stock"])
                info = meta.get(key, {})
                holdings_rows.append({
                    "Strategy": mode,
                    "Side": "Long",
                    "Ticker": info.get("Ticker", key),
                    "Bloomberg Name": info.get("Bloomberg Name", ""),
                    "Company Name": info.get("Company Name", ""),
                    "ISIN": info.get("ISIN", ""),
                    "Weight": float(r["Weight"]),
                    "Momentum": float(r["Vol-adj Momentum"]) if pd.notna(r.get("Vol-adj Momentum")) else np.nan,
                    "Rebalance Date": latest_date.date().isoformat(),
                })
    holdings_df = pd.DataFrame(holdings_rows)

    # Recent-year holdings diagnostic for cyber-security names.
    hist = pd.DataFrame(holdings_history_rows)
    if not hist.empty:
        recent = hist[hist["Date"] >= pd.Timestamp("2025-11-30")].copy()
        terms = ["TECHNOLOGY", "CYBER", "SECURITY", "SOFTWARE", "CLOUD", "NETWORK", "DATA"]
        recent["Cyber-related"] = recent["Company Name"].str.upper().apply(lambda s: any(t in s for t in terms))
        print("\nRecent-year (2025-11-30+) distinct MV1 holdings:")
        for mode in MODES:
            sub = recent[recent["Strategy"] == mode]
            if sub.empty:
                continue
            uniq = sub.groupby(["Ticker", "Company Name"]).size().reset_index(name="months")
            print(f"  {mode}: " + ", ".join(f"{r['Ticker']}({r['Company Name']})" for _, r in uniq.iterrows()))

    # Remove old monthly MV1 columns from the monthly consolidated equity file; daily MV1 is separate.
    store.OUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly_equity_file = store.OUT_DIR / "equity_curves.csv"
    if monthly_equity_file.exists():
        old_eq = pd.read_csv(monthly_equity_file, index_col=0, parse_dates=True)
        drop_cols = [c for c in equity_df.columns if c in old_eq.columns]
        if drop_cols:
            old_eq = old_eq.drop(columns=drop_cols)
            old_eq.index.name = "Date"
            old_eq.to_csv(monthly_equity_file)

    # Upsert metrics/holdings (helper regenerates monthly_performance.png from monthly equity file).
    store.upsert_results(metrics, None, holdings_df)
    daily_eq_path = store.OUT_DIR / "momentum_v1_sp1500_2020_daily_equity.csv"
    equity_df.to_csv(daily_eq_path, index_label="Date")

    # Dedicated daily 2-panel plot for Momentum-v1 variants.
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    for col in equity_df.columns:
        lw = 1.8 if col in {"SPY_2020", "QQQ_2020"} else 1.0
        ax1.plot(equity_df.index, equity_df[col], label=col, lw=lw)
        dd = equity_df[col] / equity_df[col].cummax() - 1.0
        ax2.plot(equity_df.index, dd, lw=0.9, label=col)
    ax1.set_title("Momentum-v1 SP1500 (2020+) - DAILY returns: baseline, MMTH/MMFI overlay, Vol-adj Idio Momentum")
    ax1.set_ylabel("Growth of $1")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7, ncol=2)
    ax2.set_ylabel("Drawdown")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig_path = store.OUT_DIR / "momentum_v1_sp1500_2020.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved daily equity to {daily_eq_path}; chart={fig_path}")


if __name__ == "__main__":
    main()
