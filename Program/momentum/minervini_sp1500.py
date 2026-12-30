"""SP1500 Minervini / RS / momentum filter tests, consolidated outputs.

Strategies (monthly rebalance, long-only, equal-weight, 0.1% fee per transaction):
  Minervini_Tech        : conds_tech only (no ADV)
  Minervini_ADV         : conds_tech + ADV60 >= $10m
  CondsTech_RS90        : conds_tech + ADV + RS >= 90 (all passing)
  CondsTech_MomTop10    : conds_tech + ADV, top 10% by 12-1 momentum
  CondsTech_MomTop150   : conds_tech + ADV, top 150 by 12-1 momentum
  RS90_MomTop150        : ADV + RS >= 90, top 150 by 12-1 momentum (all if <150)

conds_tech: Close > 50MA > 200MA, 200MA slope > 0, Close >= 1.25*52w low,
Close >= 0.75*52w high. RS is the 12-0 return percentile rank (screener proxy).
"""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Program" / "constituents"))
sys.path.insert(0, str(ROOT / "Program" / "momentum"))
import sp1500_dead_stocks as dead_mod  # noqa: E402
import momentum_12_1 as base  # noqa: E402
import results_store as store  # noqa: E402

INPUT_FILE = base.INPUT_FILE
PARQUET_DIR = base.PARQUET_DIR
BLOOMBERG_DIR = base.BLOOMBERG_DIR
ADV_MIN = 10_000_000.0
FEE_RATE = 0.001
RF = 0.03
STRATEGIES = [
    "Minervini_Tech",
    "Minervini_ADV",
    "CondsTech_RS90",
    "CondsTech_MomTop10",
    "CondsTech_MomTop150",
    "RS90_MomTop150",
]


def read_daily(path: Path, preferred_adj: list[str]):
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None, None, None
    adj = None
    for col in preferred_adj:
        if col in df.columns:
            adj = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(adj) > 0:
                break
    if adj is None or len(adj) == 0:
        return None, None, None
    if not isinstance(adj.index, pd.DatetimeIndex):
        adj.index = pd.to_datetime(adj.index)
    adj = adj[~adj.index.duplicated(keep="last")].sort_index().astype(float)

    close = pd.to_numeric(df["Close"], errors="coerce") if "Close" in df.columns else adj
    high = pd.to_numeric(df["High"], errors="coerce") if "High" in df.columns else close
    low = pd.to_numeric(df["Low"], errors="coerce") if "Low" in df.columns else close
    for s in (close, high, low):
        if not isinstance(s.index, pd.DatetimeIndex):
            s.index = pd.to_datetime(s.index)
    close = close[~close.index.duplicated(keep="last")].sort_index()
    high = high[~high.index.duplicated(keep="last")].sort_index()
    low = low[~low.index.duplicated(keep="last")].sort_index()

    adv_monthly = None
    if "Volume" in df.columns:
        volume = pd.to_numeric(df["Volume"], errors="coerce")
        if not isinstance(volume.index, pd.DatetimeIndex):
            volume.index = pd.to_datetime(volume.index)
        volume = volume[~volume.index.duplicated(keep="last")].sort_index()
        dollar_volume = close * volume
        adv = dollar_volume.rolling(base.ADV_WINDOW, min_periods=base.ADV_MIN_PERIODS).median()
        adv_monthly = adv.resample("ME").last()
    return adj, (close, high, low), adv_monthly


def conds_tech_monthly(ohlc, monthly_index: pd.DatetimeIndex) -> pd.Series:
    close, high, low = ohlc
    close = close.dropna()
    if len(close) < 2:
        return pd.Series(index=monthly_index, dtype=bool)
    high = high.reindex(close.index).fillna(close)
    low = low.reindex(close.index).fillna(close)

    sma50 = close.rolling(50).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ma50 = sma50.where(sma50.notna(), ema50)

    sma200 = close.rolling(200).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    ma200 = sma200.where(sma200.notna(), ema200)

    sma200_slope = sma200.diff()
    ema200_slope = ema200.diff()
    slope200 = sma200_slope.where(sma200_slope.notna(), ema200_slope)

    low252 = low.rolling(252, min_periods=1).min().round(2)
    high252 = high.rolling(252, min_periods=1).max().round(2)

    cond = (
        (close > ma50) & (ma50 > ma200)
        & (slope200 > 0)
        & (close >= 1.25 * low252)
        & (close >= 0.75 * high252)
    )
    return cond.resample("ME").last().reindex(monthly_index).fillna(False)


def compute_metrics(nav_series: pd.Series) -> dict:
    rets = nav_series.pct_change().dropna()
    total_return = nav_series.iloc[-1] / nav_series.iloc[0] - 1.0
    years = (nav_series.index[-1] - nav_series.index[0]).days / 365.25
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 else np.nan
    vol = rets.std(ddof=1) * np.sqrt(12)
    sharpe = (cagr - RF) / vol if vol > 0 else np.nan
    dd = nav_series / nav_series.cummax() - 1.0
    mdd = dd.min()
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan
    return {
        "CAGR": cagr, "Volatility": vol, "Sharpe": sharpe,
        "Max Drawdown": mdd, "Calmar": calmar, "Final NAV": nav_series.iloc[-1],
    }


def main() -> None:
    print("Reading snapshots...", flush=True)
    snaps = dead_mod.read_snapshots(INPUT_FILE)
    snaps["Ticker"] = snaps.apply(dead_mod.recover_ticker, axis=1)
    snaps["security_key"] = snaps.apply(dead_mod.security_key, axis=1)
    snaps["snapshot_date"] = pd.to_datetime(snaps["snapshot_date"])

    meta = {}
    for key, group in snaps.groupby("security_key", sort=False):
        group = group.sort_values("snapshot_date")
        meta[key] = {
            "Ticker": dead_mod.last_nonempty(group["Ticker"]),
            "Bloomberg Name": dead_mod.last_nonempty(group["Bloomberg Name"]),
            "Company Name": dead_mod.last_nonempty(group["Company Name"]),
            "ISIN": dead_mod.last_nonempty(group["ISIN"]),
            "Last Seen": group["snapshot_date"].max().date().isoformat(),
            "tickers": list(dict.fromkeys(t.strip() for t in group["Ticker"].astype(str) if t.strip())),
            "bbg_names": list(dict.fromkeys(t.strip() for t in group["Bloomberg Name"].astype(str) if t.strip())),
            "isins": list(dict.fromkeys(t.strip() for t in group["ISIN"].astype(str) if t.strip())),
        }

    original_index = base.build_parquet_index(PARQUET_DIR)
    bloomberg_index = base.build_parquet_index(BLOOMBERG_DIR)
    print(f"Securities in snapshots: {len(meta):,}", flush=True)

    benchmarks = {}
    for ticker in ["SPY", "QQQ"]:
        path = original_index.get(ticker)
        if path is None:
            raise FileNotFoundError(ticker)
        series = base.read_adjusted_series(path, ["Adj Close", "Close"])
        if series is None:
            raise ValueError(ticker)
        benchmarks[ticker] = series

    last_limit = min(benchmarks[t].index.max() for t in benchmarks)
    last_month_end = last_limit + pd.offsets.MonthEnd(0)
    end_period = last_limit.to_period("M")
    if last_limit < last_month_end:
        end_period = end_period - 1
    end_month = end_period.to_timestamp(how="end").normalize()
    first_snapshot = snaps["snapshot_date"].min()
    start_month = (first_snapshot + pd.DateOffset(months=12)).to_period("M").to_timestamp(how="end").normalize()
    monthly_index = benchmarks["SPY"].resample("ME").last().index
    monthly_index = monthly_index[(monthly_index >= start_month - pd.DateOffset(months=13)) & (monthly_index <= end_month)]
    months = monthly_index[monthly_index >= start_month]
    print(f"Backtest period: {months[0].date()} to {months[-1].date()} ({len(months)} months)", flush=True)

    price_cols, cond_cols, adv_cols = {}, {}, {}
    skipped = {}
    for n, (key, info) in enumerate(meta.items(), 1):
        adj = ohlc = adv_monthly = None
        for ticker in reversed(info["tickers"]):
            path = original_index.get(dead_mod.normalize_ticker(ticker))
            if path is not None:
                cand, cand_ohlc, cand_adv = read_daily(path, ["Adj Close", "Close"])
                if cand is not None:
                    adj, ohlc, adv_monthly = cand, cand_ohlc, cand_adv
                    break
        if adj is None:
            for bkey in base.bbg_key_candidates(info["bbg_names"], info["isins"]):
                path = bloomberg_index.get(bkey)
                if path is not None:
                    cand, cand_ohlc, cand_adv = read_daily(path, ["Total Return", "Close"])
                    if cand is not None:
                        adj, ohlc, adv_monthly = cand, cand_ohlc, cand_adv
                        break
        if adj is None:
            skipped["no_price_data"] = skipped.get("no_price_data", 0) + 1
            continue
        if len(adj) < 2:
            reason = "one_row_only" if len(adj) == 1 else "too_few_rows"
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        if (adj <= 0).any():
            skipped["non_positive_price"] = skipped.get("non_positive_price", 0) + 1
            continue
        daily_abs = adj.pct_change().replace([np.inf, -np.inf], np.nan).abs()
        if daily_abs.max() > base.MAX_ABS_DAILY_RETURN:
            skipped["extreme_daily_return"] = skipped.get("extreme_daily_return", 0) + 1
            continue
        monthly = adj.resample("ME").last().reindex(monthly_index)
        if monthly.notna().any():
            price_cols[key] = monthly
            cond_cols[key] = conds_tech_monthly(ohlc, monthly_index)
            if adv_monthly is not None:
                adv_cols[key] = adv_monthly.reindex(monthly_index)
        else:
            skipped["no_monthly_data"] = skipped.get("no_monthly_data", 0) + 1
        if n % 500 == 0:
            print(f"  loaded {n:,}/{len(meta):,} securities", flush=True)

    monthly_prices = pd.DataFrame(price_cols)
    monthly_conds = pd.DataFrame(cond_cols).reindex(index=monthly_index, columns=monthly_prices.columns).fillna(False)
    monthly_adv = pd.DataFrame(adv_cols).reindex(index=monthly_index, columns=monthly_prices.columns)
    monthly_returns = monthly_prices.pct_change(fill_method=None)
    mom_12_1 = monthly_prices.shift(1) / monthly_prices.shift(12) - 1.0
    ret_12_0 = monthly_prices / monthly_prices.shift(12) - 1.0
    print(f"Loaded: {len(monthly_prices.columns):,}; skipped={skipped}", flush=True)

    members_by_date = {pd.Timestamp(d): set(g["security_key"]) for d, g in snaps.groupby("snapshot_date")}
    snap_dates = np.array(sorted(members_by_date), dtype="datetime64[ns]")

    def members_at(t: pd.Timestamp) -> set[str]:
        idx = np.searchsorted(snap_dates, np.datetime64(t), side="right") - 1
        if idx < 0:
            return set()
        return members_by_date[pd.Timestamp(snap_dates[idx])]

    rebalance_dates = months[:-1]
    equity = {s: pd.Series(index=months, dtype=float) for s in STRATEGIES}
    nav = {s: 1.0 for s in STRATEGIES}
    weights = {s: pd.Series(dtype=float) for s in STRATEGIES}
    counts = {s: [] for s in STRATEGIES}
    latest_targets = {}
    latest_mom = None
    latest_date = None

    for k, t in enumerate(rebalance_dates):
        members = [m for m in members_at(t) if m in monthly_prices.columns]
        pos = monthly_index.get_loc(t)
        cond_t = monthly_conds.iloc[pos]
        adv_t = monthly_adv.iloc[pos]
        mom_t = mom_12_1.iloc[pos]
        ret_t = ret_12_0.iloc[pos]

        conds_set = {m for m in members if bool(cond_t.get(m, False))}
        adv_ok = {m for m in members if pd.notna(adv_t.get(m)) and float(adv_t.get(m)) >= ADV_MIN}
        adv_conds = conds_set & adv_ok

        rs_universe = [m for m in adv_ok if pd.notna(ret_t.get(m))]
        if rs_universe:
            rs_vals = ret_t.reindex(rs_universe)
            rs_rank = rs_vals.rank(pct=True) * 100.0
            rs90 = set(rs_rank[rs_rank >= 90.0].index)
        else:
            rs90 = set()

        def top_mom(candidates: set[str], n: int | None = None, frac: float | None = None):
            valid = [(m, float(mom_t[m])) for m in candidates if pd.notna(mom_t.get(m))]
            if not valid:
                return []
            valid.sort(key=lambda x: x[1], reverse=True)
            if frac is not None:
                n_sel = max(1, int(len(valid) * frac))
            elif n is not None:
                n_sel = min(n, len(valid))
            else:
                n_sel = len(valid)
            return [m for m, _ in valid[:n_sel]]

        targets = {
            "Minervini_Tech": sorted(conds_set),
            "Minervini_ADV": sorted(adv_conds),
            "CondsTech_RS90": sorted(adv_conds & rs90),
            "CondsTech_MomTop10": top_mom(adv_conds, frac=0.10),
            "CondsTech_MomTop150": top_mom(adv_conds, n=150),
            "RS90_MomTop150": top_mom(adv_ok & rs90, n=150),
        }

        for s in STRATEGIES:
            selected = targets[s]
            counts[s].append(len(selected))
            target = pd.Series(1.0 / len(selected), index=selected, dtype=float) if selected else pd.Series(dtype=float)
            all_keys = weights[s].index.union(target.index)
            delta = target.reindex(all_keys, fill_value=0.0) - weights[s].reindex(all_keys, fill_value=0.0)
            nav[s] *= (1.0 - FEE_RATE * float(delta.abs().sum()))
            equity[s].loc[t] = 1.0 if k == 0 else nav[s]
            weights[s] = target
            if k == len(rebalance_dates) - 1:
                latest_targets[s] = target.copy()
                latest_mom = mom_t.copy()
                latest_date = t

        t_next = months[k + 1]
        all_r = monthly_returns.loc[t_next]
        for s in STRATEGIES:
            r_next = all_r.reindex(weights[s].index).fillna(0.0)
            port_ret = float((weights[s] * r_next).sum())
            nav[s] *= (1.0 + port_ret)
            if k == len(rebalance_dates) - 1:
                equity[s].loc[t_next] = nav[s]
            weights[s] = weights[s] * (1.0 + r_next) / (1.0 + port_ret) if (1.0 + port_ret) != 0 else weights[s]

    benchmark_equity = pd.DataFrame(index=months)
    for ticker, series in benchmarks.items():
        m = series.resample("ME").last().reindex(months)
        benchmark_equity[ticker] = m / m.iloc[0]
    equity_df = pd.DataFrame({s: equity[s].values for s in STRATEGIES}, index=months)
    equity_df["SPY"] = benchmark_equity["SPY"].values
    equity_df["QQQ"] = benchmark_equity["QQQ"].values

    metrics = pd.DataFrame([
        {"Portfolio": col, **compute_metrics(equity_df[col])}
        for col in equity_df.columns
    ])
    print("\nMetrics:")
    print(metrics.to_string(index=False))
    print(f"\nADV filter: ADV{base.ADV_WINDOW} median >= ${ADV_MIN/1_000_000:.0f}m")
    for s in STRATEGIES:
        c = counts[s]
        print(f"  {s}: holdings min/median/max = {min(c)}/{int(np.median(c))}/{max(c)}")

    holdings_rows = []
    if latest_targets and latest_date is not None:
        for s, target in latest_targets.items():
            for key in target.index:
                info = meta[key]
                holdings_rows.append({
                    "Strategy": s,
                    "Side": "Long",
                    "Ticker": info["Ticker"],
                    "Bloomberg Name": info["Bloomberg Name"],
                    "Company Name": info["Company Name"],
                    "ISIN": info["ISIN"],
                    "Weight": float(target[key]),
                    "Momentum": float(latest_mom[key]) if pd.notna(latest_mom.get(key)) else np.nan,
                    "Rebalance Date": latest_date.date().isoformat(),
                })
    store.upsert_results(metrics, equity_df, pd.DataFrame(holdings_rows))
    print(f"Saved consolidated results to {store.OUT_DIR}")


if __name__ == "__main__":
    main()
