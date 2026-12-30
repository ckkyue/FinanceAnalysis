"""Simple SP1500 12-1 momentum backtest.

Strategy: monthly rebalance, top 150 point-in-time SP1500 constituents by
12-1 momentum (P[t-1]/P[t-12]-1), equal weight, 0.1% fee per transaction.
Also runs a dollar-neutral long-short variant: long top 150 / short bottom 150
(gross 200%, 1x long + 1x short, no borrow/financing cost assumed).
Liquidity filter: trailing 60-trading-day median dollar volume >= $10m.
Comparison: SPY, QQQ. Uses local prices only (parquet + Bloomberg dead-stock parquet).

Data quality:
    Excludes corrupted/stale series with >10x one-day moves, one-row files,
    non-positive prices, and series without usable monthly data. Diagnostics
    are written to Result/momentum/data_diagnostics.csv.
"""
from pathlib import Path
import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Program" / "constituents"))
import sp1500_dead_stocks as dead_mod  # noqa: E402
import results_store as store  # noqa: E402

INPUT_FILE = ROOT / "Constituents data" / "sp1500_constituents.xlsx"
PARQUET_DIR = ROOT / "Price data" / "parquet"
BLOOMBERG_DIR = ROOT / "Price data" / "parquet_bloomberg"
OUTPUT_DIR = ROOT / "Result" / "momentum"
TOP_N = 150
FEE_RATE = 0.001  # 0.1% per transaction; total fee = rate * sum(abs(delta weights))
RF = 0.03
MAX_ABS_DAILY_RETURN = 10.0  # exclude corrupted/stale series with >10x one-day jumps
MIN_ADV = float(os.environ.get("MIN_ADV", "10000000"))
ADV_WINDOW = 60
ADV_MIN_PERIODS = 40
PARQUET_RE = re.compile(r"^(.+)_(\d{4}-\d{2}-\d{2})(?:_max)?(?:_[^_]+)?\.parquet$")
START_AFTER_MONTHS = 12  # start one year after first snapshot


def build_parquet_index(directory: Path) -> dict[str, Path]:
    index = {}
    if not directory.exists():
        return index
    for filename in os.listdir(directory):
        m = PARQUET_RE.match(filename)
        if m:
            index[m.group(1)] = directory / filename
    return index


def read_price_and_adv(path: Path, preferred_columns: list[str]):
    """Read adjusted price series and monthly trailing 60-day median dollar volume."""
    columns = []
    for column in preferred_columns + ["Close", "Volume"]:
        if column not in columns:
            columns.append(column)
    try:
        df = pd.read_parquet(path, columns=columns)
    except Exception:
        try:
            df = pd.read_parquet(path)
        except Exception:
            return None, None

    series = None
    for column in preferred_columns:
        if column not in df.columns:
            continue
        s = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(s) == 0:
            continue
        if not isinstance(s.index, pd.DatetimeIndex):
            s.index = pd.to_datetime(s.index)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        series = s.astype(float)
        break
    if series is None:
        return None, None

    adv_monthly = None
    if "Close" in df.columns and "Volume" in df.columns:
        raw_close = pd.to_numeric(df["Close"], errors="coerce")
        volume = pd.to_numeric(df["Volume"], errors="coerce")
        if not isinstance(raw_close.index, pd.DatetimeIndex):
            raw_close.index = pd.to_datetime(raw_close.index)
            volume.index = pd.to_datetime(volume.index)
        raw_close = raw_close[~raw_close.index.duplicated(keep="last")].sort_index()
        volume = volume[~volume.index.duplicated(keep="last")].sort_index()
        dollar_volume = raw_close * volume
        adv = dollar_volume.rolling(ADV_WINDOW, min_periods=ADV_MIN_PERIODS).median()
        adv_monthly = adv.resample("ME").last()
    return series, adv_monthly


def read_adjusted_series(path: Path, preferred_columns: list[str]) -> pd.Series | None:
    series, _ = read_price_and_adv(path, preferred_columns)
    return series


def bbg_key_candidates(bloomberg_names: list[str], isins: list[str]) -> list[str]:
    keys = []
    for isin in isins:
        if isin:
            keys.append(isin)
    for name in bloomberg_names:
        if name:
            key = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
            if key:
                keys.append(key)
    return list(dict.fromkeys(keys))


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
            "tickers": list(dict.fromkeys(
                t.strip() for t in group["Ticker"].astype(str) if t.strip()
            )),
            "bbg_names": list(dict.fromkeys(
                t.strip() for t in group["Bloomberg Name"].astype(str) if t.strip()
            )),
            "isins": list(dict.fromkeys(
                t.strip() for t in group["ISIN"].astype(str) if t.strip()
            )),
        }

    original_index = build_parquet_index(PARQUET_DIR)
    bloomberg_index = build_parquet_index(BLOOMBERG_DIR)
    print(f"Securities in snapshots: {len(meta):,}", flush=True)

    # Benchmarks
    benchmarks = {}
    for ticker in ["SPY", "QQQ"]:
        path = original_index.get(ticker)
        if path is None:
            raise FileNotFoundError(f"Missing benchmark price file for {ticker}")
        series = read_adjusted_series(path, ["Adj Close", "Close"])
        if series is None:
            raise ValueError(f"Could not read benchmark series for {ticker}")
        benchmarks[ticker] = series
        print(f"{ticker}: {series.index.min().date()} to {series.index.max().date()}", flush=True)

    # Determine backtest month range, excluding a partial final calendar month.
    last_limit = min(benchmarks[t].index.max() for t in benchmarks)
    last_month_end = last_limit + pd.offsets.MonthEnd(0)
    end_period = last_limit.to_period("M")
    if last_limit < last_month_end:
        end_period = end_period - 1
    end_month = end_period.to_timestamp(how="end").normalize()
    first_snapshot = snaps["snapshot_date"].min()
    start_month = (first_snapshot + pd.DateOffset(months=START_AFTER_MONTHS)).to_period("M").to_timestamp(how="end").normalize()
    monthly_index = benchmarks["SPY"].resample("ME").last().index
    monthly_index = monthly_index[(monthly_index >= start_month - pd.DateOffset(months=13)) & (monthly_index <= end_month)]
    months = monthly_index[monthly_index >= start_month]
    print(f"Backtest period: {months[0].date()} to {months[-1].date()} ({len(months)} months)", flush=True)

    # Load monthly adjusted prices and liquidity for each security (original first, Bloomberg fallback).
    price_cols = {}
    adv_cols = {}
    source_counts = {"parquet": 0, "parquet_bloomberg": 0}
    diagnostics = []

    def add_diagnostic(info, reason, source="", filename="", max_abs_daily=np.nan, max_date=""):
        diagnostics.append({
            "Ticker": info["Ticker"],
            "Bloomberg Name": info["Bloomberg Name"],
            "Company Name": info["Company Name"],
            "ISIN": info["ISIN"],
            "Last Seen": info["Last Seen"],
            "Source": source,
            "File": filename,
            "Reason": reason,
            "Max Abs Daily Return": max_abs_daily,
            "Max Return Date": max_date,
        })

    for n, (key, info) in enumerate(meta.items(), 1):
        series = None
        adv_series = None
        source = None
        used_path = None
        for ticker in reversed(info["tickers"]):
            path = original_index.get(dead_mod.normalize_ticker(ticker))
            if path is not None:
                candidate, candidate_adv = read_price_and_adv(path, ["Adj Close", "Close"])
                if candidate is not None:
                    series = candidate
                    adv_series = candidate_adv
                    source = "parquet"
                    used_path = path
                    break
        if series is None:
            for bkey in bbg_key_candidates(info["bbg_names"], info["isins"]):
                path = bloomberg_index.get(bkey)
                if path is not None:
                    candidate, candidate_adv = read_price_and_adv(path, ["Total Return", "Close"])
                    if candidate is not None:
                        series = candidate
                        adv_series = candidate_adv
                        source = "parquet_bloomberg"
                        used_path = path
                        break
        if series is None:
            add_diagnostic(info, "no_price_data")
            continue
        if len(series) < 2:
            add_diagnostic(info, "one_row_only" if len(series) == 1 else "too_few_rows",
                           source, used_path.name)
            continue
        if (series <= 0).any():
            add_diagnostic(info, "non_positive_price", source, used_path.name)
            continue
        daily_abs = series.pct_change().replace([np.inf, -np.inf], np.nan).abs()
        if daily_abs.max() > MAX_ABS_DAILY_RETURN:
            max_date = daily_abs.idxmax().date().isoformat() if pd.notna(daily_abs.idxmax()) else ""
            add_diagnostic(info, "extreme_daily_return", source, used_path.name,
                           float(daily_abs.max()), max_date)
            continue
        monthly = series.resample("ME").last().reindex(monthly_index)
        if monthly.notna().any():
            price_cols[key] = monthly
            if adv_series is not None:
                adv_cols[key] = adv_series.reindex(monthly_index)
            source_counts[source] += 1
        else:
            add_diagnostic(info, "no_monthly_data", source, used_path.name)
        if n % 500 == 0:
            print(f"  loaded {n:,}/{len(meta):,} securities", flush=True)
    monthly_prices = pd.DataFrame(price_cols)
    monthly_adv = pd.DataFrame(adv_cols).reindex(index=monthly_index, columns=monthly_prices.columns)
    diagnostics_df = pd.DataFrame(diagnostics)
    print(f"Loaded price series: {len(monthly_prices.columns):,} "
          f"(parquet={source_counts['parquet']:,}, bloomberg={source_counts['parquet_bloomberg']:,})", flush=True)
    if not diagnostics_df.empty:
        print("Data diagnostics:")
        for reason, count in diagnostics_df["Reason"].value_counts().items():
            print(f"  {reason}: {count:,}")
        extreme = diagnostics_df[diagnostics_df["Reason"] == "extreme_daily_return"]
        if not extreme.empty:
            print("  extreme_daily_return detail:")
            print(extreme.sort_values("Max Abs Daily Return", ascending=False)[
                ["Ticker", "Source", "File", "Max Abs Daily Return", "Max Return Date"]
            ].head(20).to_string(index=False))
    else:
        print("Data diagnostics: none")

    monthly_returns = monthly_prices.pct_change(fill_method=None)

    # Point-in-time membership from the latest snapshot on or before each month-end.
    members_by_date = {
        pd.Timestamp(d): set(g["security_key"])
        for d, g in snaps.groupby("snapshot_date")
    }
    snap_dates = np.array(sorted(members_by_date), dtype="datetime64[ns]")

    def members_at(t: pd.Timestamp) -> set[str]:
        idx = np.searchsorted(snap_dates, np.datetime64(t), side="right") - 1
        if idx < 0:
            return set()
        return members_by_date[pd.Timestamp(snap_dates[idx])]

    eligible_counts = []

    def select_portfolio(t: pd.Timestamp):
        members = members_at(t)
        pos = monthly_index.get_loc(t)
        if not members or pos < 12:
            empty = pd.Series(dtype=float)
            return empty, empty, empty, empty
        p_prev = monthly_prices.iloc[pos - 1]
        p_base = monthly_prices.iloc[pos - 12]
        momentum = (p_prev / p_base - 1.0).reindex(list(members))
        if MIN_ADV > 0:
            adv = monthly_adv.iloc[pos].reindex(list(members))
            mask = np.isfinite(momentum) & (adv >= MIN_ADV)
            momentum = momentum[mask].dropna()
        else:
            momentum = momentum[np.isfinite(momentum)].dropna()
        eligible_counts.append(len(momentum))
        if momentum.empty:
            empty = pd.Series(dtype=float)
            return empty, empty, empty, empty
        n_each = min(TOP_N, len(momentum) // 2) if len(momentum) < 2 * TOP_N else TOP_N
        if n_each < 1:
            empty = pd.Series(dtype=float)
            return empty, empty, empty, empty
        top = momentum.nlargest(n_each)
        bottom = momentum.nsmallest(n_each)
        long_weights = pd.Series(1.0 / len(top), index=top.index, dtype=float)
        short_weights = pd.Series(1.0 / len(bottom), index=bottom.index, dtype=float)
        return long_weights, top, short_weights, bottom

    # Backtest: each rebalance date earns the next month's return.
    rebalance_dates = months[:-1]
    equity = pd.Series(index=months, dtype=float)
    equity_ls = pd.Series(index=months, dtype=float)
    nav = 1.0
    nav_ls = 1.0
    weights = pd.Series(dtype=float)
    long_weights = pd.Series(dtype=float)
    short_weights = pd.Series(dtype=float)
    holding_counts = []
    ls_holding_counts = []
    latest_holdings = None
    latest_target = None
    latest_ls = None
    for k, t in enumerate(rebalance_dates):
        target, top_momentum, short_target, bottom_momentum = select_portfolio(t)
        if target.empty:
            print(f"  WARNING: no valid stocks at {t.date()}", flush=True)
            target = pd.Series(dtype=float)
            short_target = pd.Series(dtype=float)

        # Long-only portfolio
        all_keys = weights.index.union(target.index)
        delta = target.reindex(all_keys, fill_value=0.0) - weights.reindex(all_keys, fill_value=0.0)
        fee = FEE_RATE * float(delta.abs().sum())
        nav *= (1.0 - fee)
        if k == 0:
            equity.loc[t] = 1.0  # starting capital before initial fee
        else:
            equity.loc[t] = nav
        weights = target
        holding_counts.append(len(weights))
        if k == len(rebalance_dates) - 1:
            latest_holdings = top_momentum
            latest_target = target

        # Long-short portfolio: 1x long top decile + 1x short bottom decile
        all_long = long_weights.index.union(target.index)
        all_short = short_weights.index.union(short_target.index)
        delta_long = target.reindex(all_long, fill_value=0.0) - long_weights.reindex(all_long, fill_value=0.0)
        delta_short = short_target.reindex(all_short, fill_value=0.0) - short_weights.reindex(all_short, fill_value=0.0)
        fee_ls = FEE_RATE * (float(delta_long.abs().sum()) + float(delta_short.abs().sum()))
        nav_ls *= (1.0 - fee_ls)
        if k == 0:
            equity_ls.loc[t] = 1.0
        else:
            equity_ls.loc[t] = nav_ls
        long_weights = target
        short_weights = short_target
        ls_holding_counts.append((len(long_weights), len(short_weights)))
        if k == len(rebalance_dates) - 1:
            latest_ls = (top_momentum, target, bottom_momentum, short_target)

        t_next = months[k + 1]
        all_r = monthly_returns.loc[t_next]

        # Long-only return
        r_next = all_r.reindex(weights.index).fillna(0.0)
        port_ret = float((weights * r_next).sum())
        nav *= (1.0 + port_ret)
        if k == len(rebalance_dates) - 1:
            equity.loc[t_next] = nav
        weights = weights * (1.0 + r_next) / (1.0 + port_ret) if (1.0 + port_ret) != 0 else weights

        # Long-short return
        r_long = all_r.reindex(target.index).fillna(0.0)
        r_short = all_r.reindex(short_target.index).fillna(0.0)
        long_ret = float((target * r_long).sum())
        short_ret = float((short_target * r_short).sum())
        ls_ret = long_ret - short_ret
        nav_ls *= (1.0 + ls_ret)
        if k == len(rebalance_dates) - 1:
            equity_ls.loc[t_next] = nav_ls
        long_weights = target * (1.0 + r_long) / (1.0 + long_ret) if (1.0 + long_ret) != 0 else target
        short_weights = short_target * (1.0 + r_short) / (1.0 + short_ret) if (1.0 + short_ret) != 0 else short_target

    benchmark_equity = pd.DataFrame(index=months)
    for ticker, series in benchmarks.items():
        m = series.resample("ME").last().reindex(months)
        benchmark_equity[ticker] = m / m.iloc[0]
    equity_df = pd.DataFrame({
        "Momentum_12_1": equity.values,
        "Momentum_12_1_LS": equity_ls.values,
        "SPY": benchmark_equity["SPY"].values,
        "QQQ": benchmark_equity["QQQ"].values,
    }, index=months)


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
            "CAGR": cagr,
            "Volatility": vol,
            "Sharpe": sharpe,
            "Max Drawdown": mdd,
            "Calmar": calmar,
            "Final NAV": nav_series.iloc[-1],
        }

    metrics = pd.DataFrame([
        {"Portfolio": col, **compute_metrics(equity_df[col])}
        for col in equity_df.columns
    ])
    print("\nMetrics:")
    print(metrics.to_string(index=False))

    holdings_rows = []
    if latest_holdings is not None and latest_target is not None:
        for key in latest_target.index:
            info = meta[key]
            holdings_rows.append({
                "Strategy": "Momentum_12_1",
                "Side": "Long",
                "Ticker": info["Ticker"],
                "Bloomberg Name": info["Bloomberg Name"],
                "Company Name": info["Company Name"],
                "ISIN": info["ISIN"],
                "Weight": float(latest_target[key]),
                "Momentum": float(latest_holdings[key]),
                "Rebalance Date": rebalance_dates[-1].date().isoformat(),
            })
    ls_holdings_rows = []
    if latest_ls is not None:
        long_mom, long_tgt, short_mom, short_tgt = latest_ls
        for side, mom_series, target in [("Long", long_mom, long_tgt), ("Short", short_mom, short_tgt)]:
            sign = 1.0 if side == "Long" else -1.0
            for key in target.index:
                info = meta[key]
                ls_holdings_rows.append({
                    "Strategy": "Momentum_12_1_LS",
                    "Side": side,
                    "Ticker": info["Ticker"],
                    "Bloomberg Name": info["Bloomberg Name"],
                    "Company Name": info["Company Name"],
                    "ISIN": info["ISIN"],
                    "Weight": sign * float(target[key]),
                    "Momentum": float(mom_series[key]),
                    "Rebalance Date": rebalance_dates[-1].date().isoformat(),
                })
    holdings_df = pd.DataFrame(holdings_rows + ls_holdings_rows)
    store.upsert_results(metrics, equity_df, holdings_df, diagnostics_df)


if __name__ == "__main__":
    main()
