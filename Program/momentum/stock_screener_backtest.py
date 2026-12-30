"""Primitive 2020+ backtest of the Program/screening/stock_screener.py screen.

Replication of the active stock_screener filters on the point-in-time SP1500:
  * universe: SP1500 quarterly snapshot at/before each month-end
  * RS >= 90: 252-day / 12-month return percentile rank vs the S&P 500 universe
  * conds_tech: Close > 50MA > 200MA, 200MA slope > 0,
                Close >= 1.25 * 52w low, Close >= 0.75 * 52w high
  * market cap > $1B: shares-outstanding * raw Close (fundamentals file; 45-day
    reporting lag assumed); missing/stale fundamentals fail the filter
  * conds_fund (EPS growth) is intentionally disabled in stock_screener.py
    (`conds_fund = True  # Override for testing`), so it is not applied here.

Portfolio: monthly rebalance, equal-weight all passing stocks, 0.1% fee per
turnover. Also runs a no-market-cap variant to show the effect of the
fundamentals coverage gap.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Program" / "constituents"))
sys.path.insert(0, str(ROOT / "Program" / "momentum"))
import sp1500_dead_stocks as dead_mod  # noqa: E402
import momentum_12_1 as base  # noqa: E402
import minervini_sp1500 as msp  # noqa: E402
import fundamental_coverage as fc  # noqa: E402
import results_store as store  # noqa: E402

FEE_RATE = 0.001
START_DATE = pd.Timestamp("2020-01-31")
MIN_MARKET_CAP = 1_000_000_000.0
FUND_LAG_DAYS = 45
STRATEGIES = ["StockScreener_2020", "StockScreener_NoCap_2020"]
BENCHMARKS = ["SPY", "QQQ"]


def load_fundamental_series(meta: dict, fund_files: dict[str, list[tuple[str, str]]]) -> dict[str, pd.Series]:
    """Build per-security available-date -> shares-outstanding (millions) series."""
    fund_tickers = set(fund_files)
    out: dict[str, pd.Series] = {}
    for key, info in meta.items():
        hit_tickers = []
        for ticker in reversed(info["tickers"]):
            hits = fc.match_fundamental_keys(ticker, fund_tickers)
            hit_tickers.extend(sorted(hits))
        hit_tickers = list(dict.fromkeys(hit_tickers))
        if not hit_tickers:
            continue
        parts = []
        for ticker in hit_tickers:
            files = sorted(fund_files.get(ticker, []), key=lambda x: x[0])
            if not files:
                continue
            _, filename = files[-1]
            try:
                df = pd.read_csv(ROOT / "Fundamentals" / filename)
                if "Date" not in df.columns or "shares-outstanding" not in df.columns:
                    continue
                dates = pd.to_datetime(df["Date"], errors="coerce")
                shares = pd.to_numeric(df["shares-outstanding"], errors="coerce")
                valid = dates.notna() & shares.notna() & (shares > 0)
                if not valid.any():
                    continue
                avail = dates[valid] + pd.Timedelta(days=FUND_LAG_DAYS)
                parts.append(pd.Series(shares[valid].to_numpy(), index=pd.DatetimeIndex(avail)))
            except Exception:
                continue
        if parts:
            s = pd.concat(parts).sort_index()
            s = s[~s.index.duplicated(keep="last")]
            if len(s):
                out[key] = s
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=str(START_DATE.date()), help="first rebalance month-end")
    parser.add_argument("--save", type=Path, default=None, help="optional metrics CSV output path")
    args = parser.parse_args()
    start_date = pd.Timestamp(args.start)

    print("Reading snapshots...", flush=True)
    snaps = dead_mod.read_snapshots(dead_mod.INPUT_FILE)
    snaps["Ticker"] = snaps.apply(dead_mod.recover_ticker, axis=1)
    snaps["security_key"] = snaps.apply(dead_mod.security_key, axis=1)
    snaps["snapshot_date"] = pd.to_datetime(snaps["snapshot_date"])

    # Restrict loading to securities that appear in 2020+ snapshots.
    keys_universe = set(snaps.loc[snaps["snapshot_date"] >= start_date, "security_key"])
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

    benchmarks = {}
    for ticker in BENCHMARKS:
        path = original_index.get(ticker)
        if path is None:
            raise FileNotFoundError(ticker)
        series = base.read_adjusted_series(path, ["Adj Close", "Close"])
        if series is None:
            raise ValueError(ticker)
        benchmarks[ticker] = series

    spy_monthly_all = benchmarks["SPY"].resample("ME").last()
    last_limit = min(benchmarks[t].index.max() for t in BENCHMARKS)
    end_period = last_limit.to_period("M")
    if last_limit < (last_limit + pd.offsets.MonthEnd(0)):
        end_period -= 1
    end_month = end_period.to_timestamp(how="end").normalize()
    monthly_index = spy_monthly_all.index[
        (spy_monthly_all.index >= start_date - pd.DateOffset(months=13))
        & (spy_monthly_all.index <= end_month)
    ]
    months = monthly_index[monthly_index >= start_date]
    print(f"Backtest period: {months[0].date()} to {months[-1].date()} ({len(months)} months)", flush=True)

    price_cols, raw_close_cols, cond_cols = {}, {}, {}
    skipped = {}
    for n, (key, info) in enumerate(meta.items(), 1):
        adj = ohlc = None
        for ticker in reversed(info["tickers"]):
            path = original_index.get(dead_mod.normalize_ticker(ticker))
            if path is not None:
                cand, cand_ohlc, _ = msp.read_daily(path, ["Adj Close", "Close"])
                if cand is not None:
                    adj, ohlc = cand, cand_ohlc
                    break
        if adj is None:
            for bkey in base.bbg_key_candidates(info["bbg_names"], info["isins"]):
                path = bloomberg_index.get(bkey)
                if path is not None:
                    cand, cand_ohlc, _ = msp.read_daily(path, ["Total Return", "Close"])
                    if cand is not None:
                        adj, ohlc = cand, cand_ohlc
                        break
        if adj is None:
            skipped["no_price_data"] = skipped.get("no_price_data", 0) + 1
            continue
        if len(adj) < 2:
            skipped["one_row_only"] = skipped.get("one_row_only", 0) + 1
            continue
        if (adj <= 0).any():
            skipped["non_positive_price"] = skipped.get("non_positive_price", 0) + 1
            continue
        daily_abs = adj.pct_change().replace([np.inf, -np.inf], np.nan).abs()
        if daily_abs.max() > base.MAX_ABS_DAILY_RETURN:
            skipped["extreme_daily_return"] = skipped.get("extreme_daily_return", 0) + 1
            continue
        monthly = adj.resample("ME").last().reindex(monthly_index)
        if not monthly.notna().any():
            skipped["no_monthly_data"] = skipped.get("no_monthly_data", 0) + 1
            continue
        price_cols[key] = monthly
        raw_close_cols[key] = ohlc[0].resample("ME").last().reindex(monthly_index)
        cond_cols[key] = msp.conds_tech_monthly(ohlc, monthly_index)
        if n % 500 == 0:
            print(f"  loaded {n:,}/{len(meta):,} securities", flush=True)

    monthly_prices = pd.DataFrame(price_cols)
    raw_closes = pd.DataFrame(raw_close_cols)
    monthly_conds = pd.DataFrame(cond_cols).reindex(index=monthly_index, columns=monthly_prices.columns).fillna(False)
    monthly_returns = monthly_prices.pct_change(fill_method=None)
    ret_12_0 = monthly_prices / monthly_prices.shift(12) - 1.0
    print(f"Loaded: {len(monthly_prices.columns):,}; skipped={skipped}", flush=True)

    print("Loading fundamentals...", flush=True)
    fund_files = fc.load_fundamental_tickers()
    fund_series = load_fundamental_series(meta, fund_files)
    print(f"Securities with usable fundamentals: {len(fund_series):,}/{len(meta):,}", flush=True)

    members_by_date = {pd.Timestamp(d): set(g["security_key"]) for d, g in snaps.groupby("snapshot_date")}
    snap_dates = np.array(sorted(members_by_date), dtype="datetime64[ns]")

    def members_at(t: pd.Timestamp) -> set[str]:
        idx = np.searchsorted(snap_dates, np.datetime64(t), side="right") - 1
        if idx < 0:
            return set()
        return members_by_date[pd.Timestamp(snap_dates[idx])]

    def cap_passes(key: str, t: pd.Timestamp, price: float) -> tuple[bool, str]:
        s = fund_series.get(key)
        if s is None:
            return False, "no_fundamentals"
        history = s.loc[:t]
        if history.empty:
            return False, "no_shares_before_date"
        shares = float(history.iloc[-1])
        if not np.isfinite(price) or price <= 0:
            return False, "no_price"
        cap = shares * 1e6 * float(price)
        return (cap >= MIN_MARKET_CAP), ("pass" if cap >= MIN_MARKET_CAP else "below_1b")

    rebalance_dates = months[:-1]
    equity = {s: pd.Series(index=months, dtype=float) for s in STRATEGIES}
    nav = {s: 1.0 for s in STRATEGIES}
    weights = {s: pd.Series(dtype=float) for s in STRATEGIES}
    latest_targets = {}
    latest_date = None
    counts = {s: [] for s in STRATEGIES}
    filter_stats = {"rs90": [], "tech": [], "both": [], "cap_pass": [], "no_fund": [], "below_1b": [], "no_shares": []}

    for k, t in enumerate(rebalance_dates):
        members = [m for m in members_at(t) if m in monthly_prices.columns]
        pos = monthly_index.get_loc(t)
        cond_t = monthly_conds.iloc[pos]
        ret_t = ret_12_0.iloc[pos]
        price_t = raw_closes.iloc[pos]

        rs_universe = [m for m in members if pd.notna(ret_t.get(m))]
        if rs_universe:
            rs_vals = ret_t.reindex(rs_universe)
            rs_rank = rs_vals.rank(pct=True) * 100.0
            rs90 = set(rs_rank[rs_rank >= 90.0].index)
        else:
            rs90 = set()
        tech_set = {m for m in members if bool(cond_t.get(m, False))}
        both = sorted(rs90 & tech_set)
        cap_ok = []
        miss = {"no_fund": 0, "no_shares": 0, "below_1b": 0}
        for m in both:
            ok, reason = cap_passes(m, t, float(price_t.get(m, np.nan)))
            if ok:
                cap_ok.append(m)
            elif reason == "no_fundamentals":
                miss["no_fund"] += 1
            elif reason == "no_shares_before_date":
                miss["no_shares"] += 1
            elif reason == "below_1b":
                miss["below_1b"] += 1
        targets = {
            "StockScreener_2020": cap_ok,
            "StockScreener_NoCap_2020": both,
        }
        filter_stats["rs90"].append(len(rs90))
        filter_stats["tech"].append(len(tech_set))
        filter_stats["both"].append(len(both))
        filter_stats["cap_pass"].append(len(cap_ok))
        for name, value in miss.items():
            filter_stats[name].append(value)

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

    equity_df = pd.DataFrame({s: equity[s].values for s in STRATEGIES}, index=months)
    for ticker in BENCHMARKS:
        m = benchmarks[ticker].resample("ME").last().reindex(months)
        equity_df[f"{ticker}_2020"] = m / m.iloc[0]
    metrics = pd.DataFrame([
        {"Portfolio": col, **msp.compute_metrics(equity_df[col])}
        for col in equity_df.columns
    ])
    print("\nMetrics:")
    print(metrics.to_string(index=False))

    print("\nFilter funnel (monthly min/median/max):")
    for name, vals in filter_stats.items():
        if vals:
            print(f"  {name}: {min(vals)}/{int(np.median(vals))}/{max(vals)}")
    print("Holdings (monthly min/median/max):")
    for s in STRATEGIES:
        c = counts[s]
        print(f"  {s}: {min(c)}/{int(np.median(c))}/{max(c)}")

    # Save findings into consolidated Result/momentum files.
    store.upsert_results(metrics, equity_df)
    print(f"Saved consolidated results to {store.OUT_DIR}")
    if args.save is not None:
        out = metrics.copy()
        out.to_csv(args.save, index=False)
        print(f"Saved metrics to {args.save}")


if __name__ == "__main__":
    main()
