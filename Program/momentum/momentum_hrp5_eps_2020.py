"""2020+ SP1500 momentum 12-1 top 10% + technical + EPS growth -> HRP 5 groups.

At each monthly rebalance (point-in-time SP1500, no ADV filter):
  1. Eligible: finite 12-1 momentum, Close > SMA50 > SMA200,
     market cap > $1B, and EPS_thisY_growth >= 0 (trailing 4 quarters vs prior 4 quarters, using the
     latest Fundamentals file with a 45-day reporting lag).
  2. Top 10% by 12-1 momentum among eligible names.
  3. Ward-linkage HRP clustering into 5 groups on 252-day daily-return
     correlation distance; pick the highest-momentum stock per group.
  4. Hold 5 stocks, equal weight / inverse 60d vol / inverse 252d vol.
Fees: 0.1% per transaction (turnover * rate).
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Program" / "constituents"))
sys.path.insert(0, str(ROOT / "Program" / "momentum"))
import sp1500_dead_stocks as dead_mod  # noqa: E402
import momentum_12_1 as base  # noqa: E402
import momentum_hrp5_adv as hrp  # noqa: E402
import minervini_sp1500 as msp  # noqa: E402
import fundamental_coverage as fc  # noqa: E402
import results_store as store  # noqa: E402

START_DATE = pd.Timestamp("2020-01-31")
TOP_FRAC = 0.10
MIN_MARKET_CAP = 1_000_000_000.0
N_CLUSTERS = 5
FEE_RATE = 0.001
RF = 0.03
FUND_LAG_DAYS = 45
CLUSTER_LOOKBACK_DAYS = 252
MODES = ["HRP5_EPS_Cap_2020_EW", "HRP5_EPS_Cap_2020_InvVol60", "HRP5_EPS_Cap_2020_InvVol252"]
VOL_WINDOWS = {
    "HRP5_EPS_Cap_2020_InvVol60": 60,
    "HRP5_EPS_Cap_2020_InvVol252": 252,
}


def read_daily(path: Path, preferred_adj: list[str]):
    adj, ohlc, _ = msp.read_daily(path, preferred_adj)
    return adj, ohlc


def tech_monthly(ohlc, monthly_index: pd.DatetimeIndex) -> pd.Series:
    """Close > SMA50 > SMA200 at month-end, computed on daily raw closes."""
    close = ohlc[0].dropna()
    if len(close) < 2:
        return pd.Series(index=monthly_index, dtype=bool)
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    cond = (close > sma50) & (sma50 > sma200)
    return cond.resample("ME").last().reindex(monthly_index).fillna(False)


def load_fundamentals_for_screen(meta: dict, fund_files: dict[str, list[tuple[str, str]]]):
    """Per-security quarterly EPS and shares-outstanding series indexed by report Date."""
    fund_tickers = set(fund_files)
    eps_out: dict[str, pd.Series] = {}
    shares_out: dict[str, pd.Series] = {}
    for key, info in meta.items():
        for ticker in reversed(info["tickers"]):
            hits = sorted(fc.match_fundamental_keys(ticker, fund_tickers))
            if not hits:
                continue
            loaded = False
            for cand in hits:
                files = sorted(fund_files.get(cand, []), key=lambda x: x[0])
                if not files:
                    continue
                _, filename = files[-1]
                try:
                    df = pd.read_csv(ROOT / "Fundamentals" / filename)
                    if "Date" not in df.columns:
                        continue
                    dates = pd.to_datetime(df["Date"], errors="coerce")
                    for eps_col in ("eps-earnings-per-share-diluted", "eps-basic-net-earnings-per-share"):
                        if eps_col not in df.columns:
                            continue
                        eps = pd.to_numeric(df[eps_col], errors="coerce")
                        valid = dates.notna() & eps.notna()
                        if valid.any():
                            s = pd.Series(eps[valid].to_numpy(), index=pd.DatetimeIndex(dates[valid]))
                            s = s[~s.index.duplicated(keep="last")].sort_index()
                            if len(s):
                                eps_out[key] = s
                                break
                    if "shares-outstanding" in df.columns:
                        shares = pd.to_numeric(df["shares-outstanding"], errors="coerce")
                        valid = dates.notna() & shares.notna() & (shares > 0)
                        if valid.any():
                            s = pd.Series(shares[valid].to_numpy(), index=pd.DatetimeIndex(dates[valid]))
                            s = s[~s.index.duplicated(keep="last")].sort_index()
                            if len(s):
                                shares_out[key] = s
                    if key in eps_out or key in shares_out:
                        loaded = True
                        break
                except Exception:
                    continue
            if loaded:
                break
    return eps_out, shares_out


def eps_growth_at(s: pd.Series | None, t: pd.Timestamp) -> float:
    if s is None:
        return np.nan
    cutoff = t - pd.Timedelta(days=FUND_LAG_DAYS)
    hist = s.loc[:cutoff]
    if len(hist) < 8:
        return np.nan
    this_y = float(hist.iloc[-4:].sum())
    last_y = float(hist.iloc[-8:-4].sum())
    if not np.isfinite(last_y) or last_y == 0:
        return np.nan
    return (this_y - last_y) / abs(last_y)


def shares_at(s: pd.Series | None, t: pd.Timestamp) -> float:
    if s is None:
        return np.nan
    cutoff = t - pd.Timedelta(days=FUND_LAG_DAYS)
    hist = s.loc[:cutoff]
    if hist.empty:
        return np.nan
    return float(hist.iloc[-1])


def eps_qoq_growth_at(s: pd.Series | None, t: pd.Timestamp) -> float:
    """Return latest-quarter EPS growth vs the immediately preceding quarter."""
    if s is None:
        return np.nan
    cutoff = t - pd.Timedelta(days=FUND_LAG_DAYS)
    hist = s.loc[:cutoff]
    if len(hist) < 2:
        return np.nan
    this_q = float(hist.iloc[-1])
    prev_q = float(hist.iloc[-2])
    if not np.isfinite(this_q) or not np.isfinite(prev_q) or prev_q == 0:
        return np.nan
    return (this_q - prev_q) / abs(prev_q)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=str(START_DATE.date()))
    args = parser.parse_args()
    start_date = pd.Timestamp(args.start)

    snaps = dead_mod.read_snapshots(dead_mod.INPUT_FILE)
    snaps["Ticker"] = snaps.apply(dead_mod.recover_ticker, axis=1)
    snaps["security_key"] = snaps.apply(dead_mod.security_key, axis=1)
    snaps["snapshot_date"] = pd.to_datetime(snaps["snapshot_date"])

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
    for ticker in ["SPY", "QQQ"]:
        path = original_index.get(ticker)
        if path is None:
            raise FileNotFoundError(ticker)
        series = base.read_adjusted_series(path, ["Adj Close", "Close"])
        if series is None:
            raise ValueError(ticker)
        benchmarks[ticker] = series

    spy_monthly_all = benchmarks["SPY"].resample("ME").last()
    last_limit = min(benchmarks[t].index.max() for t in benchmarks)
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

    price_cols, raw_close_cols, tech_cols, daily_ret_dict = {}, {}, {}, {}
    skipped = defaultdict(int)
    for n, (key, info) in enumerate(meta.items(), 1):
        series = ohlc = None
        for ticker in reversed(info["tickers"]):
            path = original_index.get(dead_mod.normalize_ticker(ticker))
            if path is not None:
                cand, cand_ohlc = read_daily(path, ["Adj Close", "Close"])
                if cand is not None:
                    series, ohlc = cand, cand_ohlc
                    break
        if series is None:
            for bkey in base.bbg_key_candidates(info["bbg_names"], info["isins"]):
                path = bloomberg_index.get(bkey)
                if path is not None:
                    cand, cand_ohlc = read_daily(path, ["Total Return", "Close"])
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
        monthly = series.resample("ME").last().reindex(monthly_index)
        if not monthly.notna().any():
            skipped["no_monthly_data"] += 1
            continue
        price_cols[key] = monthly
        raw_close_cols[key] = ohlc[0].resample("ME").last().reindex(monthly_index)
        tech_cols[key] = tech_monthly(ohlc, monthly_index)
        daily_ret_dict[key] = series.pct_change().replace([np.inf, -np.inf], np.nan).astype("float32")
        if n % 500 == 0:
            print(f"  loaded {n:,}/{len(meta):,} securities", flush=True)

    monthly_prices = pd.DataFrame(price_cols)
    raw_closes = pd.DataFrame(raw_close_cols).reindex(index=monthly_index, columns=monthly_prices.columns)
    monthly_tech = pd.DataFrame(tech_cols).reindex(index=monthly_index, columns=monthly_prices.columns).fillna(False)
    daily_returns = pd.DataFrame(daily_ret_dict).sort_index()
    monthly_returns = monthly_prices.pct_change(fill_method=None)
    print(f"Loaded: {len(monthly_prices.columns):,}; skipped={dict(skipped)}", flush=True)

    print("Loading EPS / shares fundamentals...", flush=True)
    fund_files = fc.load_fundamental_tickers()
    eps_series, shares_series = load_fundamentals_for_screen(meta, fund_files)
    print(f"Securities with usable quarterly EPS: {len(eps_series):,}/{len(meta):,}", flush=True)
    print(f"Securities with usable shares-outstanding: {len(shares_series):,}/{len(meta):,}", flush=True)

    members_by_date = {pd.Timestamp(d): set(g["security_key"]) for d, g in snaps.groupby("snapshot_date")}
    snap_dates = np.array(sorted(members_by_date), dtype="datetime64[ns]")

    def members_at(t: pd.Timestamp) -> set[str]:
        idx = np.searchsorted(snap_dates, np.datetime64(t), side="right") - 1
        if idx < 0:
            return set()
        return members_by_date[pd.Timestamp(snap_dates[idx])]

    funnel = {k: [] for k in ["members", "momentum", "tech", "eps", "cap", "eligible", "top10"]}

    def select_hrp5(t: pd.Timestamp):
        members = [m for m in members_at(t) if m in monthly_prices.columns]
        pos = monthly_index.get_loc(t)
        if not members or pos < 12:
            return [], {}, {}
        p_prev = monthly_prices.iloc[pos - 1]
        p_base = monthly_prices.iloc[pos - 12]
        mom_all = (p_prev / p_base - 1.0).reindex(members)
        mom_ok = mom_all[np.isfinite(mom_all)].dropna()
        tech_t = monthly_tech.iloc[pos]
        price_raw_t = raw_closes.iloc[pos]
        tech_ok = {m for m in mom_ok.index if bool(tech_t.get(m, False))}
        eps_ok = {m for m in tech_ok if np.isfinite(eps_growth_at(eps_series.get(m), t)) and eps_growth_at(eps_series.get(m), t) >= 0}
        cap_ok = set()
        for m in eps_ok:
            shares = shares_at(shares_series.get(m), t)
            px = float(price_raw_t.get(m, np.nan))
            if np.isfinite(shares) and np.isfinite(px) and px > 0 and shares * 1e6 * px >= MIN_MARKET_CAP:
                cap_ok.add(m)
        eligible = mom_ok.reindex(sorted(cap_ok)).dropna()
        funnel["members"].append(len(members))
        funnel["momentum"].append(len(mom_ok))
        funnel["tech"].append(len(tech_ok))
        funnel["eps"].append(len(eps_ok))
        funnel["cap"].append(len(cap_ok))
        funnel["eligible"].append(len(eligible))
        if len(eligible) < N_CLUSTERS:
            return [], {}, {}
        n_top = max(N_CLUSTERS, int(len(eligible) * TOP_FRAC))
        top = eligible.nlargest(min(n_top, len(eligible)))
        funnel["top10"].append(len(top))

        rets = daily_returns.loc[:t, top.index].tail(CLUSTER_LOOKBACK_DAYS)
        valid_cols = rets.columns[rets.notna().sum() >= 60]
        if len(valid_cols) < N_CLUSTERS:
            return [], {}, {}
        rets = rets[valid_cols]
        corr = rets.corr(min_periods=60).fillna(0.0)
        groups = hrp.hrp_ward_groups(corr, N_CLUSTERS)
        by_group = defaultdict(list)
        for key, lab in groups.items():
            by_group[lab].append(key)
        selected = []
        cluster_map = {}
        for lab in sorted(by_group):
            best = max(by_group[lab], key=lambda k: float(top[k]))
            selected.append(best)
            cluster_map[best] = int(lab)
        for key in top.index:
            if len(selected) >= N_CLUSTERS:
                break
            if key not in selected:
                selected.append(key)
                cluster_map[key] = 0
        selected = selected[:N_CLUSTERS]
        raw_map = {k: float(eligible[k]) for k in selected}
        return selected, raw_map, cluster_map

    rebalance_dates = months[:-1]
    equity = {mode: pd.Series(index=months, dtype=float) for mode in MODES}
    nav = {mode: 1.0 for mode in MODES}
    weights = {mode: pd.Series(dtype=float) for mode in MODES}
    holdings_history = []

    for k, t in enumerate(rebalance_dates):
        selected, raw_map, cluster_map = select_hrp5(t)
        targets = {}
        for mode in MODES:
            if not selected:
                target = pd.Series(dtype=float)
            elif mode.endswith("_EW"):
                target = pd.Series(1.0 / len(selected), index=selected, dtype=float)
            else:
                target = hrp.inverse_vol_weights(selected, t, daily_returns, VOL_WINDOWS[mode])
            targets[mode] = target
            all_keys = weights[mode].index.union(target.index)
            delta = target.reindex(all_keys, fill_value=0.0) - weights[mode].reindex(all_keys, fill_value=0.0)
            nav[mode] *= (1.0 - FEE_RATE * float(delta.abs().sum()))
            equity[mode].loc[t] = 1.0 if k == 0 else nav[mode]
            weights[mode] = target
        if selected:
            holdings_history.append({"Date": t, "Selected": selected, "Momentum": raw_map, "Clusters": cluster_map})
        t_next = months[k + 1]
        for mode in MODES:
            r_next = monthly_returns.loc[t_next].reindex(weights[mode].index).fillna(0.0)
            port_ret = float((weights[mode] * r_next).sum())
            nav[mode] *= (1.0 + port_ret)
            if k == len(rebalance_dates) - 1:
                equity[mode].loc[t_next] = nav[mode]
            weights[mode] = weights[mode] * (1.0 + r_next) / (1.0 + port_ret) if (1.0 + port_ret) != 0 else weights[mode]

    equity_df = pd.DataFrame({mode: equity[mode].values for mode in MODES}, index=months)
    for ticker in ["SPY", "QQQ"]:
        m = benchmarks[ticker].resample("ME").last().reindex(months)
        equity_df[f"{ticker}_2020"] = m / m.iloc[0]
    metrics = pd.DataFrame([
        {"Portfolio": col, **msp.compute_metrics(equity_df[col])}
        for col in equity_df.columns
    ])
    print("\nMetrics:")
    print(metrics.to_string(index=False))
    print("\nFilter funnel (monthly min/median/max):")
    for name, vals in funnel.items():
        if vals:
            print(f"  {name}: {min(vals)}/{int(np.median(vals))}/{max(vals)}")
    print(f"\nRebalances with 5 selected: {len(holdings_history)}/{len(rebalance_dates)}")
    ew_rets = equity_df[MODES[0]].pct_change().dropna()
    print("\nEW monthly return distribution:")
    print(f"  mean={ew_rets.mean():.3f} median={ew_rets.median():.3f} std={ew_rets.std():.3f} min={ew_rets.min():.3f} max={ew_rets.max():.3f}")
    print("  worst months:", ", ".join(f"{d.strftime('%Y-%m')} {v:.1%}" for d, v in ew_rets.nsmallest(5).items()))
    print("  best months:", ", ".join(f"{d.strftime('%Y-%m')} {v:.1%}" for d, v in ew_rets.nlargest(5).items()))
    for h in holdings_history:
        if h["Date"].strftime("%Y-%m") == "2021-01":
            print("  2021-01 selected:", [(meta[k]["Ticker"], round(v, 3)) for k, v in h["Momentum"].items()])
    store.upsert_results(metrics, equity_df)
    print(f"Saved consolidated results to {store.OUT_DIR}")


if __name__ == "__main__":
    main()
