"""SP1500 12-1 momentum: HRP/Ward 5-cluster, pick 1 top-momentum stock per cluster.

At each monthly rebalance:
  1. Point-in-time SP1500 members with ADV60 median >= $10m and finite 12-1 momentum.
  2. Select top 10% by momentum.
  3. Cluster them into 5 groups using Ward linkage on HRP correlation distance
     (252-day daily-return window), then pick highest-momentum stock in each group.
  4. Hold 5 stocks; test equal-weight, inverse 60d vol, and inverse 252d vol.
Fees: 0.1% per transaction (turnover * rate on each leg).
"""
from pathlib import Path
from collections import defaultdict
import os
import sys
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Program" / "constituents"))
sys.path.insert(0, str(ROOT / "Program" / "momentum"))
import sp1500_dead_stocks as dead_mod  # noqa: E402
import momentum_12_1 as base  # noqa: E402
import results_store as store  # noqa: E402

INPUT_FILE = base.INPUT_FILE
PARQUET_DIR = base.PARQUET_DIR
BLOOMBERG_DIR = base.BLOOMBERG_DIR
OUTPUT_DIR = base.OUTPUT_DIR
MIN_ADV = 10_000_000.0
TOP_FRAC = 0.10
N_CLUSTERS = 5
FEE_RATE = 0.001
RF = 0.03
CLUSTER_LOOKBACK_DAYS = 252
MOM_VOL_WINDOW = int(os.environ.get("MOM_VOL_WINDOW", "252"))
RANK_MODE = os.environ.get("RANK_MODE", "raw").strip().lower()
OUTPUT_PREFIX = "hrp5_voladj" if RANK_MODE == "voladj" else "hrp5"
if RANK_MODE == "voladj":
    MODES = ["HRP5_VolAdj_EW", "HRP5_VolAdj_InvVol60", "HRP5_VolAdj_InvVol252"]
    VOL_WINDOWS = {"HRP5_VolAdj_InvVol60": 60, "HRP5_VolAdj_InvVol252": 252}
else:
    MODES = ["HRP5_EW", "HRP5_InvVol60", "HRP5_InvVol252"]
    VOL_WINDOWS = {"HRP5_InvVol60": 60, "HRP5_InvVol252": 252}


def load_snapshots_and_meta():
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
    return snaps, meta


def hrp_ward_groups(corr: pd.DataFrame, n_clusters: int) -> dict[str, int]:
    """Ward-linkage hierarchical groups using HRP correlation distance."""
    arr = corr.fillna(0.0).to_numpy(dtype=float, copy=True)
    arr = 0.5 * (arr + arr.T)
    np.fill_diagonal(arr, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - arr), 0.0, 1.0))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=True), method="ward")
    labels = fcluster(link, t=n_clusters, criterion="maxclust")
    return {col: int(lab) for col, lab in zip(corr.columns, labels)}


def inverse_vol_weights(selected: list[str], t: pd.Timestamp,
                        daily_returns: pd.DataFrame, window: int) -> pd.Series:
    rets = daily_returns.loc[:t, selected].tail(window)
    vol = rets.std(ddof=1).replace(0.0, np.nan)
    if vol.isna().any():
        med = vol.median()
        if pd.isna(med):
            return pd.Series(1.0 / len(selected), index=selected, dtype=float)
        vol = vol.fillna(med)
    inv = 1.0 / vol
    return inv / inv.sum()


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


def main() -> None:
    print("Reading snapshots...", flush=True)
    snaps, meta = load_snapshots_and_meta()
    print(f"Securities in snapshots: {len(meta):,}", flush=True)

    original_index = base.build_parquet_index(PARQUET_DIR)
    bloomberg_index = base.build_parquet_index(BLOOMBERG_DIR)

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

    price_cols = {}
    adv_cols = {}
    daily_ret_dict = {}
    skipped = defaultdict(int)
    for n, (key, info) in enumerate(meta.items(), 1):
        series = None
        adv_series = None
        used_path = None
        for ticker in reversed(info["tickers"]):
            path = original_index.get(dead_mod.normalize_ticker(ticker))
            if path is not None:
                candidate, candidate_adv = base.read_price_and_adv(path, ["Adj Close", "Close"])
                if candidate is not None:
                    series, adv_series, used_path = candidate, candidate_adv, path
                    break
        if series is None:
            for bkey in base.bbg_key_candidates(info["bbg_names"], info["isins"]):
                path = bloomberg_index.get(bkey)
                if path is not None:
                    candidate, candidate_adv = base.read_price_and_adv(path, ["Total Return", "Close"])
                    if candidate is not None:
                        series, adv_series, used_path = candidate, candidate_adv, path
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
        if monthly.notna().any():
            price_cols[key] = monthly
            if adv_series is not None:
                adv_cols[key] = adv_series.reindex(monthly_index)
            daily_ret_dict[key] = series.pct_change().replace([np.inf, -np.inf], np.nan).astype("float32")
        else:
            skipped["no_monthly_data"] += 1
        if n % 500 == 0:
            print(f"  loaded {n:,}/{len(meta):,} securities", flush=True)

    monthly_prices = pd.DataFrame(price_cols)
    monthly_adv = pd.DataFrame(adv_cols).reindex(index=monthly_index, columns=monthly_prices.columns)
    daily_returns = pd.DataFrame(daily_ret_dict).sort_index()
    monthly_returns = monthly_prices.pct_change(fill_method=None)
    print(f"Loaded: {len(monthly_prices.columns):,} securities; skipped={dict(skipped)}", flush=True)
    print(f"Daily returns matrix: {daily_returns.shape}", flush=True)

    members_by_date = {
        pd.Timestamp(d): set(g["security_key"]) for d, g in snaps.groupby("snapshot_date")
    }
    snap_dates = np.array(sorted(members_by_date), dtype="datetime64[ns]")

    def members_at(t: pd.Timestamp) -> set[str]:
        idx = np.searchsorted(snap_dates, np.datetime64(t), side="right") - 1
        if idx < 0:
            return set()
        return members_by_date[pd.Timestamp(snap_dates[idx])]

    top_counts = []
    cluster_counts = []
    eligible_counts = []

    def select_hrp5(t: pd.Timestamp):
        members = members_at(t)
        pos = monthly_index.get_loc(t)
        if not members or pos < 12:
            return [], {}, {}
        p_prev = monthly_prices.iloc[pos - 1]
        p_base = monthly_prices.iloc[pos - 12]
        momentum = (p_prev / p_base - 1.0).reindex(list(members))
        adv = monthly_adv.iloc[pos].reindex(list(members))
        momentum = momentum[np.isfinite(momentum) & (adv >= MIN_ADV)].dropna()
        eligible_counts.append(len(momentum))
        if len(momentum) < N_CLUSTERS:
            return [], {}, {}, {}
        if RANK_MODE == "voladj":
            hist = daily_returns.loc[:t, momentum.index].tail(MOM_VOL_WINDOW)
            vol = hist.std(ddof=1).where(hist.notna().sum() >= min(60, MOM_VOL_WINDOW))
            score = (momentum / vol.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
            score = score.replace([np.inf, -np.inf], np.nan).dropna()
            if len(score) < N_CLUSTERS:
                return [], {}, {}, {}
        else:
            score = momentum
        n_top = max(N_CLUSTERS, int(len(score) * TOP_FRAC))
        top = score.nlargest(n_top)
        top_counts.append(len(top))

        rets = daily_returns.loc[:t, top.index].tail(CLUSTER_LOOKBACK_DAYS)
        valid_cols = rets.columns[rets.notna().sum() >= 60]
        if len(valid_cols) < N_CLUSTERS:
            return [], {}, {}, {}
        rets = rets[valid_cols]
        corr = rets.corr(min_periods=60)
        if corr.isna().any().any():
            corr = corr.fillna(0.0)
        groups = hrp_ward_groups(corr, N_CLUSTERS)
        by_group = defaultdict(list)
        for key, lab in groups.items():
            by_group[lab].append(key)
        cluster_counts.append(len(by_group))

        selected = []
        cluster_map = {}
        for lab in sorted(by_group):
            members_group = by_group[lab]
            best = max(members_group, key=lambda k: float(top[k]))
            selected.append(best)
            cluster_map[best] = int(lab)
        # Ensure exactly 5 stocks if Ward returned fewer than 5 non-empty groups.
        for key in top.index:
            if len(selected) >= N_CLUSTERS:
                break
            if key not in selected:
                selected.append(key)
                cluster_map[key] = 0
        selected = selected[:N_CLUSTERS]
        score_map = {k: float(top[k]) for k in selected}
        raw_map = {k: float(momentum[k]) for k in selected}
        return selected, score_map, raw_map, cluster_map

    rebalance_dates = months[:-1]
    equity = {mode: pd.Series(index=months, dtype=float) for mode in MODES}
    nav = {mode: 1.0 for mode in MODES}
    weights = {mode: pd.Series(dtype=float) for mode in MODES}
    history_rows = []

    for k, t in enumerate(rebalance_dates):
        selected, score_map, raw_map, cluster_map = select_hrp5(t)
        targets = {}
        for mode in MODES:
            if not selected:
                target = pd.Series(dtype=float)
            elif mode.endswith("_EW"):
                target = pd.Series(1.0 / len(selected), index=selected, dtype=float)
            else:
                target = inverse_vol_weights(selected, t, daily_returns, VOL_WINDOWS[mode])
            targets[mode] = target
            all_keys = weights[mode].index.union(target.index)
            delta = target.reindex(all_keys, fill_value=0.0) - weights[mode].reindex(all_keys, fill_value=0.0)
            fee = FEE_RATE * float(delta.abs().sum())
            nav[mode] *= (1.0 - fee)
            equity[mode].loc[t] = 1.0 if k == 0 else nav[mode]
            weights[mode] = target

        if selected:
            for key in selected:
                info = meta[key]
                row = {
                    "Date": t.date().isoformat(),
                    "Cluster": cluster_map.get(key, 0),
                    "Ticker": info["Ticker"],
                    "Bloomberg Name": info["Bloomberg Name"],
                    "Company Name": info["Company Name"],
                    "ISIN": info["ISIN"],
                    "Momentum": raw_map[key],
                    "Rank Score": score_map[key],
                }
                for mode in MODES:
                    row[mode + "_Weight"] = float(targets[mode].get(key, 0.0))
                history_rows.append(row)

        t_next = months[k + 1]
        for mode in MODES:
            r_next = monthly_returns.loc[t_next].reindex(weights[mode].index).fillna(0.0)
            port_ret = float((weights[mode] * r_next).sum())
            nav[mode] *= (1.0 + port_ret)
            if k == len(rebalance_dates) - 1:
                equity[mode].loc[t_next] = nav[mode]
            weights[mode] = weights[mode] * (1.0 + r_next) / (1.0 + port_ret) if (1.0 + port_ret) != 0 else weights[mode]

    benchmark_equity = pd.DataFrame(index=months)
    for ticker, series in benchmarks.items():
        m = series.resample("ME").last().reindex(months)
        benchmark_equity[ticker] = m / m.iloc[0]
    equity_df = pd.DataFrame({mode: equity[mode].values for mode in MODES}, index=months)
    equity_df["SPY"] = benchmark_equity["SPY"].values
    equity_df["QQQ"] = benchmark_equity["QQQ"].values

    metrics = pd.DataFrame([
        {"Portfolio": col, **compute_metrics(equity_df[col])}
        for col in equity_df.columns
    ])
    print("\nMetrics:")
    print(metrics.to_string(index=False))
    print(f"\nLiquidity filter: ADV{base.ADV_WINDOW} median >= ${MIN_ADV/1_000_000:.0f}m; top {TOP_FRAC:.0%} candidates")
    if eligible_counts:
        print(f"Eligible universe min/median/max: "
              f"{min(eligible_counts)}/{int(np.median(eligible_counts))}/{max(eligible_counts)}")
    if top_counts:
        print(f"Top-10% candidate count min/median/max: "
              f"{min(top_counts)}/{int(np.median(top_counts))}/{max(top_counts)}")
    if cluster_counts:
        print(f"Non-empty cluster count min/max: {min(cluster_counts)}/{max(cluster_counts)}")

    holdings_rows = []
    if history_rows:
        hist_df = pd.DataFrame(history_rows)
        latest = hist_df[hist_df["Date"] == hist_df["Date"].max()]
        for _, row in latest.iterrows():
            for mode in MODES:
                holdings_rows.append({
                    "Strategy": mode,
                    "Side": "Long",
                    "Ticker": row.get("Ticker", ""),
                    "Bloomberg Name": row.get("Bloomberg Name", ""),
                    "Company Name": row.get("Company Name", ""),
                    "ISIN": row.get("ISIN", ""),
                    "Weight": float(row.get(mode + "_Weight", 0.0)),
                    "Momentum": float(row.get("Momentum", np.nan)) if pd.notna(row.get("Momentum", np.nan)) else np.nan,
                    "Rebalance Date": row.get("Date", ""),
                })
    holdings_df = pd.DataFrame(holdings_rows)
    store.upsert_results(metrics, equity_df, holdings_df)
    print(f"Saved consolidated HRP5 results to {store.OUT_DIR}")


if __name__ == "__main__":
    main()
