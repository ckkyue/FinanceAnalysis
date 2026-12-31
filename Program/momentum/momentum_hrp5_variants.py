"""2003+ SP1500 HRP5 variants with new price/fundamentals data.

Spec:
  * point-in-time SP1500, monthly rebalance, 0.1% fee
  * tech: Close > SMA50 > SMA200 (no High/Low 52-week check)
  * fund: market cap > $10B, EPS YoY > 0 (45-day reporting lag)
  * signals: RS90 (12-0 relative-strength percentile >= 90) or 12-1 momentum top 10%
  * HRP into 5 groups (Ward, 252d correlation), pick highest vol-adj momentum
  * EW / inverse-vol-60 / inverse-vol-252 weights
  * optional MMTH/MMFI overlay (monthly approximation, same as MV1)
  * optional EPS QoQ > 0 filter (latest quarter EPS vs immediately preceding quarter)
"""
from __future__ import annotations

import os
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
import momentum_hrp5_eps_2020 as mhe  # noqa: E402
import momentum_v1_sp1500_2020 as mv1  # noqa: E402
import minervini_sp1500 as msp  # noqa: E402
import fundamental_coverage as fc  # noqa: E402
import results_store as store  # noqa: E402

START_DATE = pd.Timestamp(os.environ.get("MOMENTUM_START_DATE", "2003-01-31"))
MIN_MARKET_CAP = 10_000_000_000.0
EPS_GROWTH_MIN = 0.0
TOP_FRAC = 0.10
N_CLUSTERS = 5
FEE_RATE = 0.001
FUND_LAG_DAYS = 45
CLUSTER_LOOKBACK_DAYS = 252
VOL_LOOKBACK_DAYS = 60
SIGNALS = ["RS90", "Mom12_1"]
WEIGHT_MODES = {"EW": None, "InvVol60": 60, "InvVol252": 252}
SELECTION_MODES = ["VolAdj", "Raw", "MV1"]
SECTION_SUFFIX = {"VolAdj": "", "Raw": "_RawSel", "MV1": "_MV1"}
QOQ_SELECTION_KEY = "VolAdj_QoQ"
ALL_SELECTION_KEYS = SELECTION_MODES + [QOQ_SELECTION_KEY]
QOQ_SUFFIX = "_QoQ"
CLUSTER_CAP = 0.40
VOL_TARGET = 0.20
VOL_EWMA_LAMBDA = 0.94
VOL_MIN_OBS = 21
VOL_MAX_SCALE = 1.0
RF = 0.03
RF_MONTH = (1.0 + RF) ** (1.0 / 12.0) - 1.0
VT_SUFFIX = "_VT20"


def make_mode(sig: str, smode: str, wmode: str) -> str:
    return f"HRP5_{sig}_10B_{wmode}{SECTION_SUFFIX[smode]}"


def parse_mode(mode: str) -> tuple[str, str, str, bool, bool]:
    qoq = QOQ_SUFFIX in mode
    base = mode.replace(QOQ_SUFFIX, "")
    vol_target = VT_SUFFIX in base
    base = base.replace(VT_SUFFIX, "")
    if "_RawSel" in base:
        smode = "Raw"
    elif "_MV1" in base:
        smode = "MV1"
    else:
        smode = "VolAdj"
    base = base.replace("_RawSel", "").replace("_MV1", "")
    sig = "RS90" if "_RS90_" in base else "Mom12_1"
    wmode = base.split("10B_", 1)[1]
    return sig, smode, wmode, vol_target, qoq


def cap_weights(target: pd.Series, cap: float = CLUSTER_CAP) -> pd.Series:
    """Project weights to sum 1, 0<=w<=cap (HCA cluster cap analogue)."""
    t = target[target > 0].astype(float)
    if t.empty or len(t) * cap < 1.0 - 1e-12:
        return t
    if float(t.max()) <= cap + 1e-12:
        return t
    tv = t.to_numpy(dtype=float)
    lo, hi = -1.0, float(tv.max())
    for _ in range(80):
        mid = (lo + hi) / 2.0
        sm = float(np.clip(tv - mid, 0.0, cap).sum())
        if sm > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(tv - (lo + hi) / 2.0, 0.0, cap)
    w = w / w.sum()
    return pd.Series(w, index=t.index)


def ewma_vol_scale(daily_returns: pd.DataFrame, weights: pd.Series, t: pd.Timestamp) -> float:
    """EWMA volatility-target scale (lambda=0.94, 20% target, no leverage)."""
    selected = [k for k in weights.index if float(weights.get(k, 0.0)) > 0]
    if not selected:
        return 1.0
    rets = daily_returns.loc[:t, selected]
    port_rets = (rets * weights.reindex(selected)).fillna(0.0).sum(axis=1)
    if len(port_rets) < VOL_MIN_OBS:
        return 1.0
    ewma_var = port_rets.pow(2).ewm(alpha=1.0 - VOL_EWMA_LAMBDA, adjust=False).mean().iloc[-1]
    ewma_vol = float(np.sqrt(ewma_var) * np.sqrt(252.0))
    if ewma_vol <= 0 or not np.isfinite(ewma_vol):
        return 1.0
    return float(min(VOL_TARGET / ewma_vol, VOL_MAX_SCALE))


BASE_MODES = [
    make_mode(sig, smode, wmode)
    for sig in SIGNALS for smode in SELECTION_MODES for wmode in WEIGHT_MODES
]
VOL_TARGET_MODES = [
    f"{make_mode(sig, smode, wmode)}{VT_SUFFIX}"
    for sig in SIGNALS for smode in ["VolAdj", "Raw"] for wmode in WEIGHT_MODES
]
QOQ_MODES = [
    f"{make_mode(sig, 'VolAdj', wmode)}{QOQ_SUFFIX}"
    for sig in SIGNALS for wmode in WEIGHT_MODES
] + [
    f"{make_mode(sig, 'VolAdj', wmode)}{QOQ_SUFFIX}{VT_SUFFIX}"
    for sig in SIGNALS for wmode in WEIGHT_MODES
]
BASE_MODES = BASE_MODES + VOL_TARGET_MODES + QOQ_MODES
MODES = BASE_MODES + [f"{m}_MMTH" for m in BASE_MODES if not m.endswith(VT_SUFFIX)]


def main() -> None:
    snaps = dead_mod.read_snapshots(dead_mod.INPUT_FILE)
    snaps["Ticker"] = snaps.apply(dead_mod.recover_ticker, axis=1)
    snaps["security_key"] = snaps.apply(dead_mod.security_key, axis=1)
    snaps["snapshot_date"] = pd.to_datetime(snaps["snapshot_date"])

    keys_universe = set(snaps["security_key"])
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
        (spy_monthly_all.index >= START_DATE - pd.DateOffset(months=13))
        & (spy_monthly_all.index <= end_month)
    ]
    months = monthly_index[monthly_index >= START_DATE]
    print(f"Backtest period: {months[0].date()} to {months[-1].date()} ({len(months)} months)", flush=True)

    price_cols, raw_close_cols, tech_cols, daily_ret_dict, daily_price_dict = {}, {}, {}, {}, {}
    skipped = defaultdict(int)
    for n, (key, info) in enumerate(meta.items(), 1):
        series = ohlc = None
        for ticker in reversed(info["tickers"]):
            path = original_index.get(dead_mod.normalize_ticker(ticker))
            if path is not None:
                cand, cand_ohlc = mhe.read_daily(path, ["Adj Close", "Close"])
                if cand is not None:
                    series, ohlc = cand, cand_ohlc
                    break
        if series is None:
            for bkey in base.bbg_key_candidates(info["bbg_names"], info["isins"]):
                path = bloomberg_index.get(bkey)
                if path is not None:
                    cand, cand_ohlc = mhe.read_daily(path, ["Total Return", "Close"])
                    if cand is not None:
                        series, ohlc = cand, cand_ohlc
                        break
        if series is None:
            skipped["no_price_data"] += 1
            continue
        cutoff = START_DATE - pd.DateOffset(years=2)
        series = series.loc[series.index >= cutoff]
        if isinstance(ohlc, tuple):
            ohlc = tuple(x.loc[x.index >= cutoff] for x in ohlc)
        else:
            ohlc = ohlc.loc[ohlc.index >= cutoff]
        if series.empty:
            skipped["no_price_in_window"] += 1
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
        tech_cols[key] = mhe.tech_monthly(ohlc, monthly_index)
        daily_ret_dict[key] = series.pct_change().replace([np.inf, -np.inf], np.nan).astype("float32")
        daily_price_dict[key] = series.astype("float32")
        if n % 500 == 0:
            print(f"  loaded {n:,}/{len(meta):,} securities", flush=True)

    monthly_prices = pd.DataFrame(price_cols)
    raw_closes = pd.DataFrame(raw_close_cols).reindex(index=monthly_index, columns=monthly_prices.columns)
    monthly_tech = pd.DataFrame(tech_cols).reindex(index=monthly_index, columns=monthly_prices.columns).fillna(False)
    daily_returns = pd.DataFrame(daily_ret_dict).sort_index()
    daily_prices = pd.DataFrame(daily_price_dict).sort_index()
    monthly_returns = monthly_prices.pct_change(fill_method=None)
    print(f"Loaded: {len(monthly_prices.columns):,}; skipped={dict(skipped)}", flush=True)

    print("Loading EPS / shares fundamentals...", flush=True)
    fund_files = fc.load_fundamental_tickers()
    eps_series, shares_series = mhe.load_fundamentals_for_screen(meta, fund_files)
    print(f"Securities with usable quarterly EPS: {len(eps_series):,}/{len(meta):,}", flush=True)
    print(f"Securities with usable shares-outstanding: {len(shares_series):,}/{len(meta):,}", flush=True)

    members_by_date = {pd.Timestamp(d): set(g["security_key"]) for d, g in snaps.groupby("snapshot_date")}
    snap_dates = np.array(sorted(members_by_date), dtype="datetime64[ns]")

    def members_at(t: pd.Timestamp) -> set[str]:
        idx = np.searchsorted(snap_dates, np.datetime64(t), side="right") - 1
        if idx < 0:
            return set()
        return members_by_date[pd.Timestamp(snap_dates[idx])]

    funnel = {sig: {k: [] for k in ["members", "tech", "eps", "cap", "eligible", "signal_pool", "cluster"]} for sig in SIGNALS}

    def select_for_date(t: pd.Timestamp):
        empty = {(sig, smode): None for sig in SIGNALS for smode in ALL_SELECTION_KEYS}
        members = [m for m in members_at(t) if m in monthly_prices.columns]
        pos = monthly_index.get_loc(t)
        if not members or pos < 12:
            for sig in SIGNALS:
                for vals in funnel[sig].values():
                    vals.append(0)
            return empty

        p_prev = monthly_prices.iloc[pos - 1]
        p_base = monthly_prices.iloc[pos - 12]
        p_now = monthly_prices.iloc[pos]
        mom_all = (p_prev / p_base - 1.0).reindex(members)
        ret12_0_all = (p_now / p_base - 1.0).reindex(members)
        tech_t = monthly_tech.iloc[pos]
        price_raw_t = raw_closes.iloc[pos]

        tech_ok = {m for m in members if bool(tech_t.get(m, False))}
        eps_ok = {
            m for m in tech_ok
            if np.isfinite(mhe.eps_growth_at(eps_series.get(m), t))
            and mhe.eps_growth_at(eps_series.get(m), t) > EPS_GROWTH_MIN
        }
        cap_ok = set()
        for m in eps_ok:
            shares = mhe.shares_at(shares_series.get(m), t)
            px = float(price_raw_t.get(m, np.nan))
            if np.isfinite(shares) and np.isfinite(px) and px > 0 and shares * 1e6 * px >= MIN_MARKET_CAP:
                cap_ok.add(m)
        eligible = [m for m in sorted(cap_ok) if pd.notna(mom_all.get(m)) and pd.notna(ret12_0_all.get(m))]
        for sig in SIGNALS:
            funnel[sig]["members"].append(len(members))
            funnel[sig]["tech"].append(len(tech_ok))
            funnel[sig]["eps"].append(len(eps_ok))
            funnel[sig]["cap"].append(len(cap_ok))
            funnel[sig]["eligible"].append(len(eligible))
        if len(eligible) < N_CLUSTERS:
            for sig in SIGNALS:
                funnel[sig]["signal_pool"].append(0)
                funnel[sig]["cluster"].append(0)
            return empty

        # 60-day volatility used for vol-adjusted momentum and inverse-vol weights.
        hist60 = daily_returns.loc[:t, eligible].tail(VOL_LOOKBACK_DAYS)
        vol60 = hist60.std(ddof=1).replace(0.0, np.nan)
        voladj_all = (mom_all.reindex(eligible) / vol60.reindex(eligible)).replace([np.inf, -np.inf], np.nan)

        pools = {}
        # RS90: percentile rank of 12-0 return among eligible names, keep >= 90.
        rs_vals = ret12_0_all.reindex(eligible)
        rs_rank = rs_vals.rank(pct=True) * 100.0
        rs_pool = rs_rank[rs_rank >= 90.0].index
        pools["RS90"] = list(rs_pool)

        # 12-1 momentum top decile.
        n_top = max(N_CLUSTERS, int(len(eligible) * TOP_FRAC))
        pools["Mom12_1"] = list(mom_all.reindex(eligible).nlargest(min(n_top, len(eligible))).index)

        selected_by_signal = {}
        for sig, pool in pools.items():
            pool = [m for m in pool if pd.notna(voladj_all.get(m)) and np.isfinite(voladj_all.get(m, np.nan))]
            funnel[sig]["signal_pool"].append(len(pool))
            if len(pool) < N_CLUSTERS:
                funnel[sig]["cluster"].append(0)
                continue
            pool_df = pd.DataFrame({
                "Momentum": mom_all.reindex(pool),
                "Volatility": vol60.reindex(pool),
                "Vol-adj Momentum": voladj_all.reindex(pool),
            }).dropna()
            if len(pool_df) < N_CLUSTERS:
                funnel[sig]["cluster"].append(0)
                continue
            rets = daily_returns.loc[:t, pool_df.index].tail(CLUSTER_LOOKBACK_DAYS)
            valid_cols = rets.columns[rets.notna().sum() >= 60]
            if len(valid_cols) < N_CLUSTERS:
                funnel[sig]["cluster"].append(0)
                continue
            rets = rets[valid_cols]
            corr = rets.corr(min_periods=60).fillna(0.0)
            groups = hrp.hrp_ward_groups(corr, N_CLUSTERS)
            by_group = defaultdict(list)
            for key, lab in groups.items():
                by_group[lab].append(key)
            funnel[sig]["cluster"].append(len(by_group))
            for smode in SELECTION_MODES:
                rank_col = "Vol-adj Momentum" if smode == "VolAdj" else "Momentum"
                selected = []
                cluster_map = {}
                for lab in sorted(by_group):
                    best = max(by_group[lab], key=lambda k: float(pool_df.loc[k, rank_col]))
                    selected.append(best)
                    cluster_map[best] = int(lab)
                for key in pool_df.sort_values(rank_col, ascending=False).index:
                    if len(selected) >= N_CLUSTERS:
                        break
                    if key not in selected:
                        selected.append(key)
                        cluster_map[key] = 0
                selected = selected[:N_CLUSTERS]
                selected_by_signal[(sig, smode)] = {
                    "selected": selected,
                    "cluster_map": cluster_map,
                    "score": {k: float(pool_df.loc[k, "Vol-adj Momentum"]) for k in selected},
                    "selection_score": {k: float(pool_df.loc[k, rank_col]) for k in selected},
                    "momentum": {k: float(pool_df.loc[k, "Momentum"]) for k in selected},
                }

        # EPS QoQ > 0: latest quarter EPS vs immediately preceding quarter.
        qoq_eligible = [
            m for m in eligible
            if np.isfinite(mhe.eps_qoq_growth_at(eps_series.get(m), t))
            and mhe.eps_qoq_growth_at(eps_series.get(m), t) > EPS_GROWTH_MIN
        ]
        if len(qoq_eligible) >= N_CLUSTERS:
            qoq_vol60 = vol60.reindex(qoq_eligible)
            qoq_voladj = voladj_all.reindex(qoq_eligible)
            qoq_pools = {}
            rs_vals_q = ret12_0_all.reindex(qoq_eligible)
            rs_rank_q = rs_vals_q.rank(pct=True) * 100.0
            qoq_pools["RS90"] = list(rs_rank_q[rs_rank_q >= 90.0].index)
            n_top_q = max(N_CLUSTERS, int(len(qoq_eligible) * TOP_FRAC))
            qoq_pools["Mom12_1"] = list(mom_all.reindex(qoq_eligible).nlargest(min(n_top_q, len(qoq_eligible))).index)
            for sig, pool in qoq_pools.items():
                pool = [m for m in pool if pd.notna(qoq_voladj.get(m)) and np.isfinite(qoq_voladj.get(m, np.nan))]
                if len(pool) < N_CLUSTERS:
                    continue
                pool_df = pd.DataFrame({
                    "Momentum": mom_all.reindex(pool),
                    "Volatility": qoq_vol60.reindex(pool),
                    "Vol-adj Momentum": qoq_voladj.reindex(pool),
                }).dropna()
                if len(pool_df) < N_CLUSTERS:
                    continue
                rets = daily_returns.loc[:t, pool_df.index].tail(CLUSTER_LOOKBACK_DAYS)
                valid_cols = rets.columns[rets.notna().sum() >= 60]
                if len(valid_cols) < N_CLUSTERS:
                    continue
                rets = rets[valid_cols]
                corr = rets.corr(min_periods=60).fillna(0.0)
                groups = hrp.hrp_ward_groups(corr, N_CLUSTERS)
                by_group = defaultdict(list)
                for key, lab in groups.items():
                    by_group[lab].append(key)
                selected = []
                cluster_map = {}
                for lab in sorted(by_group):
                    best = max(by_group[lab], key=lambda k: float(pool_df.loc[k, "Vol-adj Momentum"]))
                    selected.append(best)
                    cluster_map[best] = int(lab)
                for key in pool_df.sort_values("Vol-adj Momentum", ascending=False).index:
                    if len(selected) >= N_CLUSTERS:
                        break
                    if key not in selected:
                        selected.append(key)
                        cluster_map[key] = 0
                selected = selected[:N_CLUSTERS]
                selected_by_signal[(sig, QOQ_SELECTION_KEY)] = {
                    "selected": selected,
                    "cluster_map": cluster_map,
                    "score": {k: float(pool_df.loc[k, "Vol-adj Momentum"]) for k in selected},
                    "selection_score": {k: float(pool_df.loc[k, "Vol-adj Momentum"]) for k in selected},
                    "momentum": {k: float(pool_df.loc[k, "Momentum"]) for k in selected},
                }

        # MV1 mimic: weekly-return |z|<=2 filter, then vol-adj HRP5 HCA selection.
        hist_to_t = daily_prices.loc[:t]
        z = pd.Series(dtype=float)
        if not hist_to_t.empty:
            tail258 = hist_to_t.tail(258)[eligible].iloc[::-1].iloc[::5].iloc[::-1]
            weekly = tail258.pct_change(fill_method=None).dropna(how="all")
            if len(weekly) >= 3:
                hist_w = weekly.iloc[:-1]
                recent = weekly.iloc[-1]
                z = ((recent - hist_w.mean()) / hist_w.std(ddof=1)).replace([np.inf, -np.inf], np.nan).dropna()
        z_eligible = [m for m in eligible if m in z.index and abs(float(z[m])) <= 2.0]
        if len(z_eligible) >= N_CLUSTERS:
            z_vol60 = vol60.reindex(z_eligible)
            z_voladj = voladj_all.reindex(z_eligible)
            z_pools = {}
            rs_vals_z = ret12_0_all.reindex(z_eligible)
            rs_rank_z = rs_vals_z.rank(pct=True) * 100.0
            z_pools["RS90"] = list(rs_rank_z[rs_rank_z >= 90.0].index)
            n_top_z = max(N_CLUSTERS, int(len(z_eligible) * TOP_FRAC))
            z_pools["Mom12_1"] = list(mom_all.reindex(z_eligible).nlargest(min(n_top_z, len(z_eligible))).index)
            for sig, pool in z_pools.items():
                pool = [m for m in pool if pd.notna(z_voladj.get(m)) and np.isfinite(z_voladj.get(m, np.nan))]
                if len(pool) < N_CLUSTERS:
                    continue
                pool_df = pd.DataFrame({
                    "Momentum": mom_all.reindex(pool),
                    "Volatility": z_vol60.reindex(pool),
                    "Vol-adj Momentum": z_voladj.reindex(pool),
                }).dropna()
                if len(pool_df) < N_CLUSTERS:
                    continue
                rets = daily_returns.loc[:t, pool_df.index].tail(CLUSTER_LOOKBACK_DAYS)
                valid_cols = rets.columns[rets.notna().sum() >= 60]
                if len(valid_cols) < N_CLUSTERS:
                    continue
                rets = rets[valid_cols]
                corr = rets.corr(min_periods=60).fillna(0.0)
                groups = hrp.hrp_ward_groups(corr, N_CLUSTERS)
                by_group = defaultdict(list)
                for key, lab in groups.items():
                    by_group[lab].append(key)
                selected = []
                cluster_map = {}
                for lab in sorted(by_group):
                    best = max(by_group[lab], key=lambda k: float(pool_df.loc[k, "Vol-adj Momentum"]))
                    selected.append(best)
                    cluster_map[best] = int(lab)
                for key in pool_df.sort_values("Vol-adj Momentum", ascending=False).index:
                    if len(selected) >= N_CLUSTERS:
                        break
                    if key not in selected:
                        selected.append(key)
                        cluster_map[key] = 0
                selected = selected[:N_CLUSTERS]
                selected_by_signal[(sig, "MV1")] = {
                    "selected": selected,
                    "cluster_map": cluster_map,
                    "score": {k: float(pool_df.loc[k, "Vol-adj Momentum"]) for k in selected},
                    "selection_score": {k: float(pool_df.loc[k, "Vol-adj Momentum"]) for k in selected},
                    "momentum": {k: float(pool_df.loc[k, "Momentum"]) for k in selected},
                }
        return selected_by_signal

    rebalance_dates = months[:-1]
    equity = {mode: pd.Series(index=months, dtype=float) for mode in BASE_MODES}
    nav = {mode: 1.0 for mode in BASE_MODES}
    weights = {mode: pd.Series(dtype=float) for mode in BASE_MODES}
    latest_selection = None
    latest_selection_date = None
    selection_history = []

    for k, t in enumerate(rebalance_dates):
        selected_by_signal = select_for_date(t)
        targets = {}
        for mode in BASE_MODES:
            sig, smode, weight_mode, vol_target, qoq = parse_mode(mode)
            sel_key = QOQ_SELECTION_KEY if qoq else smode
            sel = selected_by_signal.get((sig, sel_key))
            if not sel:
                target = pd.Series(dtype=float)
            else:
                selected = sel["selected"]
                if weight_mode == "EW":
                    target = pd.Series(1.0 / len(selected), index=selected, dtype=float)
                else:
                    target = hrp.inverse_vol_weights(selected, t, daily_returns, WEIGHT_MODES[weight_mode])
                if smode == "MV1":
                    target = cap_weights(target, CLUSTER_CAP)
                if vol_target:
                    scale = ewma_vol_scale(daily_returns, target, t)
                    target = target * scale
                    if scale < 1.0 - 1e-12:
                        target.loc["CASH"] = 1.0 - scale
            targets[mode] = target
            all_keys = weights[mode].index.union(target.index)
            delta = target.reindex(all_keys, fill_value=0.0) - weights[mode].reindex(all_keys, fill_value=0.0)
            nav[mode] *= (1.0 - FEE_RATE * float(delta.abs().sum()))
            equity[mode].loc[t] = 1.0 if k == 0 else nav[mode]
            weights[mode] = target
        if any(sel is not None for sel in selected_by_signal.values()):
            selection_history.append((t, selected_by_signal))
        t_next = months[k + 1]
        for mode in BASE_MODES:
            r_next = monthly_returns.loc[t_next].reindex(weights[mode].index).fillna(0.0)
            if "CASH" in r_next.index:
                r_next.loc["CASH"] = RF_MONTH
            port_ret = float((weights[mode] * r_next).sum())
            nav[mode] *= (1.0 + port_ret)
            if k == len(rebalance_dates) - 1:
                equity[mode].loc[t_next] = nav[mode]
            weights[mode] = weights[mode] * (1.0 + r_next) / (1.0 + port_ret) if (1.0 + port_ret) != 0 else weights[mode]

    for smode in ALL_SELECTION_KEYS:
        for sig in SIGNALS:
            sel_dates = [
                t for t, selmap in selection_history
                if selmap.get((sig, smode)) is not None
            ]
            print(
                f"Earliest selection {sig}/{smode}: "
                f"{sel_dates[0].date() if sel_dates else None} ({len(sel_dates)} months)",
                flush=True,
            )

    # Latest completed month-end signal (current holdings), no next-month return needed.
    latest_selection = select_for_date(months[-1])
    latest_selection_date = months[-1]

    equity_df = pd.DataFrame({mode: equity[mode].values for mode in BASE_MODES}, index=months)
    for ticker in ["SPY", "QQQ"]:
        m = benchmarks[ticker].resample("ME").last().reindex(months)
        equity_df[ticker] = m / m.iloc[0]

    # MMTH/MMFI monthly overlay.
    mmth = mv1.load_tv_series("Price data/MMTH_*.csv")
    mmfi = mv1.load_tv_series("Price data/MMFI_*.csv")
    for mode in BASE_MODES:
        if mode.endswith(VT_SUFFIX):
            continue
        equity_df[f"{mode}_MMTH"] = mv1.apply_mmth_mmfi_overlay(
            equity_df[mode], months, mmth, mmfi, fee_rate=FEE_RATE
        )

    metrics = pd.DataFrame([
        {"Portfolio": col, **msp.compute_metrics(equity_df[col])}
        for col in equity_df.columns
    ])
    print("\nMetrics (monthly returns, annualized sqrt(12)):")
    print(metrics.to_string(index=False))
    print("\nFilter funnel (monthly min/median/max):")
    for sig in SIGNALS:
        print(f"  {sig}:")
        for name, vals in funnel[sig].items():
            if vals:
                print(f"    {name}: {min(vals)}/{int(np.median(vals))}/{max(vals)}")

    holdings_rows = []
    if latest_selection and latest_selection_date is not None:
        selection_specs = [
            (sel_key, sel_key, False) for sel_key in SELECTION_MODES
        ] + [(QOQ_SELECTION_KEY, "VolAdj", True)]
        for sig in SIGNALS:
            for sel_key, smode, is_qoq in selection_specs:
                sel = latest_selection.get((sig, sel_key))
                if not sel:
                    continue
                for key in sel["selected"]:
                    info = meta.get(key, {})
                    for wmode in WEIGHT_MODES:
                        base_mode = make_mode(sig, smode, wmode) + (QOQ_SUFFIX if is_qoq else "")
                        vt_flags = [False, True] if smode in ("VolAdj", "Raw") else [False]
                        for vol_target in vt_flags:
                            mode = base_mode + (VT_SUFFIX if vol_target else "")
                            if wmode == "EW":
                                target = pd.Series(1.0 / len(sel["selected"]), index=sel["selected"], dtype=float)
                            else:
                                target = hrp.inverse_vol_weights(sel["selected"], latest_selection_date, daily_returns, WEIGHT_MODES[wmode])
                            if smode == "MV1":
                                target = cap_weights(target, CLUSTER_CAP)
                            if vol_target:
                                scale = ewma_vol_scale(daily_returns, target, latest_selection_date)
                                target = target * scale
                            w = float(target.loc[key]) if key in target.index else 0.0
                            holdings_rows.append({
                                "Strategy": mode,
                                "Side": "Long",
                                "Ticker": info.get("Ticker", key),
                                "Bloomberg Name": info.get("Bloomberg Name", ""),
                                "Company Name": info.get("Company Name", ""),
                                "ISIN": info.get("ISIN", ""),
                                "Weight": w,
                                "Momentum": sel["momentum"].get(key, np.nan),
                                "Rebalance Date": latest_selection_date.date().isoformat(),
                            })
    holdings_df = pd.DataFrame(holdings_rows)
    store.upsert_results(metrics, equity_df, holdings_df)

    # Dedicated 2-panel plots: VolAdj selection and Raw-momentum selection.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save_variant_plot(path: Path, cols: list[str], title: str) -> None:
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(15, 11), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )
        for col in cols:
            if col in {"SPY", "QQQ"}:
                lw = 1.7
            elif col.endswith("_MMTH"):
                lw = 1.0
            else:
                lw = 1.2
            ax1.plot(equity_df.index, equity_df[col], label=col, lw=lw)
            dd = equity_df[col] / equity_df[col].cummax() - 1.0
            ax2.plot(equity_df.index, dd, lw=0.9, label=col)
        ax1.set_title(title)
        ax1.set_ylabel("Growth of $1")
        ax1.grid(alpha=0.25)
        ax1.legend(fontsize=6, ncol=3)
        ax2.set_ylabel("Drawdown")
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    bench_cols = [c for c in equity_df.columns if c in {"SPY", "QQQ"}]
    for smode, suffix, title_name in [
        ("VolAdj", "", "vol-adj momentum selection"),
        ("Raw", "_raw_sel", "raw momentum selection (vol only in weights)"),
        ("MV1", "_mv1", "vol-adj selection + weekly |z|<=2 + HCA/cap40"),
        ("VT20", "_vt20", "EWMA vol targeting 20% (no weekly z, no overlay)"),
        ("QoQ", "_qoq", "vol-adj selection + EPS QoQ > 0"),
    ]:
        def _belongs(c: str) -> bool:
            if c in bench_cols:
                return True
            if smode == "QoQ":
                return QOQ_SUFFIX in c
            if smode == "VT20":
                return c.endswith(VT_SUFFIX) and QOQ_SUFFIX not in c
            if smode == "Raw":
                return "_RawSel" in c
            if smode == "MV1":
                return "_MV1" in c
            return (
                "_RawSel" not in c
                and "_MV1" not in c
                and QOQ_SUFFIX not in c
                and not c.endswith(VT_SUFFIX)
            )
        cols = [c for c in equity_df.columns if _belongs(c)]
        path = store.OUT_DIR / f"momentum_hrp5_2003{suffix}.png"
        save_variant_plot(
            path, cols,
            f"HRP5 variants SP1500 ({months[0].year}+): RS90 / 12-1 momentum, cap>$10B, EPS YoY>0, SMA50>200 - {title_name}",
        )
        print(f"Saved chart: {path}")


if __name__ == "__main__":
    main()
