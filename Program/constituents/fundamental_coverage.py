"""Check fundamentals-file coverage for the SP1500 universe.

Examples:
    python Program/constituents/fundamental_coverage.py 2020
    python Program/constituents/fundamental_coverage.py --year 2015
    python Program/constituents/fundamental_coverage.py --year 2020 --single-year

Default (no arguments) uses the 2015-onward SP1500 universe.
Coverage is based on existence of `Fundamentals/<TICKER>_fundamentals_*.csv`.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Program" / "constituents"))
import sp1500_dead_stocks as dm  # noqa: E402

FUND_DIR = ROOT / "Fundamentals"
SNAPSHOT_FILE = dm.INPUT_FILE
DEAD_FILE = ROOT / "Result" / "constituents" / "sp1500_dead_stocks.csv"
FUND_FILE_RE = re.compile(r"^(.+)_fundamentals_(\d{4}-\d{2}-\d{2})\.csv$")


def load_fundamental_tickers() -> dict[str, list[tuple[str, str]]]:
    """Map ticker prefix -> list of (file_date, filename) fundamentals files."""
    tickers: dict[str, list[tuple[str, str]]] = {}
    for filename in os.listdir(FUND_DIR):
        m = FUND_FILE_RE.match(filename)
        if m:
            ticker, date = m.group(1), m.group(2)
            tickers.setdefault(ticker, []).append((date, filename))
    return tickers


def match_fundamental_keys(ticker: str, fund_tickers: set[str]) -> set[str]:
    """Return matching fundamentals ticker keys, trying common ticker variants."""
    raw = ticker.strip()
    norm = dm.normalize_ticker(ticker)
    dotted = raw.replace("/", ".")
    candidates = {
        raw,
        norm,
        dotted,
        dotted.replace(".", "-"),
        raw.replace(".", "-"),
        raw.replace("/", "-"),
        raw.replace(".", "-").replace("/", "-"),
    }
    return {c for c in candidates if c in fund_tickers}


def get_security_tickers(snaps: pd.DataFrame, cutoff: pd.Timestamp) -> dict[str, list[str]]:
    subset = snaps[snaps["snapshot_date"] >= cutoff]
    grouped = subset.groupby("security_key")["Ticker"].apply(
        lambda s: list(dict.fromkeys(t.strip() for t in s if t.strip()))
    )
    return grouped.to_dict()


def match_securities(
    security_tickers: dict[str, list[str]], fund_tickers: set[str]
) -> dict[str, list[str]]:
    matched: dict[str, list[str]] = {}
    for key, tickers in security_tickers.items():
        hits = set()
        for ticker in tickers:
            hits |= match_fundamental_keys(ticker, fund_tickers)
        if hits:
            matched[key] = sorted(hits)
    return matched


def coverage_summary(
    snaps: pd.DataFrame, fund_tickers: set[str], start: pd.Timestamp, end: pd.Timestamp, label: str
) -> dict:
    subset = snaps[(snaps["snapshot_date"] >= start) & (snaps["snapshot_date"] <= end)]
    keys = subset["security_key"].dropna().unique()
    sec_tickers = get_security_tickers(subset, start)
    matched = match_securities(sec_tickers, fund_tickers)
    matched_keys = [k for k in keys if k in matched]
    n_keys = len(keys)
    n_matched = len(matched_keys)
    return {
        "label": label,
        "snapshots": subset["snapshot_date"].nunique(),
        "universe": n_keys,
        "matched": n_matched,
        "missing": n_keys - n_matched,
        "coverage": n_matched / n_keys if n_keys else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "year",
        nargs="?",
        type=int,
        default=None,
        help="calendar year for cutoff/single-year check (default: 2015)",
    )
    parser.add_argument("--year", dest="year_opt", type=int, default=None, help="same as positional year")
    parser.add_argument(
        "--single-year",
        action="store_true",
        help="show coverage for snapshots in that calendar year only",
    )
    parser.add_argument("--csv", type=Path, default=None, help="optional path to save yearly coverage CSV")
    args = parser.parse_args()

    year = args.year_opt if args.year_opt is not None else args.year
    if year is None:
        year = 2015
    cutoff = pd.Timestamp(f"{year}-01-01")

    snaps = dm.read_snapshots(SNAPSHOT_FILE)
    snaps["Ticker"] = snaps.apply(dm.recover_ticker, axis=1)
    snaps["security_key"] = snaps.apply(dm.security_key, axis=1)
    snaps["snapshot_date"] = pd.to_datetime(snaps["snapshot_date"])

    fund = load_fundamental_tickers()
    fund_tickers = set(fund)
    print(f"Fundamentals/ : {sum(len(v) for v in fund.values()):,} files, {len(fund_tickers):,} unique tickers")
    print(f"SP1500 snapshot range: {snaps['snapshot_date'].min().date()} to {snaps['snapshot_date'].max().date()}")

    if args.single_year:
        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year}-12-31")
        s = coverage_summary(snaps, fund_tickers, start, end, f"{year} snapshots")
        print(f"\n{s['label']}: {s['matched']:,}/{s['universe']:,} = {s['coverage']:.1%} "
              f"({s['snapshots']} snapshots; missing {s['missing']:,})")
        return

    # Coverage for snapshots from cutoff onward.
    overall = coverage_summary(
        snaps, fund_tickers, cutoff, snaps["snapshot_date"].max(), f"{year}+ overall"
    )
    print(f"\n{overall['label']} ({overall['snapshots']} snapshots from {cutoff.date()}):")
    print(f"  unique securities: {overall['universe']:,}")
    print(f"  with fundamentals: {overall['matched']:,} ({overall['coverage']:.1%})")
    print(f"  missing: {overall['missing']:,}")

    # Live/dead split using the current dead-stock list.
    sec_tickers = get_security_tickers(snaps, cutoff)
    matched = match_securities(sec_tickers, fund_tickers)
    if DEAD_FILE.exists():
        dead = pd.read_csv(DEAD_FILE)
        dead_tickers = set(dead["Ticker"].astype(str).map(dm.normalize_ticker))
        sec_is_dead = {
            key: all(dm.normalize_ticker(t) in dead_tickers for t in tickers)
            for key, tickers in sec_tickers.items()
        }
        print(f"\nLive/dead split ({year}+ dead list):")
        for label, is_dead in [("dead", True), ("live", False)]:
            keys = [k for k, v in sec_is_dead.items() if v == is_dead]
            n_matched = sum(1 for k in keys if k in matched)
            cov = n_matched / len(keys) if keys else float("nan")
            print(f"  {label}: {n_matched:,}/{len(keys):,} = {cov:.1%}")

    # Yearly snapshot coverage from cutoff onward.
    rows = []
    for yr in range(year, snaps["snapshot_date"].max().year + 1):
        s = coverage_summary(
            snaps, fund_tickers, pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr}-12-31"), str(yr)
        )
        if s["universe"]:
            rows.append(s)
    if rows:
        print("\nYearly coverage:")
        for s in rows:
            print(f"  {s['label']}: {s['matched']:,}/{s['universe']:,} = {s['coverage']:.1%}")
        if args.csv:
            out = pd.DataFrame(rows)
            out.to_csv(args.csv, index=False)
            print(f"\nSaved yearly coverage to {args.csv}")


if __name__ == "__main__":
    main()
