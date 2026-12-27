"""
US sector / industry / sub-industry ETF universe coverage scan.

Extracts a curated universe of US-listed sector, industry and sub-industry ETFs
from the major issuer families (State Street SPDR, iShares, Invesco, First Trust,
VanEck, plus a few Vanguard/Fidelity/ALPS broad sector alternatives), pulls the
longest available daily price history for each ticker from Yahoo Finance via the
cached OOP data provider, and reports:

1. Per-ticker history coverage (first date, last date, trading days, years).
2. Coverage by sector and by inception era.
3. The limiting tickers for the common history window.
4. Recommended tiered universe:
   - Tier A: earliest fund per GICS sector (maximise common history across the
     full 11-sector coverage).
   - Tier B: earliest fund per industry/sub-industry focus (all picks available
     before a configurable "old core" cutoff, default 2008-12-31).
   - Tier C: remaining newer/finer sub-industry funds (extended/dynamic sleeve).

Outputs are written to "Result/sector_rotation/subsector_coverage/":
- subsector_etf_coverage.csv
- subsector_etf_recommendations.csv

Run from anywhere (the script resolves the repository root itself):

    MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/subsector_coverage.py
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

from core.data.calendar import MarketClock
from core.data.factory import build_price_provider

# ==============================================================================
# 2. CONSTANTS & CANDIDATE UNIVERSE
# ==============================================================================
PRICE_HISTORY_START: str = "1986-01-01"
OUTPUT_DIR: str = "Result/sector_rotation/subsector_coverage"
OUTPUT_COVERAGE: str = f"{OUTPUT_DIR}/subsector_etf_coverage.csv"
OUTPUT_RECOMMENDATIONS: str = f"{OUTPUT_DIR}/subsector_etf_recommendations.csv"
OLD_CORE_CUTOFF: str = "2008-12-31"

# Candidate universe: (ticker, fund name, GICS sector, focus/subgroup label)
# Sources: State Street SPDR product lineup (Sep 2026), iShares product list
# (Sep 2026), Invesco ETF list (Dec 2026), issuer/ETF database listings.
CANDIDATES: list[tuple[str, str, str, str]] = [
    # ---------------- Energy ----------------
    ("XLE", "Energy Select Sector SPDR", "Energy", "Broad sector"),
    ("XOP", "SPDR S&P Oil & Gas Exploration & Production", "Energy", "Oil & gas E&P"),
    ("XES", "SPDR S&P Oil & Gas Equipment & Services", "Energy", "Oil & gas equipment & services"),
    ("IYE", "iShares U.S. Energy", "Energy", "Broad sector"),
    ("IEO", "iShares U.S. Oil & Gas Exploration & Production", "Energy", "Oil & gas E&P"),
    ("IEZ", "iShares U.S. Oil Equipment & Services", "Energy", "Oil & gas equipment & services"),
    ("OIH", "VanEck Oil Services", "Energy", "Oil & gas equipment & services"),
    ("PXE", "Invesco Energy Exploration & Production", "Energy", "Oil & gas E&P"),
    ("PXJ", "Invesco Oil & Gas Services", "Energy", "Oil & gas equipment & services"),
    ("FCG", "First Trust Natural Gas", "Energy", "Natural gas"),
    ("FXN", "First Trust Energy AlphaDEX", "Energy", "Broad sector"),
    ("PSCE", "Invesco S&P SmallCap Energy", "Energy", "Small-cap energy"),
    ("CRAK", "VanEck Oil Refiners", "Energy", "Oil refiners"),
    # ---------------- Materials ----------------
    ("XLB", "Materials Select Sector SPDR", "Materials", "Broad sector"),
    ("IYM", "iShares U.S. Basic Materials", "Materials", "Broad sector"),
    ("PYZ", "Invesco DWA Basic Materials Momentum", "Materials", "Broad sector"),
    ("XME", "SPDR S&P Metals & Mining", "Materials", "Metals & mining"),
    ("PICK", "iShares MSCI Global Metals & Mining Producers", "Materials", "Metals & mining"),
    ("RING", "iShares MSCI Global Gold Miners", "Materials", "Gold miners"),
    ("GDX", "VanEck Gold Miners", "Materials", "Gold miners"),
    ("GDXJ", "VanEck Junior Gold Miners", "Materials", "Junior gold miners"),
    ("SLVP", "iShares MSCI Global Silver & Metals Miners", "Materials", "Silver miners"),
    ("ICOP", "iShares Copper & Metals Mining", "Materials", "Copper miners"),
    ("ILIT", "iShares Lithium Miners & Producers", "Materials", "Lithium miners"),
    ("WOOD", "iShares Global Timber & Forestry", "Materials", "Timber & forestry"),
    ("VEGI", "iShares MSCI Agriculture Producers", "Materials", "Agriculture producers"),
    ("PSCM", "Invesco S&P SmallCap Materials", "Materials", "Small-cap materials"),
    # ---------------- Industrials ----------------
    ("XLI", "Industrial Select Sector SPDR", "Industrials", "Broad sector"),
    ("IYJ", "iShares U.S. Industrials", "Industrials", "Broad sector"),
    ("PRN", "Invesco DWA Industrials Momentum", "Industrials", "Broad sector"),
    ("FXR", "First Trust Industrials AlphaDEX", "Industrials", "Broad sector"),
    ("ITA", "iShares U.S. Aerospace & Defense", "Industrials", "Aerospace & defense"),
    ("XAR", "SPDR S&P Aerospace & Defense", "Industrials", "Aerospace & defense"),
    ("PPA", "Invesco Aerospace & Defense", "Industrials", "Aerospace & defense"),
    ("AIRR", "First Trust RBA American Industrial Renaissance", "Industrials", "Industrial renaissance"),
    ("PKB", "Invesco Building & Construction", "Industrials", "Building & construction"),
    ("IYT", "iShares U.S. Transportation Average", "Industrials", "Transportation"),
    ("XTN", "SPDR S&P Transportation", "Industrials", "Transportation"),
    ("PSCI", "Invesco S&P SmallCap Industrials", "Industrials", "Small-cap industrials"),
    # ---------------- Consumer Discretionary ----------------
    ("XLY", "Consumer Discretionary Select Sector SPDR", "Consumer Discretionary", "Broad sector"),
    ("IYC", "iShares U.S. Consumer Discretionary", "Consumer Discretionary", "Broad sector"),
    ("FXD", "First Trust Consumer Discretionary AlphaDEX", "Consumer Discretionary", "Broad sector"),
    ("PEZ", "Invesco DWA Consumer Cyclicals Momentum", "Consumer Discretionary", "Broad sector"),
    ("XRT", "SPDR S&P Retail", "Consumer Discretionary", "Retail"),
    ("PSCD", "Invesco S&P SmallCap Consumer Discretionary", "Consumer Discretionary", "Small-cap discretionary"),
    ("ITB", "iShares U.S. Home Construction", "Consumer Discretionary", "Home construction"),
    ("XHB", "SPDR S&P Homebuilders", "Consumer Discretionary", "Homebuilders"),
    # ---------------- Consumer Staples ----------------
    ("XLP", "Consumer Staples Select Sector SPDR", "Consumer Staples", "Broad sector"),
    ("IYK", "iShares U.S. Consumer Staples", "Consumer Staples", "Broad sector"),
    ("FXG", "First Trust Consumer Staples AlphaDEX", "Consumer Staples", "Broad sector"),
    ("PSL", "Invesco DWA Consumer Staples Momentum", "Consumer Staples", "Broad sector"),
    ("PBJ", "Invesco Food & Beverage", "Consumer Staples", "Food & beverage"),
    ("PSCC", "Invesco S&P SmallCap Consumer Staples", "Consumer Staples", "Small-cap staples"),
    # ---------------- Health Care ----------------
    ("XLV", "Health Care Select Sector SPDR", "Health Care", "Broad sector"),
    ("IYH", "iShares U.S. Healthcare", "Health Care", "Broad sector"),
    ("FXH", "First Trust Health Care AlphaDEX", "Health Care", "Broad sector"),
    ("PTH", "Invesco DWA Healthcare Momentum", "Health Care", "Broad sector"),
    ("XBI", "SPDR S&P Biotech", "Health Care", "Biotech"),
    ("IBB", "iShares Biotechnology", "Health Care", "Biotech"),
    ("PBE", "Invesco Biotechnology & Genome", "Health Care", "Biotech"),
    ("FBT", "First Trust NYSE Arca Biotechnology", "Health Care", "Biotech"),
    ("BBH", "VanEck Biotech", "Health Care", "Biotech"),
    ("XPH", "SPDR S&P Pharmaceuticals", "Health Care", "Pharmaceuticals"),
    ("IHE", "iShares U.S. Pharmaceuticals", "Health Care", "Pharmaceuticals"),
    ("PJP", "Invesco Pharmaceuticals", "Health Care", "Pharmaceuticals"),
    ("PPH", "VanEck Pharmaceutical", "Health Care", "Pharmaceuticals"),
    ("XHE", "SPDR S&P Health Care Equipment", "Health Care", "Health care equipment"),
    ("IHI", "iShares U.S. Medical Devices", "Health Care", "Medical devices"),
    ("XHS", "SPDR S&P Health Care Services", "Health Care", "Health care services"),
    ("IHF", "iShares U.S. Healthcare Providers", "Health Care", "Healthcare providers"),
    ("PSCH", "Invesco S&P SmallCap Health Care", "Health Care", "Small-cap health care"),
    # ---------------- Financials ----------------
    ("XLF", "Financial Select Sector SPDR", "Financials", "Broad sector"),
    ("IYF", "iShares U.S. Financials", "Financials", "Broad sector"),
    ("FXO", "First Trust Financials AlphaDEX", "Financials", "Broad sector"),
    ("PFI", "Invesco DWA Financial Momentum", "Financials", "Broad sector"),
    ("IYG", "iShares U.S. Financial Services", "Financials", "Financial services"),
    ("KRE", "SPDR S&P Regional Banking", "Financials", "Regional banks"),
    ("KBE", "SPDR S&P Bank", "Financials", "Banks"),
    ("IAT", "iShares U.S. Regional Banks", "Financials", "Regional banks"),
    ("KBWB", "Invesco KBW Bank", "Financials", "Banks"),
    ("KBWR", "Invesco KBW Regional Banking", "Financials", "Regional banks"),
    ("QABA", "First Trust NASDAQ ABA Community Bank", "Financials", "Community banks"),
    ("KCE", "SPDR S&P Capital Markets", "Financials", "Capital markets"),
    ("IAI", "iShares U.S. Broker-Dealers & Securities Exchanges", "Financials", "Brokers & exchanges"),
    ("KIE", "SPDR S&P Insurance", "Financials", "Insurance"),
    ("IAK", "iShares U.S. Insurance", "Financials", "Insurance"),
    ("KBWP", "Invesco KBW Property & Casualty Insurance", "Financials", "P&C insurance"),
    ("PSCF", "Invesco S&P SmallCap Financials", "Financials", "Small-cap financials"),
    # ---------------- Technology ----------------
    ("XLK", "Technology Select Sector SPDR", "Technology", "Broad sector"),
    ("IYW", "iShares U.S. Technology", "Technology", "Broad sector"),
    ("PTF", "Invesco DWA Technology Momentum", "Technology", "Broad sector"),
    ("XNTK", "SPDR NYSE Technology", "Technology", "Broad sector"),
    ("XITK", "SPDR FactSet Innovative Technology", "Technology", "Broad sector"),
    ("SOXX", "iShares Semiconductor", "Technology", "Semiconductors"),
    ("SMH", "VanEck Semiconductor", "Technology", "Semiconductors"),
    ("XSD", "SPDR S&P Semiconductor", "Technology", "Semiconductors"),
    ("PSI", "Invesco Semiconductors", "Technology", "Semiconductors"),
    ("IGV", "iShares Expanded Tech-Software Sector", "Technology", "Software"),
    ("XSW", "SPDR S&P Software & Services", "Technology", "Software"),
    ("PSCT", "Invesco S&P SmallCap Information Technology", "Technology", "Small-cap technology"),
    ("IGN", "iShares North American Tech-Multimedia Networking", "Technology", "Networking"),
    ("CIBR", "First Trust NASDAQ Cybersecurity", "Technology", "Cybersecurity"),
    ("HACK", "Amplify Cybersecurity", "Technology", "Cybersecurity"),
    ("SKYY", "First Trust Cloud Computing", "Technology", "Cloud computing"),
    # ---------------- Communication Services ----------------
    ("XLC", "Communication Services Select Sector SPDR", "Communication Services", "Broad sector"),
    ("IYZ", "iShares U.S. Telecommunications", "Communication Services", "Telecom"),
    ("XTL", "SPDR S&P Telecom", "Communication Services", "Telecom"),
    ("IXP", "iShares Global Comm Services", "Communication Services", "Global comm services"),
    # ---------------- Utilities ----------------
    ("XLU", "Utilities Select Sector SPDR", "Utilities", "Broad sector"),
    ("IDU", "iShares U.S. Utilities", "Utilities", "Broad sector"),
    ("FXU", "First Trust Utilities AlphaDEX", "Utilities", "Broad sector"),
    ("PUI", "Invesco DWA Utilities Momentum", "Utilities", "Broad sector"),
    ("PSCU", "Invesco S&P SmallCap Utilities & Communication Services", "Utilities", "Small-cap utilities"),
    # ---------------- Real Estate ----------------
    ("XLRE", "Real Estate Select Sector SPDR", "Real Estate", "Broad sector"),
    ("IYR", "iShares U.S. Real Estate", "Real Estate", "Broad sector"),
    ("USRT", "iShares Core U.S. REIT", "Real Estate", "REITs"),
    ("RWR", "SPDR Dow Jones REIT", "Real Estate", "REITs"),
    ("ICF", "iShares Cohen & Steers REIT", "Real Estate", "REITs"),
    ("PSR", "Invesco Active U.S. Real Estate", "Real Estate", "Broad sector"),
    ("REM", "iShares Mortgage Real Estate", "Real Estate", "Mortgage REITs"),
    ("REZ", "iShares Residential Real Estate", "Real Estate", "Residential REITs"),
    ("KBWY", "Invesco KBW Premium Yield Equity REIT", "Real Estate", "Income REITs"),
]

SECTORS_ORDER: list[str] = [
    "Energy", "Materials", "Industrials", "Consumer Discretionary", "Consumer Staples",
    "Health Care", "Financials", "Technology", "Communication Services", "Utilities", "Real Estate",
]


# ==============================================================================
# 3. DATA FETCH & COVERAGE
# ==============================================================================
def fetch_coverage(provider, candidates: list[tuple[str, str, str, str]], end: str) -> pd.DataFrame:
    """Fetch max available daily history for every candidate and return a coverage table."""
    rows = []
    total = len(candidates)
    for index, (ticker, name, sector, focus) in enumerate(candidates, start=1):
        if index % 10 == 0 or index == total:
            print(f"  fetching {index}/{total}: {ticker} ...")

        try:
            df = provider.get_prices(ticker, PRICE_HISTORY_START, end)
        except Exception as error:
            df = None
            print(f"  [error] {ticker}: {error}")

        if df is None or df.empty:
            rows.append({
                "Ticker": ticker, "Name": name, "Sector": sector, "Focus": focus,
                "First Date": None, "Last Date": None, "Trading Days": 0, "Years": np.nan,
                "Status": "MISSING",
            })
            continue

        col = next((c for c in ("Adj Close", "Close") if c in df.columns), None)
        if col is None:
            rows.append({
                "Ticker": ticker, "Name": name, "Sector": sector, "Focus": focus,
                "First Date": None, "Last Date": None, "Trading Days": 0, "Years": np.nan,
                "Status": "NO_PRICE_COL",
            })
            continue

        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            rows.append({
                "Ticker": ticker, "Name": name, "Sector": sector, "Focus": focus,
                "First Date": None, "Last Date": None, "Trading Days": 0, "Years": np.nan,
                "Status": "EMPTY",
            })
            continue

        series.index = pd.to_datetime(series.index)
        first, last = series.index.min(), series.index.max()
        years = (last - first).days / 365.25
        rows.append({
            "Ticker": ticker, "Name": name, "Sector": sector, "Focus": focus,
            "First Date": first.strftime("%Y-%m-%d"), "Last Date": last.strftime("%Y-%m-%d"),
            "Trading Days": int(len(series)), "Years": round(years, 1), "Status": "OK",
        })

    coverage = pd.DataFrame(rows)
    coverage["_sector_order"] = coverage["Sector"].map({s: i for i, s in enumerate(SECTORS_ORDER)})
    coverage = coverage.sort_values(["_sector_order", "First Date", "Ticker"]).drop(columns="_sector_order")
    return coverage.reset_index(drop=True)


def print_summary(coverage: pd.DataFrame) -> None:
    """Print coverage statistics by sector and inception era."""
    ok = coverage[coverage["Status"] == "OK"].copy()
    ok["First Date Dt"] = pd.to_datetime(ok["First Date"])

    print("\n=== Coverage summary ===")
    print(f"Candidates: {len(coverage)} | Available: {len(ok)} | Missing: {len(coverage) - len(ok)}")
    missing = coverage.loc[coverage["Status"] != "OK", "Ticker"].tolist()
    if missing:
        print(f"Missing/invalid tickers: {', '.join(missing)}")

    bins = [0, 5, 10, 15, 20, 100]
    labels = ["<5y", "5-10y", "10-15y", "15-20y", ">=20y"]
    era = pd.cut(ok["Years"], bins=bins, labels=labels, right=False).value_counts().reindex(labels)
    print("\nYears of available history:")
    print(era.to_string())

    by_sector = ok.groupby("Sector").agg(
        available=("Ticker", "count"),
        earliest=("First Date", "min"),
        latest_first=("First Date", "max"),
        median_years=("Years", "median"),
    ).reindex(SECTORS_ORDER)
    by_sector["earliest_ticker"] = [
        ok[ok["Sector"] == s].sort_values("First Date")["Ticker"].iloc[0] if s in set(ok["Sector"]) else ""
        for s in SECTORS_ORDER
    ]
    print("\nBy sector:")
    print(by_sector.round(1).to_string())

    common_start = ok["First Date"].max()
    limiting = ok.loc[ok["First Date"] == common_start, "Ticker"].tolist()
    print(f"\nCommon history across all {len(ok)} available tickers: starts {common_start} "
          f"(limited by {', '.join(limiting)})")
    ok10 = ok[ok["Years"] >= 10]
    if len(ok10):
        cs10 = ok10["First Date"].max()
        lim10 = ok10.loc[ok10["First Date"] == cs10, "Ticker"].tolist()
        print(f"Common history across tickers with >=10y history ({len(ok10)}): starts {cs10} "
              f"(limited by {', '.join(lim10[:8])}{'...' if len(lim10) > 8 else ''})")


# ==============================================================================
# 4. RECOMMENDATION TIERS
# ==============================================================================
def build_recommendations(coverage: pd.DataFrame) -> pd.DataFrame:
    """
    Build tiered ETF recommendations from the coverage table.

    Tier A: earliest available fund per sector (max-history 11-sector coverage).
    Tier B: earliest available fund per non-broad focus (subgroup) whose first
            date is on/before OLD_CORE_CUTOFF.
    Tier C: earliest available fund for all remaining newer/finer focus groups.
    """
    ok = coverage[coverage["Status"] == "OK"].copy()

    # Tier A: earliest fund per sector (prefer broad sector if tied, otherwise earliest)
    tier_a = (
        ok.sort_values(["Sector", "First Date", "Ticker"])
        .groupby("Sector", as_index=False)
        .first()
    )
    tier_a = tier_a[tier_a["Sector"].isin(SECTORS_ORDER)].copy()
    tier_a["Tier"] = "A - Sector core (earliest per sector)"
    tier_a["Subgroup"] = tier_a["Focus"]

    # Industry/sub-industry focuses: exclude "Broad sector"
    subs = ok[ok["Focus"] != "Broad sector"].copy()
    earliest_per_focus = (
        subs.sort_values(["Sector", "Focus", "First Date", "Ticker"])
        .groupby(["Sector", "Focus"], as_index=False)
        .first()
    )

    tier_b = earliest_per_focus[earliest_per_focus["First Date"] <= OLD_CORE_CUTOFF].copy()
    tier_b["Tier"] = "B - Old industry/sub-industry core"
    tier_b["Subgroup"] = tier_b["Focus"]

    tier_c = earliest_per_focus[earliest_per_focus["First Date"] > OLD_CORE_CUTOFF].copy()
    tier_c["Tier"] = "C - Newer/finer sub-industry (extended)"
    tier_c["Subgroup"] = tier_c["Focus"]

    rec = pd.concat([tier_a, tier_b, tier_c], ignore_index=True)
    rec = rec[["Tier", "Ticker", "Name", "Sector", "Subgroup", "First Date", "Years"]]
    return rec.sort_values(["Tier", "Sector", "First Date", "Ticker"]).reset_index(drop=True)


def print_recommendations(rec: pd.DataFrame) -> None:
    """Print tier sizes, common windows and lists."""
    print("\n=== Recommended tiered universe ===")
    for tier in rec["Tier"].unique():
        part = rec[rec["Tier"] == tier]
        common_start = part["First Date"].max()
        limiting = part.loc[part["First Date"] == common_start, "Ticker"].tolist()
        print(f"\n[{tier}] n={len(part)} | common start {common_start} "
              f"(limited by {', '.join(limiting[:6])})")
        print(part[["Ticker", "Sector", "Subgroup", "First Date", "Years"]].to_string(index=False))


# ==============================================================================
# 5. MAIN
# ==============================================================================
def main() -> None:
    """Run the coverage scan and recommendations."""
    provider = build_price_provider()
    end_date = MarketClock("^GSPC").latest_trading_date()
    request_end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"=== Scanning {len(CANDIDATES)} sector/industry ETFs through {end_date} ===")
    coverage = fetch_coverage(provider, CANDIDATES, request_end)
    print_summary(coverage)

    rec = build_recommendations(coverage)
    print_recommendations(rec)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    coverage.to_csv(OUTPUT_COVERAGE, index=False)
    rec.to_csv(OUTPUT_RECOMMENDATIONS, index=False)
    print(f"\nSaved coverage table to {OUTPUT_COVERAGE}")
    print(f"Saved recommendations to {OUTPUT_RECOMMENDATIONS}")


if __name__ == "__main__":
    main()
