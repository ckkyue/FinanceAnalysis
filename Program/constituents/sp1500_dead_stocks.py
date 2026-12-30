"""Extract unique dead S&P 1500 constituents from the quarterly snapshot workbook.

Dead-stock definition:
    A security appeared in at least one S&P 1500 snapshot (2002-2026) but its
    normalized ticker has no downloaded price data file in Price data/parquet.
    This directly compares Bloomberg snapshot tickers against the downloaded
    price-data universe (no network calls).

Missing-price check:
    Compares Result/constituents/sp1500_dead_stocks.csv against both
    Price data/parquet and Price data/parquet_bloomberg. Parquet files with
    only 1 row are treated as incomplete/flagged rather than valid prices.

Input:
    Constituents data/sp1500_constituents.xlsx
    Quarterly blocks side by side per yearly sheet:
        row 1: snapshot date
        row 2: Ticker, Bloomberg Name, Company Name, ISIN
        row 3+: constituent rows

Ticker note:
    The workbook Ticker column is assumed to be manually fixed. A consistency
    guard still corrects Ticker when it differs from Bloomberg Name's first
    token (current workbook has a few such rows).

Output:
    Result/constituents/sp1500_dead_stocks.csv
    Result/constituents/sp1500_dead_stocks_2015.csv  (Last Seen >= 2015)
    Result/constituents/sp1500_dead_stocks_missing.csv
    One row per unique dead security, with latest identifiers and snapshot span.
"""

from pathlib import Path
import os
import re
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "Constituents data" / "sp1500_constituents.xlsx"
OUTPUT_DIR = ROOT / "Result" / "constituents"
OUTPUT_FILE = OUTPUT_DIR / "sp1500_dead_stocks.csv"
OUTPUT_FILE_2015 = OUTPUT_DIR / "sp1500_dead_stocks_2015.csv"
PARQUET_DIR = ROOT / "Price data" / "parquet"
PARQUET_BLOOMBERG_DIR = ROOT / "Price data" / "parquet_bloomberg"
MISSING_FILE = OUTPUT_DIR / "sp1500_dead_stocks_missing.csv"
SINCE_YEAR = 2015
MIN_PRICE_ROWS = 2  # files with 1 row are treated as incomplete

BLOCK_COLS = ["Ticker", "Bloomberg Name", "Company Name", "ISIN"]
PARQUET_FILE_RE = re.compile(r"^(.+)_(\d{4}-\d{2}-\d{2})(?:_max)?(?:_[^_]+)?\.parquet$")


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def read_snapshots(path: Path) -> pd.DataFrame:
    """Read all quarterly constituent blocks into long format."""
    xl = pd.ExcelFile(path)
    chunks = []
    for sheet in xl.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
        if df.shape[0] < 3:
            continue
        for col in range(df.shape[1] - len(BLOCK_COLS) + 1):
            raw_date = df.iat[0, col]
            header = clean_text(df.iat[1, col]).lower()
            if header != "ticker" or pd.isna(raw_date):
                continue
            try:
                snapshot_date = pd.to_datetime(raw_date).date()  # type: ignore[arg-type]
            except Exception:
                continue

            block = df.iloc[2:, col:col + len(BLOCK_COLS)].copy()
            block.columns = BLOCK_COLS
            block = block.dropna(how="all")
            if block.empty:
                continue
            for c in BLOCK_COLS:
                block[c] = block[c].map(clean_text)
            block = block[block["Ticker"].ne("") | block["Bloomberg Name"].ne("") |
                          block["Company Name"].ne("") | block["ISIN"].ne("")]
            block["snapshot_date"] = pd.to_datetime(snapshot_date)
            block["sheet"] = str(sheet)
            chunks.append(block)

    if not chunks:
        raise ValueError(f"No quarterly constituent blocks found in {path}")
    all_df = pd.concat(chunks, ignore_index=True)
    all_df["snapshot_date"] = pd.to_datetime(all_df["snapshot_date"])
    return all_df


def recover_ticker(row: pd.Series) -> str:
    """Return Ticker, correcting only if it disagrees with Bloomberg Name's first token."""
    ticker = row["Ticker"].strip()
    bbg = row["Bloomberg Name"].strip()
    bbg_ticker = bbg.split()[0] if bbg else ""
    if bbg_ticker and ticker != bbg_ticker:
        return bbg_ticker
    return ticker


def security_key(row: pd.Series) -> str:
    if row["ISIN"]:
        return f"ISIN:{row['ISIN']}"
    if row["Bloomberg Name"]:
        return f"BBG:{row['Bloomberg Name']}"
    return f"TICKER:{row['Ticker']}"


def last_nonempty(series: pd.Series) -> str:
    values = series[series.astype(str).str.strip().ne("")]
    if values.empty:
        return ""
    return str(values.iloc[-1]).strip()


def normalize_ticker(ticker: str) -> str:
    return ticker.strip().replace(".", "-").replace("^", "-P").replace("/", "-")


def parquet_row_count(path: Path) -> int:
    """Return the number of rows in a parquet file without loading its columns."""
    try:
        import pyarrow.parquet as pq
        return int(pq.read_metadata(path).num_rows)
    except Exception:
        try:
            return len(pd.read_parquet(path))
        except Exception:
            return 0


def build_downloaded_tickers() -> set[str]:
    tickers = set()
    if PARQUET_DIR.exists():
        for f in os.listdir(PARQUET_DIR):
            m = PARQUET_FILE_RE.match(f)
            if m:
                tickers.add(m.group(1))
    return tickers


def bloomberg_file_key(row: pd.Series) -> str:
    isin = str(row["ISIN"]).strip()
    if isin:
        return isin
    bbg = str(row["Bloomberg Name"]).strip()
    return re.sub(r"[^A-Za-z0-9._-]+", "_", bbg).strip("_")


def build_parquet_index(directory: Path) -> dict[str, tuple[Path, int]]:
    """Map filename prefix (ticker/ISIN/Bloomberg name) to (path, row count)."""
    index: dict[str, tuple[Path, int]] = {}
    if not directory.exists():
        return index
    for filename in os.listdir(directory):
        m = PARQUET_FILE_RE.match(filename)
        if not m:
            continue
        key = m.group(1)
        path = directory / filename
        rows = parquet_row_count(path)
        if key not in index or rows > index[key][1]:
            index[key] = (path, rows)
    return index


def check_missing_prices(dead: pd.DataFrame) -> pd.DataFrame:
    """Compare the dead-stock CSV against both parquet stores."""
    original = build_parquet_index(PARQUET_DIR)
    bloomberg = build_parquet_index(PARQUET_BLOOMBERG_DIR)
    record_cols = list(dead.columns)
    rows = []
    valid_original = 0
    valid_bloomberg = 0

    for _, row in dead.iterrows():
        ticker = normalize_ticker(str(row["Ticker"])) if str(row["Ticker"]).strip() else ""
        orig_entry = original.get(ticker)
        bbg_entry = bloomberg.get(bloomberg_file_key(row))
        orig_rows = orig_entry[1] if orig_entry else 0
        bbg_rows = bbg_entry[1] if bbg_entry else 0
        orig_valid = orig_rows >= MIN_PRICE_ROWS
        bbg_valid = bbg_rows >= MIN_PRICE_ROWS
        if orig_valid:
            valid_original += 1
        if bbg_valid:
            valid_bloomberg += 1
        if orig_valid or bbg_valid:
            continue
        status = "one_row_only" if (orig_rows == 1 or bbg_rows == 1) else "missing"
        rec = row.to_dict()
        rec.update({
            "Status": status,
            "Original Rows": orig_rows,
            "Bloomberg Rows": bbg_rows,
            "Original File": orig_entry[0].name if orig_entry else "",
            "Bloomberg File": bbg_entry[0].name if bbg_entry else "",
        })
        rows.append(rec)

    if rows:
        report = pd.DataFrame(rows)
        report = report[record_cols + ["Status", "Original Rows", "Bloomberg Rows", "Original File", "Bloomberg File"]]
        report = report.sort_values(["Status", "Ticker"]).reset_index(drop=True)
    else:
        report = pd.DataFrame(columns=record_cols + ["Status", "Original Rows", "Bloomberg Rows", "Original File", "Bloomberg File"])
    report.to_csv(MISSING_FILE, index=False)

    n_one_row = int((report["Status"] == "one_row_only").sum()) if not report.empty else 0
    n_missing = int((report["Status"] == "missing").sum()) if not report.empty else 0
    print(f"Dead stocks checked: {len(dead):,}")
    print(f"Available in Price data/parquet (>={MIN_PRICE_ROWS} rows): {valid_original:,}")
    print(f"Available in Price data/parquet_bloomberg (>={MIN_PRICE_ROWS} rows): {valid_bloomberg:,}")
    print(f"Still missing price data: {len(report):,} "
          f"(missing={n_missing:,}, one-row-only={n_one_row:,})")
    print(f"Saved: {MISSING_FILE}")
    if not report.empty:
        print(report[["Ticker", "Bloomberg Name", "Status", "Original Rows", "Bloomberg Rows"]].to_string(index=False))
    return report


def main() -> None:
    print(f"Reading {INPUT_FILE}")
    df = read_snapshots(INPUT_FILE)
    df["Ticker"] = df.apply(recover_ticker, axis=1)
    df["security_key"] = df.apply(security_key, axis=1)
    df = df.sort_values("snapshot_date")

    downloaded = build_downloaded_tickers()
    print(f"Downloaded price data tickers (parquet): {len(downloaded)}")

    records = []
    for key, group in df.groupby("security_key", sort=False):
        group = group.sort_values("snapshot_date")
        ticker = last_nonempty(group["Ticker"])
        norm = normalize_ticker(ticker) if ticker else ""
        if not norm or norm not in downloaded:
            records.append({
                "Ticker": ticker,
                "Bloomberg Name": last_nonempty(group["Bloomberg Name"]),
                "Company Name": last_nonempty(group["Company Name"]),
                "ISIN": last_nonempty(group["ISIN"]),
                "First Seen": group["snapshot_date"].min().date().isoformat(),
                "Last Seen": group["snapshot_date"].max().date().isoformat(),
                "Snapshots": int(group["snapshot_date"].nunique()),
            })

    out = pd.DataFrame(records)
    if not out.empty:
        out = out.sort_values("Ticker").reset_index(drop=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_FILE, index=False)

    if not out.empty:
        out_2015 = out[pd.to_datetime(out["Last Seen"]) >= pd.Timestamp(f"{SINCE_YEAR}-01-01")].copy()
        out_2015 = out_2015.sort_values("Ticker").reset_index(drop=True)
    else:
        out_2015 = out.copy()
    out_2015.to_csv(OUTPUT_FILE_2015, index=False)
    check_missing_prices(out)

    dates = sorted(df["snapshot_date"].unique())
    print(f"Snapshots: {len(dates)} "
          f"({pd.Timestamp(dates[0]).date()} to {pd.Timestamp(dates[-1]).date()})")
    print(f"All constituent rows: {len(df):,}")
    print(f"Unique historical securities: {df['security_key'].nunique():,}")
    print(f"Dead securities (no downloaded price data): {len(out):,}")
    print(f"Dead securities with Last Seen >= {SINCE_YEAR}: {len(out_2015):,}")
    print(f"Saved: {OUTPUT_FILE}")
    print(f"Saved: {OUTPUT_FILE_2015}")
    if not out.empty:
        print(out.head(5).to_string(index=False))


if __name__ == "__main__":
    main()