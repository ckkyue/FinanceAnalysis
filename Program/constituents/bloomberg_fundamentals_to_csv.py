"""Extract Bloomberg BDH fundamentals from the two xlsm workbooks into Fundamentals/.

Each workbook has a `Dead Stocks` lookup sheet and `Batch_*` sheets containing
5-column blocks per security: Date, EPS, Shares, Market Cap, Announcement Date.

Output: Fundamentals/<Ticker>_fundamentals_<latest-period-date>.csv
"""
from datetime import date, datetime
from pathlib import Path
import re
import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILES = [
    ROOT / "Constituents data" / "sp1500_fundamentals_pre2015.xlsm",
    ROOT / "Constituents data" / "sp1500_fundamentals_2015.xlsm",
]
FUNDAMENTALS_DIR = ROOT / "Fundamentals"
BLOCK_WIDTH = 5
OUT_COLUMNS = [
    "Date",
    "eps-earnings-per-share-diluted",
    "shares-outstanding",
    "historical-market-cap",
    "announcement-date",
]


def parse_date(value):
    """Parse cached BDH dates, Excel serial dates, or YYYYMMDD integers."""
    if value is None:
        return pd.NaT
    if isinstance(value, float) and np.isnan(value):
        return pd.NaT
    if isinstance(value, pd.Timestamp):
        ts = value
    elif isinstance(value, (datetime, date)):
        ts = pd.Timestamp(value)
    elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        iv = int(value)
        if 19000101 <= iv <= 21001231:
            ts = pd.to_datetime(str(iv), format="%Y%m%d", errors="coerce")
        else:
            ts = pd.Timestamp("1899-12-30") + pd.to_timedelta(float(value), unit="D")
    else:
        s = str(value).strip()
        if not s or s.startswith("#"):
            return pd.NaT
        if re.fullmatch(r"\d{8}", s):
            ts = pd.to_datetime(s, format="%Y%m%d", errors="coerce")
        elif re.fullmatch(r"\d{1,5}", s):
            ts = pd.Timestamp("1899-12-30") + pd.to_timedelta(float(s), unit="D")
        else:
            ts = pd.to_datetime(s, errors="coerce")
    if pd.isna(ts):
        return pd.NaT
    try:
        if ts.year < 1900 or ts.year > 2100:
            return pd.NaT
        return ts.normalize()
    except Exception:
        return pd.NaT


def parse_num(value) -> float:
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    s = str(value).strip().replace(",", "")
    if not s or s.startswith("#"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def load_ticker_map(wb) -> dict[str, str]:
    """Map Bloomberg Name -> Ticker from the workbook's Dead Stocks sheet."""
    if "Dead Stocks" not in wb.sheetnames:
        return {}
    ws = wb["Dead Stocks"]
    out: dict[str, str] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        bbg = str(row[0]).strip() if len(row) > 0 and row[0] is not None else ""
        ticker = str(row[1]).strip() if len(row) > 1 and row[1] is not None else ""
        if bbg and ticker:
            out[bbg] = ticker
    return out


def extract_block(rows: list[tuple], col: int) -> pd.DataFrame:
    records = []
    for row in rows:
        if col + BLOCK_WIDTH > len(row):
            break
        v_date, v_eps, v_shares, v_mcap, v_ann = row[col:col + BLOCK_WIDTH]
        dt = parse_date(v_date)
        if pd.isna(dt):
            continue
        eps = parse_num(v_eps)
        shares = parse_num(v_shares)
        mcap = parse_num(v_mcap)
        ann = parse_date(v_ann)
        if pd.isna(eps) and pd.isna(shares) and pd.isna(mcap):
            continue
        records.append((
            dt,
            eps,
            shares,
            mcap,
            ann.date().isoformat() if not pd.isna(ann) else "",
        ))
    if not records:
        return pd.DataFrame(columns=OUT_COLUMNS)
    df = pd.DataFrame(records, columns=OUT_COLUMNS)
    df = df.drop_duplicates("Date", keep="last").sort_values("Date")
    return df


def ticker_filename(ticker: str) -> str:
    return ticker.strip().replace("/", ".").replace("\\", ".")


def main() -> None:
    FUNDAMENTALS_DIR.mkdir(parents=True, exist_ok=True)
    collected: dict[str, list[pd.DataFrame]] = {}
    total_blocks = 0
    skipped_blocks = 0

    for path in INPUT_FILES:
        print(f"Reading {path.name}", flush=True)
        wb = load_workbook(path, read_only=True, data_only=True, keep_vba=False)
        ticker_map = load_ticker_map(wb)
        for sheet_name in wb.sheetnames:
            if not sheet_name.startswith("Batch_"):
                continue
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(
                min_row=1, max_row=ws.max_row, min_col=1, max_col=ws.max_column, values_only=True
            ))
            if len(rows) < 3:
                continue
            header_row = rows[0]
            for col in range(0, len(header_row), BLOCK_WIDTH):
                security = header_row[col]
                if security is None or str(security).strip() == "":
                    continue
                security = str(security).strip()
                total_blocks += 1
                ticker = ticker_map.get(security)
                if not ticker:
                    print(f"  WARNING: no ticker for {security!r} in {path.name}/{sheet_name}", flush=True)
                    skipped_blocks += 1
                    continue
                block = extract_block(rows[2:], col)
                if block.empty:
                    skipped_blocks += 1
                    continue
                collected.setdefault(ticker, []).append(block)
            print(f"  {sheet_name}: done", flush=True)
        wb.close()

    written = 0
    for ticker, frames in sorted(collected.items()):
        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates("Date", keep="last").sort_values("Date", ascending=False)
        df["Date"] = pd.to_datetime(df["Date"]).dt.date
        latest_date = df["Date"].iloc[0].isoformat()
        out_path = FUNDAMENTALS_DIR / f"{ticker_filename(ticker)}_fundamentals_{latest_date}.csv"
        df.to_csv(out_path, index=False)
        written += 1

    print(f"Blocks seen: {total_blocks:,}")
    print(f"Blocks skipped/empty: {skipped_blocks:,}")
    print(f"Fundamentals CSV files written: {written:,}")
    print(f"Output directory: {FUNDAMENTALS_DIR}")


if __name__ == "__main__":
    main()
