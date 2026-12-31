"""Extract Bloomberg BDH dead-stock and missing-stock prices from xlsm workbooks into parquet.

Output: Price data/parquet_bloomberg/<ISIN or Bloomberg name>_<last date>.parquet
Schema: DatetimeIndex Date; columns Close, Total Return, Volume.
"""
from datetime import date, datetime
from pathlib import Path
import os
import re
import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILES = [
    ROOT / "Constituents data" / "sp1500_dead_stocks_2015.xlsm",
    ROOT / "Constituents data" / "sp1500_dead_stocks_pre2015.xlsm",
    ROOT / "Constituents data" / "sp1500_dead_stocks_missing.xlsm",
]
DEAD_CSV = ROOT / "Result" / "constituents" / "sp1500_dead_stocks.csv"
MISSING_CSV = ROOT / "Result" / "constituents" / "sp1500_dead_stocks_missing.csv"
OUTPUT_DIR = ROOT / "Price data" / "parquet_bloomberg"


def load_security_map() -> dict[str, dict[str, str]]:
    """Map Bloomberg Name in the workbooks to Ticker and ISIN."""
    out: dict[str, dict[str, str]] = {}
    for csv_path in (DEAD_CSV, MISSING_CSV):
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path, dtype=str).fillna("")
        for _, row in df.iterrows():
            bbg = row.get("Bloomberg Name", "").strip()
            if bbg:
                out[bbg] = {
                    "Ticker": row.get("Ticker", "").strip(),
                    "ISIN": row.get("ISIN", "").strip(),
                }
    return out


def make_file_key(meta: dict[str, str], security: str) -> str:
    isin = meta.get("ISIN", "").strip()
    if isin:
        return isin
    bbg = meta.get("Bloomberg Name", "").strip() or security
    return re.sub(r"[^A-Za-z0-9._-]+", "_", bbg).strip("_")


def parse_date(value):
    """Read cached BDH dates, including Excel serial dates if present."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    if isinstance(value, pd.Timestamp):
        return value.normalize()
    if isinstance(value, (datetime, date)):
        return pd.Timestamp(value).normalize()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (pd.Timestamp("1899-12-30") + pd.to_timedelta(value, unit="D")).normalize()
    ts = pd.to_datetime(str(value).strip(), errors="coerce")
    return ts.normalize() if not pd.isna(ts) else pd.NaT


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


def extract_block(rows: list[tuple], col: int) -> pd.DataFrame:
    records = []
    for row in rows:
        if col + 3 >= len(row):
            break
        v_date, v_close, v_return, v_volume = row[col:col + 4]
        if v_date is None and v_close is None and v_return is None and v_volume is None:
            continue
        dt = parse_date(v_date)
        close = parse_num(v_close)
        total_return = parse_num(v_return)
        volume = parse_num(v_volume)
        if pd.isna(dt) or (pd.isna(close) and pd.isna(total_return) and pd.isna(volume)):
            continue
        records.append((dt, close, total_return, volume))
    if not records:
        return pd.DataFrame(columns=["Close", "Total Return", "Volume"])
    df = pd.DataFrame(records, columns=["Date", "Close", "Total Return", "Volume"])
    df = df.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    df.index = pd.DatetimeIndex(df.index, name="Date")
    for c in ["Close", "Total Return", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    volume = df["Volume"].dropna()
    if len(volume) == len(df) and np.all(np.equal(np.mod(volume, 1), 0)):
        df["Volume"] = df["Volume"].astype("int64")
    else:
        df["Volume"] = df["Volume"].round().astype("Int64")
    return df


def main() -> None:
    security_map = load_security_map()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    total_written = 0
    total_skipped = 0
    for path in INPUT_FILES:
        print(f"Reading {path.name}", flush=True)
        wb = load_workbook(path, read_only=True, data_only=True, keep_vba=False)
        for sheet_name in wb.sheetnames:
            if not sheet_name.startswith("Batch_"):
                continue
            ws = wb[sheet_name]
            row_iter = ws.iter_rows(
                min_row=1, max_row=ws.max_row, min_col=1, max_col=ws.max_column, values_only=True
            )
            try:
                header_row = next(row_iter)
                _column_header = next(row_iter)
            except StopIteration:
                continue
            rows = list(row_iter)
            for col in range(0, len(header_row), 4):
                security = header_row[col]
                if security is None or str(security).strip() == "":
                    continue
                security = str(security).strip()
                meta = security_map.get(security)
                if not meta:
                    print(f"  WARNING: no dead-stock ticker for {security!r} in {sheet_name}", flush=True)
                    total_skipped += 1
                    continue
                df = extract_block(rows, col)
                if df.empty:
                    print(f"  WARNING: no price data for {security}", flush=True)
                    total_skipped += 1
                    continue
                key = make_file_key(meta, security)
                out_path = OUTPUT_DIR / f"{key}_{df.index.max().date().isoformat()}.parquet"
                tmp_path = out_path.with_name(out_path.name + f".{os.getpid()}.tmp")
                df.to_parquet(tmp_path)
                os.replace(tmp_path, out_path)
                for old in OUTPUT_DIR.glob(f"{key}_*.parquet"):
                    if old != out_path:
                        old.unlink()
                total_written += 1
            print(f"  {sheet_name}: done", flush=True)
        wb.close()
    print(f"Written parquet files: {total_written}", flush=True)
    print(f"Skipped securities: {total_skipped}", flush=True)
    print(f"Output directory: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()