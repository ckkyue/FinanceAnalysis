# core/fundamentals/earnings.py
import os
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

class EarningsCalendar:
    """
    Retrieve and cache historical and upcoming corporate earnings announcement dates.

    Combine past announcements from AlphaQuery with upcoming scheduled dates from Yahoo Finance, and expire cached snapshots once they exceed the configured validity window.
    """
    SECONDS_PER_DAY = 86400

    BASE_URL = "https://www.alphaquery.com/stock"

    def __init__(self, cache_dir: str = "Fundamentals", session: Optional[requests.Session] = None, ttl_days: int = 30) -> None:
        """
        Initialize directory storage and session configuration for the earnings calendar.

        Args:
        - cache_dir: Root directory for caching earnings date CSV files.
        - session: Optional persistent HTTP session.
        - ttl_days: Number of days a cached snapshot stays valid before re-fetching.
        """

        self._session = session
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._ttl_days = ttl_days

    def get_all(self, ticker: str) -> list[str]:
        """Return all known past and future earnings dates for a ticker in chronological order."""
        past_dates = self._fetch_alphaquery(ticker)
        future_dates = self._fetch_yfinance(ticker)

        return sorted(set(past_dates + future_dates))

    def get_next_earnings_date(self, ticker: str, after_date: str) -> Optional[str]:
        """Return the earliest earnings announcement date scheduled after the reference date."""
        upcoming_dates = [
            announcement_date
            for announcement_date in self.get_all(ticker)
            if announcement_date > after_date
        ]

        return min(upcoming_dates) if upcoming_dates else None

    # ---------- AlphaQuery (Past Announcements) ----------
    def _fetch_alphaquery(self, ticker: str) -> list[str]:
        """Retrieve historical earnings announcement dates from AlphaQuery or local cache."""

        # AlphaQuery standardizes share-class tickers using dots instead of hyphens
        normalized_ticker = ticker.replace("-", ".")

        cached_dates = self._load_from_cache(normalized_ticker)

        if cached_dates is not None:
            return cached_dates

        try:
            announcement_url = f"{self.BASE_URL}/{normalized_ticker}/earnings-history"
            earnings_table = pd.read_html(announcement_url)[0]

            if earnings_table.empty:
                print(f"[earnings] {normalized_ticker}: empty response from AlphaQuery.")
                return []

            announcement_dates = sorted(
                set(earnings_table["Announcement Date"].astype(str).tolist())
            )

        except Exception as error:
            print(f"[earnings] {normalized_ticker}: AlphaQuery retrieval failed: {error}.")
            return []

        self._save_to_cache(normalized_ticker, announcement_dates)
        return announcement_dates

    def _load_from_cache(self, ticker: str) -> Optional[list[str]]:
        """Load the most recent cached earnings dates list for a ticker."""

        # Discover cached snapshots using their ticker-specific filename prefix
        cached_files = sorted(self._cache_dir.glob(f"{ticker}_earningdates_*.csv"))

        if not cached_files:
            return None

        # Invalidate the snapshot if its file age exceeds the configured time-to-live window
        latest_cache_path = cached_files[-1]
        cache_age_seconds = time.time() - latest_cache_path.stat().st_mtime
        ttl_seconds = self._ttl_days * self.SECONDS_PER_DAY

        if cache_age_seconds > ttl_seconds:
            return None

        try:
            cached_data = pd.read_csv(latest_cache_path)
            date_column = (
                "Announcement Date" 
                if "Announcement Date" in cached_data.columns 
                else cached_data.columns[0]
            )

            announcement_dates = sorted(cached_data[date_column].astype(str).tolist())
            return announcement_dates

        except Exception as error:
            print(f"[earnings] {ticker}: cache read failed: {error}.")
            return None

    def _save_to_cache(self, ticker: str, announcement_dates: list[str]) -> None:
        """Atomically write earnings announcement dates to disk and remove older snapshots."""
        cache_path = self._cache_dir / f"{ticker}_earningdates_{self._quarter_end()}.csv"
        temp_path = cache_path.with_suffix(".csv.tmp")

        # Write to a temporary file first so readers never observe a partially written snapshot
        pd.DataFrame({"Announcement Date": announcement_dates}).to_csv(temp_path, index=False)

        # Replace the destination only after the complete snapshot has been written
        os.replace(temp_path, cache_path)

        # Remove outdated snapshots to retain only the latest cache file
        for cached_file in self._cache_dir.glob(f"{ticker}_earningdates_*.csv"):
            if cached_file.name != cache_path.name:
                cached_file.unlink()

    @staticmethod
    def _quarter_end() -> str:
        """Return the latest quarterly cache marker on or before today."""
        import datetime as dt

        today = dt.date.today()

        # Generate quarterly markers for the current year
        quarter_markers = [dt.date(today.year, month, 1) for month in (3, 6, 9, 12)]

        # Include the previous year's final quarter so early-year dates resolve correctly
        quarter_markers.append(dt.date(today.year - 1, 12, 1))

        # Select the latest marker that does not exceed today
        eligible_markers = [marker for marker in quarter_markers if marker <= today]

        return max(eligible_markers).strftime("%Y-%m-%d")

    # ---------- yfinance (Future Announcements) ----------
    def _fetch_yfinance(self, ticker: str) -> list[str]:
        """Retrieve scheduled upcoming earnings dates using the Yahoo Finance calendar."""
        try:
            import yfinance as yf

            calendar = yf.Ticker(ticker, session=self._session).calendar

            if "Earnings Date" in calendar:
                return [announcement_date.strftime("%Y-%m-%d") for announcement_date in calendar["Earnings Date"]]

            return []

        except Exception as error:
            print(f"[earnings] {ticker}: yfinance retrieval failed: {error}.")
            return []