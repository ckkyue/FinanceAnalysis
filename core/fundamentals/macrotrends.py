# core/fundamentals/macrotrends.py
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from core.utils.rate_limit import RateLimiter
from core.fundamentals.provider import FundamentalsProvider

class MacrotrendsProvider(FundamentalsProvider):
    """
    Retrieve historical quarterly financial data from Macrotrends.

    Resolve and cache company URL slugs, retrieve financial statements, validate the resulting schema, and persist data as CSV snapshots.
    """

    BASE_URL = "https://www.macrotrends.net/stocks/charts"

    # Require these metrics before accepting a fundamentals DataFrame
    REQUIRED_COLUMNS = [
        "eps-basic-net-earnings-per-share", 
        "roe", 
        "shares-outstanding",
    ]

    # Configure HTTP headers for requests to Macrotrends
    DEFAULT_HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/121.0.0.0 Safari/537.36"
        ), 
        "Accept-Language": "en-US,en;q=0.9", 
        "Referer": "https://github.com/ckkyue", 
        "Cache-Control": "no-cache", 
        "DNT": "1",
    }

    def __init__(self, cache_dir: str = "Fundamentals", session: Optional[requests.Session] = None, min_interval: float = 1.0, max_retry: int = 5):
        """
        Initialize the HTTP session, cache directories, and retry settings.

        Args:
        - cache_dir: Root directory for cached fundamentals CSV files.
        - session: Optional persistent requests session.
        - min_interval: Minimum interval between HTTP requests, in seconds.
        - max_retry: Maximum number of attempts for recoverable failures.
        """
    
        self._session = session or requests.Session()
        self._session.headers.update(self.DEFAULT_HEADERS)

        # Create the directory for cached fundamentals snapshots
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        # Create a separate directory for cached company URL slugs
        self._slug_dir = self._cache_dir / "_slug_cache"
        self._slug_dir.mkdir(parents=True, exist_ok=True)

        # Configure request throttling and retry limits
        self._rate_limiter = RateLimiter(min_interval)
        self._max_retry = max_retry

    def get_fundamentals(self, ticker: str, as_of: str, force_refresh: bool = False) -> Optional[pd.DataFrame]:
        """
        Return quarterly fundamentals available as of the specified date.

        Load cached data when available unless a refresh is requested.
        Otherwise, retrieve both financial statements, validate the combined DataFrame, persist it, and exclude reporting periods after `as_of`.
        """

        # Return cached fundamentals when refresh is not requested
        if not force_refresh:
            cached_data = self._load_from_cache(ticker)

            if cached_data is not None:
                return self._filter_as_of(cached_data, as_of)

        # Retrieve the income statement and financial ratios separately
        income_statement = self._fetch_statement(ticker, "income-statement")
        financial_ratios = self._fetch_statement(ticker, "financial-ratios")

        # Abort when either statement could not be retrieved
        if income_statement is None or financial_ratios is None:
            print(f"[macrotrends] {ticker}: incomplete download; returning None.")
            return None

        # Combine metrics using their shared reporting-date index
        fundamentals = pd.concat([income_statement, financial_ratios], axis=1)
        fundamentals.index.name = "Date"

        # Reject data that does not satisfy the required schema
        if not self._validate(fundamentals, ticker):
            return None

        # Persist the combined dataset and apply the requested date cutoff
        self._save_to_cache(ticker, fundamentals, as_of)
        return self._filter_as_of(fundamentals, as_of)

    # --------- Internal helpers ----------
    def _resolve_slug(self, ticker: str) -> Optional[str]:
        """
        Resolve and cache the company URL slug used by Macrotrends.

        Return the cached slug when available; otherwise, follow the company's redirect and persist the resolved slug.
        """

        slug_file = self._slug_dir / f"{ticker}.txt"

        # Reuse the cached slug when one is available
        if slug_file.exists():
            return slug_file.read_text().strip()

        # Request the company redirect to discover its canonical URL slug
        redirect_url = f"{self.BASE_URL}/{ticker.upper()}/unknown/revenue"
        self._rate_limiter.wait()

        try:
            response = self._session.get(redirect_url, allow_redirects=True, timeout=30)
            response.raise_for_status()

            company_slug = response.url.split("/")[-2]

            # Persist the resolved slug for subsequent requests
            slug_file.write_text(company_slug)
            return company_slug

        except Exception as error:
            print(f"[macrotrends] {ticker}: slug resolution failed: {error}.")
            return None

    def _fetch_statement(self, ticker: str, statement: str) -> Optional[pd.DataFrame]:
        """
        Retrieve and parse a quarterly financial statement.

        Extract the JavaScript-embedded JSON records and convert their metric values into a date-indexed DataFrame.
        """
        
        company_slug = self._resolve_slug(ticker)

        if company_slug is None:
            print(f"[macrotrends] {ticker}: unable to resolve company slug.")
            return None

        # Build the URL for the requested quarterly statement
        statement_url = f"{self.BASE_URL}/{ticker.upper()}/{company_slug}/{statement}?freq=Q"
        html_content = self._get(statement_url)

        if html_content is None:
            return None

        # Extract the raw financial records from the page source
        records = self._extract_json_array(html_content)

        if records is None:
            print(f"[macrotrends] {ticker}/{statement}: unable to extract JSON records.")
            return None

        # Convert the metric records into a column-oriented dictionary
        parsed_metrics = {}

        for metric_record in records:
            # Extract the metric slug from the embedded popup HTML
            popup_html = metric_record.get("popup_icon", "")
            slug_match = re.search(r"s: '([^']+)'", popup_html)

            if not slug_match:
                continue

            metric_slug = slug_match.group(1)

            # Retain date-value pairs and exclude internal metadata fields
            date_values = {
                date_string: metric_value 
                for date_string, metric_value in metric_record.items() 
                if date_string not in ("field_name", "popup_icon") 
            }
            parsed_metrics[metric_slug] = date_values

        # Build a DataFrame with metrics as columns and dates as the index
        statement_data = pd.DataFrame(parsed_metrics)

        if statement_data.empty:
            print(f"[macrotrends] {ticker}/{statement}: no parsed data.")
            return None

        # Normalize reporting dates and convert metric values to numeric types
        statement_data.index = pd.to_datetime(statement_data.index)
        statement_data = statement_data.apply(pd.to_numeric, errors="coerce")
        statement_data = statement_data.sort_index(ascending=False)

        return statement_data

    def _get(self, url: str) -> Optional[str]:
        """
        Execute an HTTP GET request with retry and backoff handling.

        Return None for unrecoverable failures. Apply exponential backoff with jitter for HTTP 429 responses and retry eligible failures.
        """

        for attempt in range(1, self._max_retry + 1):
            self._rate_limiter.wait()

            try:
                response = self._session.get(url, timeout=30)
                response.raise_for_status()
                return response.text

            except requests.exceptions.HTTPError as error:
                status_code = error.response.status_code if error.response is not None else None

                # Stop immediately when the server returns HTTP 403
                if status_code == 403:
                    print(f"[macrotrends] HTTP 403; request blocked: {url}.")
                    return None

                # Apply exponential backoff with jitter for rate-limit responses
                if status_code == 429:
                    if attempt < self._max_retry:
                        backoff_seconds = (min(2**attempt, 30) + random.uniform(0, 2))
                        print(f"[macrotrends] HTTP 429; retrying {attempt}/{self._max_retry} in {backoff_seconds:.1f}s.")
                        time.sleep(backoff_seconds)
                        continue

                    print(f"[macrotrends] HTTP 429; retry limit reached after {attempt} attempts.")
                    return None

                # Retry other HTTP failures when attempts remain
                print(f"[macrotrends] HTTP {status_code} request failed: {url}.")

                if attempt < self._max_retry:
                    time.sleep(min(2**attempt, 30))

            except Exception as error:
                print(f"[macrotrends] Request attempt {attempt} failed: {error}.")

                if attempt < self._max_retry:
                    time.sleep(min(2**attempt, 30))

        return None

    @staticmethod
    def _extract_json_array(html_content: str) -> Optional[list]:
        """
        Extract and decode the embedded originalData JSON array.

        Args:
        - html_content: Raw HTML response from Macrotrends.

        Returns:
        - A non-empty list of metric dictionaries, or None if extraction or decoding fails.
        """

        # Locate the originalData array in the embedded JavaScript source
        regex_match = re.search(
            r"originalData\s*[:=]\s*(\[.*?\])\s*[,;\n]", html_content, 
            re.DOTALL
        )

        if not regex_match:
            return None

        try:
            # Decode the extracted JSON array
            parsed_records = json.loads(regex_match.group(1))

        except json.JSONDecodeError as error:
            print(f"[macrotrends] JSON decoding failed: {error}.")
            return None

        # Require a non-empty list containing dictionary records
        if (
            not isinstance(parsed_records, list)
            or not parsed_records
            or not isinstance(parsed_records[0], dict)
        ):
            return None

        return parsed_records

    def _validate(self, fundamentals: pd.DataFrame, ticker: str) -> bool:
        """Validate the required metric columns and DataFrame contents."""

        # Identify required metrics that are missing from the dataset.
        missing_columns = [column for column in self.REQUIRED_COLUMNS if column not in fundamentals.columns]

        if missing_columns:
            print(f"[macrotrends] {ticker}: missing required columns {missing_columns}.")
            return False

        # Reject datasets without any reporting rows
        if fundamentals.empty:
            print(f"[macrotrends] {ticker}: empty fundamentals DataFrame.")
            return False

        return True

    # ---------- Cache management ----------
    def _quarter_end(self, as_of: str) -> str:
        """Return the latest quarterly cache marker on or before `as_of`."""
        target_date = pd.Timestamp(as_of)

        # Generate quarterly markers for the target year
        quarter_markers = [pd.Timestamp(target_date.year, month, 1) for month in (3, 6, 9, 12)]

        # Include the previous year's final quarter for early-year dates
        quarter_markers.append(pd.Timestamp(target_date.year - 1, 12, 1))

        # Select the latest marker that does not exceed the target date
        eligible_markers = [marker for marker in quarter_markers if marker <= target_date]

        return max(eligible_markers).strftime("%Y-%m-%d")

    def _load_from_cache(self, ticker: str) -> Optional[pd.DataFrame]:
        """Load the newest cached fundamentals snapshot for a ticker."""

        # Discover cached snapshots using their ticker-specific filename prefix
        cached_files = sorted(self._cache_dir.glob(f"{ticker}_fundamentals_*.csv"))

        if not cached_files:
            return None

        try:
            # Load the newest snapshot and restore its date index
            fundamentals = pd.read_csv(cached_files[-1])
            fundamentals["Date"] = pd.to_datetime(fundamentals["Date"])

            return fundamentals.set_index("Date").sort_index(ascending=False)

        except Exception as error:
            print(f"[macrotrends] {ticker}: cache read failed: {error}.")
            return None

    def _save_to_cache(self, ticker: str, fundamentals: pd.DataFrame, as_of: str) -> None:
        """Atomically save a fundamentals snapshot and remove older snapshots."""

        # Build the destination filename using the quarterly cache marker
        cache_path = self._cache_dir / f"{ticker}_fundamentals_{self._quarter_end(as_of)}.csv"
        temp_path = cache_path.with_suffix(".csv.tmp")

        # Write the complete snapshot to a temporary file first
        fundamentals.to_csv(temp_path)

        # Atomically replace the destination with the completed snapshot
        os.replace(temp_path, cache_path)

        # Remove older snapshots to retain only the latest cached version
        for cached_file in self._cache_dir.glob(f"{ticker}_fundamentals_*.csv"):
            if cached_file.name != cache_path.name:
                cached_file.unlink()
                print(f"[macrotrends] {ticker}: removed old cache {cached_file.name}.")

    def _filter_as_of(self, fundamentals: pd.DataFrame, as_of: str) -> pd.DataFrame:
        """
        Return reporting periods on or before the requested cutoff date.

        Exclude later periods to prevent look-ahead bias when using historical fundamentals in backtests.
        """

        cutoff_date = pd.Timestamp(as_of)
        return fundamentals[fundamentals.index <= cutoff_date]