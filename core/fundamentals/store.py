# core/fundamentals/store.py
import json
import os
import time
from typing import Optional

from core.utils.rate_limit import RateLimiter

class StockInfoStore:
    """
    Persist stock fundamental metadata as JSON files.

    Wrap each record with a retrieval timestamp and enforce a time-to-live (TTL).
    """

    SECONDS_PER_DAY = 86400

    def __init__(self, store_dir: str = "Fundamentals/stock_info", ttl_days: int = 30):
        """Initialize the storage directory and cache expiration period."""
        self._store_dir = store_dir
        self._ttl_days = ttl_days

        # Create the storage directory if it does not already exist
        os.makedirs(self._store_dir, exist_ok=True)

    def _get_file_path(self, ticker: str) -> str:
        """Return the JSON file path for the specified ticker."""
        return os.path.join(self._store_dir, f"{ticker}.json")

    def get(self, ticker: str) -> Optional[dict]:
        """Return cached fundamentals if the record exists and has not expired."""
        file_path = self._get_file_path(ticker)

        # Return None when no cached record exists
        if not os.path.exists(file_path):
            return None

        # Load the cached record from disk
        with open(file_path, "r") as file:
            record = json.load(file)

        # Return None when the cached record has exceeded its TTL
        cache_age_seconds = time.time() - record["retrieved_at"]
        ttl_seconds = self._ttl_days * self.SECONDS_PER_DAY

        if cache_age_seconds > ttl_seconds:
            return None

        # Return the cached company fundamentals
        return record["info"]

    def set(self, ticker: str, info: dict) -> None:
        """Save company fundamentals with the current retrieval timestamp."""
        
        # Wrap the fundamentals in a timestamped cache record
        record = {
            "retrieved_at": time.time(),
            "info": info,
        }

        # Persist the cache record to its ticker-specific JSON file
        with open(self._get_file_path(ticker), "w") as file:
            json.dump(record, file)

class StockInfoService:
    """
    Retrieve stock fundamental data using a cache-aside strategy.

    Return valid cached data when available; otherwise fetch data from Yahoo Finance and cache the result.
    """

    def __init__(self, store: StockInfoStore, session=None, min_interval: float = 0.2):
        """Initialize the storage, HTTP session, and rate limiter."""
        self._store = store
        self._session = session
        self._rate_limiter = RateLimiter(min_interval)

    def get(self, ticker: str) -> Optional[dict]:
        """
        Return stock fundamentals from the cache or Yahoo Finance.

        Cache valid results before returning them. Return None when the fetched data does not contain a usable fundamentals record.
        """

        # Return cached fundamentals when a valid record is available
        cached_info = self._store.get(ticker)

        if cached_info is not None:
            return cached_info

        # Fetch fundamentals from Yahoo Finance on a cache miss
        import yfinance as yf

        stock_info = yf.Ticker(ticker, session=self._session).info

        # Apply rate limiting before the next request can proceed
        self._rate_limiter.wait()

        # Cache and return results that contain a usable data payload
        if stock_info and len(stock_info) > 1:
            self._store.set(ticker, stock_info)
            return stock_info

        # Return None when Yahoo Finance provides no usable fundamentals
        return None