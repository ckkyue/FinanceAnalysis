# core/data/cache.py
import os
import time
from typing import Optional

import pandas as pd

class DiskCache:
    """
    Persist price DataFrames as Parquet files.

    Enforce a time-to-live (TTL) based on file modification time and use atomic file replacement when writing cached data.
    """

    SECONDS_PER_DAY = 86400

    def __init__(self, cache_dir: str = "Price data/parquet", ttl_days: int = 1):
        """Initialize the cache directory and expiration period."""
        self._cache_dir = cache_dir
        self._ttl_days = ttl_days

        # Create the cache directory if it does not already exist
        os.makedirs(self._cache_dir, exist_ok=True)

    def _get_file_path(self, cache_key: str) -> str:
        """Return the Parquet file path for the specified cache key."""
        return os.path.join(self._cache_dir, f"{cache_key}.parquet")

    def get(self, cache_key: str) -> Optional[pd.DataFrame]:
        """Return a cached DataFrame if the file exists and has not expired."""
        file_path = self._get_file_path(cache_key)

        # Return None when no cached file exists
        if not os.path.exists(file_path):
            return None
        
        # Return None when the cached file has exceeded its TTL
        cache_age_seconds = time.time() - os.path.getmtime(file_path)
        ttl_seconds = self._ttl_days * self.SECONDS_PER_DAY

        if cache_age_seconds > ttl_seconds:
            return None

        # Load the cached Parquet file into a DataFrame.
        return pd.read_parquet(file_path)

    def set(self, cache_key: str, price_data: pd.DataFrame) -> None:
        """Persist a DataFrame using an atomic file replacement."""
        file_path = self._get_file_path(cache_key)

        # Use a process-specific temporary path to reduce write collisions
        temp_path = f"{file_path}.{os.getpid()}.tmp"

        # Write the complete DataFrame before replacing the cached file
        price_data.to_parquet(temp_path)

        # Atomically replace the destination to avoid partially written cache files
        os.replace(temp_path, file_path)