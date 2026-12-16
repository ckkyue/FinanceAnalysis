# core/data/provider.py
import io
import threading
import time
from abc import ABC, abstractmethod
from contextlib import redirect_stdout, redirect_stderr
import datetime as dt
from typing import Optional

from dateutil.relativedelta import relativedelta
import pandas as pd
import tvDatafeed as tv
from tvDatafeed import Interval

from core.data.cache import DiskCache
from core.utils.rate_limit import RateLimiter

class PriceProvider(ABC):
    """
    Define the interface for historical price data providers.

    Concrete implementations must provide a consistent API for retrieving price data from sources such as Yahoo Finance or TradingView.
    """

    @abstractmethod
    def get_prices(self, ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
        """Return historical price data for the requested date range."""
        ...

def validate_price_df(price_data: pd.DataFrame, ticker: str) -> bool:
    """Validate the required columns, index type, and contents of price data."""

    # Ensure all required OHLCV columns are present
    required_columns = {"Open", "High", "Low", "Close", "Volume"}
    missing_columns = required_columns - set(price_data.columns)

    if missing_columns:
        print(f"[validate] {ticker}: missing columns {missing_columns}.")
        return False
    
    # Require a DatetimeIndex for time-series operations
    if not isinstance(price_data.index, pd.DatetimeIndex):
        print(f"[validate] {ticker}: index is not a DatetimeIndex.")
        return False

    # Reject columns that contain only missing values
    if price_data.isna().all().any():
        print(f"[validate] {ticker}: all-NaN columns present.")
        return False

    return True

class YFinanceProvider(PriceProvider):
    """
    Retrieve historical price data from Yahoo Finance.

    Handle retry attempts, rate-limit backoff, console error detection, timestamp normalization, and optional price adjustments.
    """

    # Maximum supported historical lookback periods for intraday intervals
    INTERVAL_PERIODS = {
        "1m": relativedelta(days=7),
        "2m": relativedelta(days=59),
        "5m": relativedelta(days=59),
        "15m": relativedelta(days=59),
        "30m": relativedelta(days=59),
        "90m": relativedelta(days=59),
        "60m": relativedelta(days=729),
        "1h": relativedelta(days=729),
    }

    def __init__(self, session = None, interval: str = "1d", max_period: bool = False, auto_adjust: bool = False, adj: bool = False):
        """Initialize the Yahoo Finance client configuration."""
        self._session = session
        self._interval = interval
        self._max_period = max_period
        self._auto_adjust = auto_adjust
        self._adj = adj

    def get_prices(self, ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
        """Fetch, normalize, and validate historical price data."""
        import yfinance as yf

        # Calculate the earliest permitted request date for the selected interval
        lookback_period = self.INTERVAL_PERIODS.get(self._interval, relativedelta(years=40))
        request_start_date = (dt.datetime.strptime(end, "%Y-%m-%d") - lookback_period).strftime("%Y-%m-%d")

        if self._max_period:
            request_start_date = start

        price_data = None
        fatal_error_detected = False
        max_retry = 5
        retry_delay_seconds = 5

        for attempt in range(1, max_retry + 1):
            stdout_buffer = io.StringIO()
            stderr_buffer = io.StringIO()

            try:
                # Capture console output to detect errors reported by yfinance
                with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
                    download_params = {
                        "session": self._session,
                        "auto_adjust": self._auto_adjust,
                    }

                    if self._max_period:
                        price_data = yf.download(ticker, **download_params)
                    else:
                        price_data = yf.download(ticker, start=request_start_date, end=end, interval=self._interval, **download_params)

                # Stop retrying when yfinance reports a known fatal error
                captured_output = (stdout_buffer.getvalue() + stderr_buffer.getvalue()) 

                fatal_error_types = (
                    "YFInvalidPeriodError",
                    "YFPricesMissingError",
                    "YFTzMissingError",
                )

                for error_type in fatal_error_types:
                    if error_type in captured_output:
                        print(f"{error_type} for {ticker}. Aborting further attempts.")
                        fatal_error_detected = True
                        break

                if fatal_error_detected:
                    break

                # Stop retrying when the download returns usable data
                if price_data is not None and not price_data.empty:
                    break

                print(f"Empty DataFrame for {ticker} on attempt {attempt}.")

                if attempt < max_retry:
                    time.sleep(retry_delay_seconds)

            except Exception as error:
                error_message = str(error).lower()
                print(f"Error downloading {ticker} on attempt {attempt}: {error}.")

                # Increase the delay when a rate-limit response is suspected
                if (
                    "rate" in error_message
                    or "limit" in error_message
                    or "429" in error_message
                ):
                    retry_delay_seconds = 30

                if attempt < max_retry:
                    print(f"Retrying in {retry_delay_seconds} seconds...")
                    time.sleep(retry_delay_seconds)

        # Return None when all download attempts fail
        if price_data is None or price_data.empty:
            print(
                f"Failed to retrieve price data for {ticker} "
                f"after {max_retry} attempts."
            )
            return None

        # Flatten multi-level columns returned by yfinance
        if isinstance(price_data.columns, pd.MultiIndex):
            price_data.columns = price_data.columns.droplevel(1)

        # Normalize the index according to the selected interval
        if self._interval == "1d":
            price_data.index = pd.to_datetime(price_data.index.date)
            price_data.index.name = "Date"
        else:
            price_data.index = pd.to_datetime(price_data.index, utc=True)
            price_data.index.name = "Datetime"

        # Apply dividend and split adjustments when requested
        if self._adj and "Adj Close" in price_data.columns:
            valid_close_mask = price_data["Close"] != 0

            for column in ["Open", "High", "Low", "Close"]:
                price_data.loc[valid_close_mask, column] = (
                    price_data.loc[valid_close_mask, "Adj Close"] 
                    / price_data.loc[valid_close_mask, "Close"]
                    * price_data.loc[valid_close_mask, column]
                )

            price_data.drop(columns=["Adj Close"], inplace=True)

        # Validate the final DataFrame before returning it
        if not validate_price_df(price_data, ticker):
            print(f"Failed to validate price data for {ticker}.")
            return None

        return price_data

class TVDatafeedProvider(PriceProvider):
    """
    Retrieve historical price data from TradingView using tvDatafeed.

    Map standard interval strings to TradingView interval enums and normalize the returned data to the common price-provider format.
    """

    # Map supported interval strings to tvDatafeed interval enums
    INTERVAL_MAP = {
        "1m": Interval.in_1_minute,
        "5m": Interval.in_5_minute,
        "15m": Interval.in_15_minute,
        "30m": Interval.in_30_minute,
        "1d": Interval.in_daily,
        "1wk": Interval.in_weekly,
        "1mo": Interval.in_monthly,
    }

    def __init__(self, exchange: str = "INDEX", interval: str = "1d", n_bars: int = 10000):
        """Initialize the TradingView provider configuration."""
        self._exchange = exchange
        self._interval = interval
        self._n_bars = n_bars

    def get_prices(self, ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
        """Fetch, normalize, filter, and validate TradingView price data."""

        # Initialize the TradingView client and resolve the requested interval
        tv_client = tv.TvDatafeed()
        tv_interval = self.INTERVAL_MAP.get(self._interval, Interval.in_daily)

        # Retrieve historical bars from TradingView
        price_data = tv_client.get_hist(symbol=ticker, exchange=self._exchange, interval=tv_interval, n_bars=self._n_bars)

        # Return None when the provider returns no data
        if price_data is None or price_data.empty:
            print(f"Failed to fetch price data for {ticker} from TradingView.")
            return None

        # Standardize column names and convert the index to datetime values
        price_data.columns = [column.capitalize() for column in price_data.columns]
        price_data.index = pd.to_datetime(price_data.index)
        price_data.index = price_data.index.normalize()

        # Restrict the result to the requested date range
        price_data = price_data[(price_data.index >= start) & (price_data.index <= end)]

        # Return None when no bars fall within the requested date range
        if price_data.empty:
            print(f"No price data for {ticker} between {start} and {end}.")
            return None

        price_data.index.name = "Date"

        # Validate the final DataFrame before returning it
        if not validate_price_df(price_data, ticker):
            print(f"Failed to validate price data for {ticker}.")
            return None

        return price_data

class RateLimitedProvider(PriceProvider):
    """
    Decorator that enforces a minimum interval between provider requests.

    Delegate price retrieval to the wrapped provider after rate limiting.
    """

    def __init__(self, inner: PriceProvider, min_interval: float = 0.2):
        """Initialize the wrapped provider and rate limiter."""
        self._inner = inner
        self._rate_limiter = RateLimiter(min_interval)

    def get_prices(self, ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
        """Apply rate limiting before delegating the price request."""
        self._rate_limiter.wait()
        return self._inner.get_prices(ticker, start, end)

class CachedPriceProvider(PriceProvider):
    """
    Decorator that checks the local cache before requesting price data.

    Return valid cached results immediately and cache successfully retrieved data for subsequent requests.
    """

    def __init__(self, inner: PriceProvider, cache: DiskCache, max_retry: int = 5):
        """Initialize the wrapped provider, cache, and retry limit."""
        self._inner = inner
        self._cache = cache
        self._max_retry = max_retry

    def get_prices(self, ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
        """Return cached prices or fetch and cache data from the wrapped provider."""

        # Build the cache key for the requested ticker and end date
        cache_key = f"{ticker}_{end}"
        cached_data = self._cache.get(cache_key)

        # Return cached data immediately when a valid entry exists
        if cached_data is not None:
            return cached_data

        # Fetch price data with retries for unexpected provider exceptions
        for attempt in range(1, self._max_retry + 1):
            try:
                price_data = self._inner.get_prices(ticker, start, end)

                # Cache non-empty results for subsequent requests
                if price_data is not None and not price_data.empty:
                    self._cache.set(cache_key, price_data)

                return price_data

            except Exception as error:
                print(f"[provider] {ticker} attempt {attempt} failed: {error}.")

                # Apply exponential backoff, capped at 30 seconds
                if attempt < self._max_retry:
                    time.sleep(min(2**attempt, 30))

        # Return None when every retry attempt fails.
        return None