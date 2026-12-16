# core/data/calendar.py
from datetime import datetime, timedelta
from typing import Optional

class MarketClock:
    """
    Determine the latest fully closed trading date for a market.

    Account for exchange timezones, weekends, and daily cutoff times.
    """

    # Map supported market tickers to their local cutoff times and IANA timezones
    MARKETS = {
        "^HSI": {"cutoff": (16, 10), "tz": "Asia/Hong_Kong"},  # Hang Seng Index
        "^GSPC": {"cutoff": (16, 0), "tz": "America/New_York"},  # S&P 500
        "^IXIC": {"cutoff": (16, 0), "tz": "America/New_York"},  # NASDAQ Composite
    }

    def __init__(self, index_name: str):
        """Initialize the market clock for a supported index ticker."""
        import zoneinfo

        if index_name not in self.MARKETS:
            raise KeyError(f"Index '{index_name}' is not configured in MarketClock. Available indexes: {list(self.MARKETS.keys())}.")

        market_config = self.MARKETS[index_name]

        # Use the market's timezone to handle local time and daylight saving transitions
        self._timezone = zoneinfo.ZoneInfo(market_config["tz"])

        # Store the daily cutoff time as separate hour and minute values
        self._cutoff_hour, self._cutoff_minute = market_config["cutoff"]

    def latest_trading_date(self, now: Optional[datetime] = None) -> str:
        """Return the latest fully closed trading date in YYYY-MM-DD format."""
        
        # Normalize the reference time to the market's local timezone
        current_time = now or datetime.now(self._timezone)
        local_time = current_time.astimezone(self._timezone)

        # On weekends, return the most recent Friday
        if local_time.weekday() == 5:
            return (local_time - timedelta(days=1)).strftime("%Y-%m-%d")

        if local_time.weekday() == 6:
            return (local_time - timedelta(days=2)).strftime("%Y-%m-%d")

        # Before the daily cutoff, use the previous trading day
        current_time_tuple = (local_time.hour, local_time.minute)
        cutoff_time_tuple = (self._cutoff_hour, self._cutoff_minute)

        if current_time_tuple < cutoff_time_tuple:
            local_time -= timedelta(days=1)

            # Skip the weekend when rolling back to the previous trading day
            if local_time.weekday() == 5:
                local_time -= timedelta(days=1)
            elif local_time.weekday() == 6:
                local_time -= timedelta(days=2)

        return local_time.strftime("%Y-%m-%d")