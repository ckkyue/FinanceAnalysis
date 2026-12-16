# core/fundamentals/provider.py
from abc import ABC, abstractmethod
from typing import Optional

import pandas as pd

class FundamentalsProvider(ABC):
    """Define the interface for retrieving historical company fundamentals."""

    @abstractmethod
    def get_fundamentals(self, ticker: str, as_of: str) -> Optional[pd.DataFrame]:
        """Return fundamentals available as of the specified reference date."""
        ...

class FinvizProvider(FundamentalsProvider):
    """Retrieve current snapshot company fundamentals from Finviz."""

    def __init__(self):
        """Initialize the Finviz quote provider class."""
        from pyfinviz.quote import Quote

        self._quote_cls = Quote

    def get_fundamentals(self, ticker: str, as_of: str) -> Optional[pd.DataFrame]:
        """
        Return current snapshot fundamental metrics from Finviz.

        Finviz only provides current point-in-time metrics rather than historical statements. 
        The `as_of` parameter is accepted for interface compatibility.

        Args:
        - ticker: Security identifier.
        - as_of: Reference date used across fundamental provider interfaces.

        Returns:
        - A DataFrame containing current fundamentals, or None if retrieval fails.
        """

        try:
            quote = self._quote_cls(ticker=ticker)
            return quote.fundamental_df
        
        except Exception as error:
            print(f"[finviz] {ticker} failed: {error}.")
            return None