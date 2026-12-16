from core.data.cache import DiskCache
from core.data.provider import CachedPriceProvider, RateLimitedProvider, YFinanceProvider

def build_price_provider(interval: str = "1d") -> CachedPriceProvider:
    """
    Build a price provider with caching and rate limiting.

    Provider chain:
    - CachedPriceProvider -> RateLimitedProvider -> YFinanceProvider

    Cache hits return immediately. 
    Cache misses pass through the rate limiter before reaching Yahoo Finance, and successful results are cached on disk.
    """

    # Initialize the base provider for Yahoo Finance requests
    base_provider = YFinanceProvider(interval=interval)

    # Apply rate limiting to outbound price requests
    rate_limited_provider = RateLimitedProvider(base_provider, min_interval=0.2)

    # Wrap the provider with caching to bypass network requests on cache hits
    return CachedPriceProvider(
        rate_limited_provider,
        DiskCache(),
    )