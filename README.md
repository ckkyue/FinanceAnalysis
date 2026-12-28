# FinanceAnalysis

FinanceAnalysis is a Python research toolkit for stock screening, market analysis, and technical/fundamental factor studies. It combines data from `yfinance`, TradingView, Finviz, and Macrotrends to produce ranked stock lists, Excel exports, and supporting charts.

## Main Entry Points

- [Program/screening/stock_screener.py](Program/screening/stock_screener.py) runs the stock selection workflow and exports screened candidates.
- [Program/screening/market_analysis.py](Program/screening/market_analysis.py) runs broader market and sector analysis plus chart generation.
- [Program/sp500_regime/sp500_mmth_test.py](Program/sp500_regime/sp500_mmth_test.py) runs the S&P 500 MMTH/MMFI regime analysis.
- [Program/sp500_regime/sp500_vol_target.py](Program/sp500_regime/sp500_vol_target.py) runs the S&P 500 volatility-targeting analysis.
- [Program/sector_rotation.py](Program/sector_rotation.py) runs the sector rotation backtest; topic-specific scripts are in [Program/sector_rotation/](Program/sector_rotation/).
- [Program/mpf/mpf_analysis.py](Program/mpf/mpf_analysis.py) runs the MPF analysis.
- Notebooks are in [Program/notebooks/](Program/notebooks/).

## Repository Layout

- [Program/](Program/) - Python code grouped by topic:
  - `sp500_regime/` - S&P 500 MMTH/regime and vol-targeting scripts
  - `sector_rotation/` - sector rotation and tier A/B scripts
  - `screening/` - stock screener, market analysis, technicals, plotting, fundamentals
  - `mpf/` - MPF analysis script
  - `notebooks/` - research notebooks (and local notebook cache)
  - `mt5/` - MetaTrader source files
  - `sector_rotation.py`, `helper_functions.py`, `pyfinviz_quote_patched.py` - shared modules
- [Result/](Result/) - generated research outputs grouped by topic:
  - `sp500_regime/` - MMTH/MMFI and volatility-targeting outputs
  - `sector_rotation/` - sector rotation, tier A/B and subsector coverage outputs
  - `etf/` - ETF comparison output and figures
  - `mpf/` - MPF reports, figures, technical notes, and cached fund data
  - `stock_screening/` - **local-only**; intentionally empty on GitHub
  - `backtest_stock_screening/` - **local-only**; intentionally empty on GitHub
- [Price data/](Price%20data/) - local cached market price data; **intentionally empty on GitHub**
- [Fundamentals/](Fundamentals/) - local cached fundamentals/earnings data; **intentionally empty on GitHub**
- [Constituents data/](Constituents%20data/) - index constituent data used by the screening scripts
- [Reference data/](Reference%20data/) - static research/reference CSVs (Fama-French factors)
- `core/`, `tests/`, `pyproject.toml` - local-only OOP refactor files; intentionally ignored and not committed
- [LICENSE](LICENSE), [requirements.txt](requirements.txt)

Note: Git does not track empty directories. The folders marked **empty on GitHub** are ignored in `.gitignore`, so they exist locally but will not appear as tracked folders until they contain a tracked placeholder such as `.gitkeep`.

## Setup

Clone the repository and install dependencies:

```bash
git clone --depth 1 https://github.com/ckkyue/FinanceAnalysis.git
cd FinanceAnalysis
pip install -r requirements.txt
```

If you see issues with market data downloads, update `yfinance`:

```bash
pip install --upgrade yfinance
```

Note: scripts that import `core.*` require the local `core/` package (not committed in this snapshot) to be present in the repository root.

## Dependencies

The project uses:

- arch
- matplotlib
- numpy
- openpyxl
- pandas
- pyfinviz
- python-dateutil
- requests
- requests-ratelimiter
- scikit-learn
- scipy
- seaborn
- statsmodels
- tqdm
- tvDatafeed
- xlrd
- yfinance

## Typical Workflow

1. Run [Program/screening/stock_screener.py](Program/screening/stock_screener.py) to build ranked stock lists and Excel reports.
2. Run [Program/screening/market_analysis.py](Program/screening/market_analysis.py) to generate sector rotation and market breadth outputs.
3. Review files in [Result/](Result/) and cached data in [Price data/](Price%20data/) and [Fundamentals/](Fundamentals/).

## Data Sources

- `yfinance` for historical price data and some stock metadata.
- TradingView via `tvDatafeed` for alternate price retrieval.
- Finviz for summary fundamentals.
- Macrotrends and AlphaQuery for historical fundamentals and earnings dates.

## Notes

- Several scripts create or overwrite CSV and Excel files in the data and result folders.
- Local data folders (`Price data/`, `Fundamentals/`, `Result/stock_screening/`, `Result/backtest_stock_screening/`) are ignored to keep the repository lightweight.
- Some notebooks and MetaTrader source files are exploratory or auxiliary rather than part of the main Python workflow.

## Disclaimer

This repository does not constitute investment advice and does not recommend any investment product.
