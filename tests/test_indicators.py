# tests/test_indicators.py — First test: Lock behavior before moving technicals.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Program"))

import pandas as pd
from technicals import SMA, EMA, RSI

def test_sma_basic(sample_price_df):
    sma = SMA(sample_price_df, 5)
    sma_exp = sample_price_df["Close"].iloc[-5:].mean()
    assert abs(sma.iloc[-1] - sma_exp) < 1e-9

def test_rsi_range(sample_price_df):
    rsi_df = RSI(sample_price_df.copy())
    rsi = rsi_df["RSI"].dropna()
    assert ((rsi >= 0) & (rsi <= 100)).all()