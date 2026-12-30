"""Run momentum_12_1.py across ADV60 liquidity thresholds and save a sensitivity table."""
from pathlib import Path
import os
import re
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "Program" / "momentum" / "momentum_12_1.py"
OUT_DIR = ROOT / "Result" / "momentum"
THRESHOLDS = [0.0, 1e6, 5e6, 20e6, 50e6, 10e6]  # 10m last to leave default outputs

ELIGIBLE_RE = re.compile(r"Eligible universe per rebalance min/median/max: (\d+)/(\d+)/(\d+)")
HOLDINGS_RE = re.compile(r"Holdings count min/max: (\d+)/(\d+)")
LS_HOLDINGS_RE = re.compile(r"Long-short holdings per side min/max: (\d+)/(\d+)")


def parse_stdout(out: str) -> dict:
    elig = ELIGIBLE_RE.search(out)
    hold = HOLDINGS_RE.search(out)
    ls_hold = LS_HOLDINGS_RE.search(out)
    return {
        "Eligible Min": int(elig.group(1)) if elig else None,
        "Eligible Median": int(elig.group(2)) if elig else None,
        "Eligible Max": int(elig.group(3)) if elig else None,
        "Long Holdings Min": int(hold.group(1)) if hold else None,
        "Long Holdings Max": int(hold.group(2)) if hold else None,
        "LS Holdings Min": int(ls_hold.group(1)) if ls_hold else None,
        "LS Holdings Max": int(ls_hold.group(2)) if ls_hold else None,
    }


rows = []
for threshold in THRESHOLDS:
    env = os.environ.copy()
    env["MIN_ADV"] = str(threshold)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    label = "none" if threshold == 0 else f"${threshold/1e6:.0f}m"
    print(f"Running MIN_ADV={label}...", flush=True)
    result = subprocess.run(
        [sys.executable, "-u", str(SCRIPT)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300
    )
    if result.returncode != 0:
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        raise RuntimeError(f"backtest failed for MIN_ADV={threshold}")
    info = parse_stdout(result.stdout)
    metrics = pd.read_csv(OUT_DIR / "metrics.csv").set_index("Portfolio")
    row = {"MIN_ADV": threshold, "Label": label, **info}
    for port in ["Momentum_12_1", "Momentum_12_1_LS", "SPY", "QQQ"]:
        if port in metrics.index:
            for col in metrics.columns:
                row[f"{port}_{col}"] = metrics.loc[port, col]
    rows.append(row)
    print(f"  done: long CAGR={row.get('Momentum_12_1_CAGR'):.2%}, "
          f"LS CAGR={row.get('Momentum_12_1_LS_CAGR'):.2%}", flush=True)

sens = pd.DataFrame(rows).sort_values("MIN_ADV").reset_index(drop=True)
sens.to_csv(OUT_DIR / "adv_sensitivity.csv", index=False)
print(f"Saved: {OUT_DIR / 'adv_sensitivity.csv'}")
print(sens[["Label", "Momentum_12_1_CAGR", "Momentum_12_1_Volatility",
            "Momentum_12_1_Sharpe", "Momentum_12_1_Max Drawdown",
            "Momentum_12_1_LS_CAGR", "Momentum_12_1_LS_Volatility",
            "Momentum_12_1_LS_Sharpe", "Eligible Min", "Eligible Median"]].to_string(index=False))
