# Sector Rotation outputs

All backtests use a 0.1% transaction fee per trade leg (cost = 0.1% x 2 x one-way turnover).

| Folder | Script | Contents |
|---|---|---|
| `subsector_coverage/` | `Program/sector_rotation/subsector_coverage.py` | Tier A/B/C ETF coverage and recommendations (input for Tier A+B) |
| `15_asset/` | `Program/sector_rotation.py` | Original 15-asset rotation: performance, signals, selection frequency, weights, NAV plots |
| `tier_ab/` | `Program/sector_rotation/tier_ab.py rotation` | Tier A+B (40) and +GLD/TLT (42) top-5 HRP rotation outputs |
| `tests/` | `Program/sector_rotation/tier_ab.py stability`, `Program/sector_rotation/tier_ab.py turnover` | Tier A+B parameter stability and turnover-reduction tests |
| `extended_15/` | `Program/sector_rotation/extended_15.py stability`, `extra`, `hrp`, `tsmom` | 15-asset strategy extended to 2009 via spliced IYZ→XLC and IYR→XLRE; performance, stability, extra-ETF tests (TQQQ/TECL/IEF/SHY), HRP weighting and time-series momentum comparisons |

Typical run order:

There are four Sector Rotation scripts: `subsector_coverage.py`, `sector_rotation.py`, `tier_ab.py`, and `extended_15.py`.

```bash
MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/subsector_coverage.py
MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/tier_ab.py rotation
MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/tier_ab.py stability
MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/tier_ab.py turnover
MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation.py
MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/extended_15.py stability
MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/extended_15.py extra
MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/extended_15.py hrp
MPLBACKEND=Agg ~/.venv/jupyter/bin/python Program/sector_rotation/extended_15.py tsmom
```

`tier_ab.py` and `extended_15.py` accept `all` (default) to run every task in one go.
