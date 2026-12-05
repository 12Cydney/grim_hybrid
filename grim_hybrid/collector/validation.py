"""
collector.validation
====================
Load-time checks for the two CSV kinds the data pipeline reads:

* history CSVs (``{SYMBOL}_{H1|M15|M1}.csv`` from ``mt5/history_dump.mq5``),
  read by ``collect_training_data.py --from-csv``;
* the training CSV written by the collector and read by ``trainer/train_model.py``.

Every check fails closed: problems are collected into one
``DataValidationError`` whose message lists each problem (column, count and
the first offending row indices). Nothing is filled, dropped or repaired.
Strategy logic is not touched here.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HISTORY_COLUMNS = ("time", "open", "high", "low", "close")
TRAINING_META_COLUMNS = ("symbol", "timestamp", "outcome")
ALLOWED_OUTCOMES = (0, 1)

# Plausible epoch-seconds window for broker/UTC timestamps.
MIN_PLAUSIBLE_TS = datetime(2000, 1, 1, tzinfo=timezone.utc).timestamp()
MAX_FUTURE_SLACK = 86400.0   # broker clocks run ahead of UTC by a few hours at most

_MAX_ROWS_SHOWN = 10


class DataValidationError(ValueError):
    """Raised when a CSV fails validation. ``problems`` holds one line per issue."""

    def __init__(self, source: str, problems: list[str]):
        self.source = source
        self.problems = list(problems)
        lines = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"{source}: {len(self.problems)} validation problem(s):\n{lines}")


def _rows(mask) -> str:
    idx = np.flatnonzero(np.asarray(mask))
    shown = ", ".join(str(int(i)) for i in idx[:_MAX_ROWS_SHOWN])
    more = f", ... (+{len(idx) - _MAX_ROWS_SHOWN} more)" if len(idx) > _MAX_ROWS_SHOWN else ""
    return f"rows [{shown}{more}]"


def _numeric(df: pd.DataFrame, col: str, problems: list[str]) -> pd.Series:
    """Column as float; reports non-numeric and non-finite cells (row = 0-based data row)."""
    raw = df[col]
    num = pd.to_numeric(raw, errors="coerce").astype(float)
    non_numeric = num.isna() & raw.notna()
    if non_numeric.any():
        problems.append(f"column '{col}': {int(non_numeric.sum())} non-numeric value(s) at {_rows(non_numeric)}")
    missing = raw.isna()
    if missing.any():
        problems.append(f"column '{col}': {int(missing.sum())} missing value(s) at {_rows(missing)}")
    inf = np.isinf(num.to_numpy())
    if inf.any():
        problems.append(f"column '{col}': {int(inf.sum())} infinite value(s) at {_rows(inf)}")
    return num


def non_finite_report(df: pd.DataFrame, columns) -> list[str]:
    """Per-column report of missing / non-numeric / infinite values (empty list = clean)."""
    problems: list[str] = []
    for c in columns:
        _numeric(df, c, problems)
    return problems


# ---------------------------------------------------------------------
# History CSVs (history_dump.mq5 -> collector --from-csv)
# ---------------------------------------------------------------------
def validate_history_csv(df: pd.DataFrame, symbol: str, timeframe_seconds: int, source: str,
                         expected_symbol: str | None = None, now: float | None = None) -> pd.DataFrame:
    """Validate one history CSV. Returns ``df`` unchanged when clean, else raises.

    ``symbol`` is the symbol encoded in the file name; ``expected_symbol`` is
    the one the collector asked for (they must match - no silent mix-ups).
    """
    problems: list[str] = []
    if expected_symbol is not None and str(symbol).upper() != str(expected_symbol).upper():
        problems.append(f"symbol identity: file is for '{symbol}' but '{expected_symbol}' was requested")
    if "symbol" in df.columns:
        other = df["symbol"].astype(str).str.upper() != str(symbol).upper()
        if other.any():
            problems.append(f"symbol identity: {int(other.sum())} row(s) name another symbol at {_rows(other)}")

    missing_cols = [c for c in HISTORY_COLUMNS if c not in df.columns]
    if missing_cols:
        problems.append(f"missing required column(s) {missing_cols}; found {list(df.columns)}")
        raise DataValidationError(source, problems)
    if len(df) == 0:
        problems.append("file has no rows")
        raise DataValidationError(source, problems)

    cols = {c: _numeric(df, c, problems) for c in HISTORY_COLUMNS}
    t = cols["time"].to_numpy()
    finite_t = np.isfinite(t)

    now = time.time() if now is None else now
    bad_range = finite_t & ((t < MIN_PLAUSIBLE_TS) | (t > now + MAX_FUTURE_SLACK))
    if bad_range.any():
        problems.append(f"column 'time': {int(bad_range.sum())} timestamp(s) outside "
                        f"2000-01-01 .. now+1d (not epoch seconds?) at {_rows(bad_range)}")
    misaligned = finite_t & (np.mod(t, timeframe_seconds) != 0)
    if misaligned.any():
        problems.append(f"column 'time': {int(misaligned.sum())} timestamp(s) not aligned to "
                        f"{timeframe_seconds}s bars (wrong timeframe file?) at {_rows(misaligned)}")
    if len(t) > 1:
        d = np.diff(t)
        dup = np.concatenate([[False], d == 0])
        back = np.concatenate([[False], d < 0])
        if dup.any():
            problems.append(f"column 'time': {int(dup.sum())} duplicate timestamp(s) at {_rows(dup)}")
        if back.any():
            problems.append(f"column 'time': not chronological - {int(back.sum())} timestamp(s) "
                            f"earlier than the previous row at {_rows(back)}")

    o, h, l, c = (cols[k].to_numpy() for k in ("open", "high", "low", "close"))
    ok = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    bad_ohlc = ok & ((h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (l <= 0))
    if bad_ohlc.any():
        problems.append(f"OHLC: {int(bad_ohlc.sum())} bar(s) with high < max(open,close), "
                        f"low > min(open,close) or low <= 0 at {_rows(bad_ohlc)}")

    if problems:
        raise DataValidationError(source, problems)
    return df


# ---------------------------------------------------------------------
# Training CSV (collector -> trainer)
# ---------------------------------------------------------------------
def validate_training_csv(df: pd.DataFrame, feature_order, allowed_symbols, source: str,
                          now: float | None = None) -> list[str]:
    """Validate the training CSV. Raises on any problem.

    Returns a list of non-fatal notes (e.g. rows not in chronological order -
    the trainer sorts by verified timestamp, so order alone is not fatal).
    """
    problems: list[str] = []
    notes: list[str] = []
    required = list(feature_order) + list(TRAINING_META_COLUMNS)
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        problems.append(f"missing required column(s) {missing_cols}")
        raise DataValidationError(source, problems)
    if len(df) == 0:
        raise DataValidationError(source, ["file has no rows"])

    # symbol identity
    sym = df["symbol"]
    blank = sym.isna() | (sym.astype(str).str.strip() == "")
    if blank.any():
        problems.append(f"column 'symbol': {int(blank.sum())} empty value(s) at {_rows(blank)}")
    allowed = {str(s) for s in allowed_symbols}
    unknown = ~blank & ~sym.astype(str).isin(allowed)
    if unknown.any():
        names = sorted(set(sym[unknown].astype(str)))
        problems.append(f"column 'symbol': {int(unknown.sum())} row(s) with symbol(s) not in config "
                        f"{names} at {_rows(unknown)}")

    # timestamps
    ts = _numeric(df, "timestamp", problems).to_numpy()
    finite = np.isfinite(ts)
    now = time.time() if now is None else now
    bad_range = finite & ((ts < MIN_PLAUSIBLE_TS) | (ts > now + MAX_FUTURE_SLACK))
    if bad_range.any():
        problems.append(f"column 'timestamp': {int(bad_range.sum())} value(s) outside "
                        f"2000-01-01 .. now+1d at {_rows(bad_range)}")
    key = pd.DataFrame({"symbol": sym.astype(str), "timestamp": ts})
    dup = key.duplicated(keep=False).to_numpy() & finite
    if dup.any():
        problems.append(f"duplicate (symbol, timestamp): {int(dup.sum())} row(s) at {_rows(dup)}")

    # chronological order (non-fatal: trainer sorts)
    for s, g in key[finite].groupby("symbol", sort=True):
        back = np.diff(g["timestamp"].to_numpy()) < 0
        if back.any():
            notes.append(f"symbol {s}: {int(back.sum())} row(s) out of chronological order "
                         f"(will be sorted by timestamp)")

    # labels: only TP-first (1) / SL-first (0); timeout / ambiguous must never appear
    out = _numeric(df, "outcome", problems)
    bad_out = out.notna() & ~out.isin(ALLOWED_OUTCOMES)
    if bad_out.any():
        vals = sorted(set(out[bad_out].tolist()))
        problems.append(f"column 'outcome': {int(bad_out.sum())} value(s) not in {{0, 1}} {vals[:10]} "
                        f"at {_rows(bad_out)}")

    problems.extend(non_finite_report(df, feature_order))
    if problems:
        raise DataValidationError(source, problems)
    return notes
