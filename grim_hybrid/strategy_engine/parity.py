"""
strategy_engine.parity
======================

Single source of truth for WHAT DATA the engine is allowed to see and
WHEN a setup is eligible to be scored by a model.

Both the training collector and the live server call these helpers, so the
two paths cannot drift apart:

* ``history_lengths``  - canonical number of CLOSED bars per timeframe
                         (config ``history``; the EA sends exactly these).
* ``check_window``     - the window is complete, ordered, closed and current.
* ``eligibility_reason`` - the setup passed the engine gate AND has a usable
                         SL/TP (the collector always required this; the live
                         server now requires it too).

No trading rule lives here. ICT rules, entry filters, SL/TP selection and
risk limits stay in their own modules and are not changed by this file.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

TF_SECONDS: dict[str, int] = {"H1": 3600, "M15": 900, "M1": 60}

# Request keys used by the EA payload, per timeframe
REQUEST_KEYS: dict[str, str] = {"H1": "data_1h", "M15": "data_15m", "M1": "data_1m"}


def history_lengths(config: Mapping) -> dict[str, int]:
    """Canonical closed-bar counts per timeframe from ``config.history``.

    Fails loudly if the block is missing: a silent default here is exactly
    the train/live drift this module exists to prevent.
    """
    h = config.get("history")
    if not h:
        raise KeyError("config.history (bars_h1 / bars_m15 / bars_m1) is required")
    out = {"H1": int(h["bars_h1"]), "M15": int(h["bars_m15"]), "M1": int(h["bars_m1"])}
    for tf, n in out.items():
        if n <= 0:
            raise ValueError(f"config.history bars for {tf} must be > 0 (got {n})")
    return out


def check_window(df: pd.DataFrame, tf: str, n_required: int, decision_ts: float) -> str:
    """Return "" if ``df`` is a valid canonical window, else a HOLD/skip reason.

    A valid window, judged in BROKER clock (the clock the bars are stamped in):
      * has exactly ``n_required`` bars,
      * strictly increasing open times (sorted, no duplicates),
      * every bar is CLOSED at ``decision_ts`` (open + tf <= decision_ts),
      * the last bar is the most recently closed bar of that timeframe
        (no missing/stale tail - e.g. the EA dropping a closed bar because
        the new bar has not received a tick yet).
    """
    tf_s = TF_SECONDS[tf]
    n = len(df)
    if n != n_required:
        return f"Incomplete {tf} history: {n} bars, need {n_required}"
    t = df["time"].to_numpy(dtype=float)
    if not np.all(np.isfinite(t)):
        return f"Bad {tf} history: non-finite bar time"
    if n > 1 and not np.all(np.diff(t) > 0):
        return f"Bad {tf} history: bar times not strictly increasing (unsorted or duplicate)"
    if t[-1] + tf_s > decision_ts:
        return f"Bad {tf} history: last bar not closed at decision time"
    expected_last_close = np.floor(decision_ts / tf_s) * tf_s
    if t[-1] + tf_s != expected_last_close:
        return (f"Stale {tf} history: last closed bar ends {int(expected_last_close - (t[-1] + tf_s))}s "
                f"before the latest {tf} close")
    return ""


def check_windows(frames: Mapping[str, pd.DataFrame], lengths: Mapping[str, int], decision_ts: float) -> str:
    """``check_window`` over H1, M15, M1 in that order; first failure wins."""
    for tf in ("H1", "M15", "M1"):
        reason = check_window(frames[tf], tf, lengths[tf], decision_ts)
        if reason:
            return reason
    return ""


def eligibility_reason(setup) -> str:
    """"" if a model may score this setup, else the reason it may not.

    Identical rule for training samples and live decisions:
    engine-valid AND positive SL distance AND positive TP distance.
    """
    if setup is None:
        return "No setup"
    if not setup.valid:
        return setup.hold_reason or "No valid setup"
    sl, tp = setup.stoploss, setup.takeprofit
    if sl is None or not np.isfinite(sl.distance) or sl.distance <= 0 or sl.price <= 0:
        return "Invalid stop-loss for a valid setup"
    if tp is None or not np.isfinite(tp.distance) or tp.distance <= 0 or tp.price <= 0:
        return "Invalid take-profit for a valid setup"
    return ""
