"""
collector.collect_training_data
===============================

Streams historical bars through ``StrategyEngine`` (SAME logic as live)
and saves valid setups + their outcomes to CSV.

Because we call the engine and feature_builder here, the training CSV
schema is *guaranteed* to match the live prediction schema.

MT5 mode (default): pulls bars from MetaTrader 5.
Synthetic mode: use ``--synthetic`` for a quick smoke run without MT5.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import tempfile
import time
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from strategy_engine import StrategyEngine, MarketData          # noqa: E402
from strategy_engine.feature_builder import FEATURE_ORDER       # noqa: E402
from strategy_engine.utils import load_config, pip_value_for     # noqa: E402
from strategy_engine.sessions import broker_to_utc              # noqa: E402
from strategy_engine.parity import (                           # noqa: E402
    check_windows, eligibility_reason, history_lengths,
)
from collector.validation import DataValidationError, validate_history_csv  # noqa: E402


log = logging.getLogger("collector")


# ---------------------------------------------------------------------
# Broker symbol resolution
# ---------------------------------------------------------------------
def _find_broker_symbol(base: str, config: dict, mt5) -> str | None:
    aliases = config["symbols"][base].get("aliases", [base])
    for a in aliases:
        try:
            info = mt5.symbol_info(a)
            if info is not None:
                return a
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------
# Closed-bar slicing (shared semantics with the live EA)
# ---------------------------------------------------------------------
TF_1H, TF_15M, TF_1M = 3600, 900, 60


def closed_slices(df_1h: pd.DataFrame, df_15m: pd.DataFrame, df_1m: pd.DataFrame,
                  decision_time: float, n_1h: int = 100, n_15m: int = 100, n_1m: int = 100):
    """Bars whose CLOSE (open time + timeframe) is <= ``decision_time``.

    Mirrors the live path: the EA sends ``CopyRates(..., start=1, 100)`` so
    the forming bar is never part of the request. The collector always passes
    the counts from ``config.history`` (Stage 1: 100/100/100, same as the EA);
    the defaults only mirror those values for direct callers.
    """
    return (
        df_1h[df_1h["time"] + TF_1H <= decision_time].tail(n_1h),
        df_15m[df_15m["time"] + TF_15M <= decision_time].tail(n_15m),
        df_1m[df_1m["time"] + TF_1M <= decision_time].tail(n_1m),
    )


def evaluate_at(engine: StrategyEngine, symbol: str, df_1h: pd.DataFrame, df_15m: pd.DataFrame,
                df_1m: pd.DataFrame, decision_time: float, config: dict):
    """Collector view of ONE decision moment (broker clock ``decision_time``).

    Returns ``(setup_or_None, reason, utc_time)``; ``reason == ""`` means the
    setup is eligible to become a training sample. Uses the same canonical
    windows and the same eligibility rule as the live server
    (``strategy_engine.parity``) - the parity tests call this directly.
    """
    utc_time = broker_to_utc(decision_time, config)          # sessions need true UTC
    n = history_lengths(config)
    s1h, s15, s1m = closed_slices(df_1h, df_15m, df_1m, decision_time, n["H1"], n["M15"], n["M1"])
    reason = check_windows({"H1": s1h, "M15": s15, "M1": s1m}, n, decision_time)
    if reason:
        return None, reason, utc_time
    md = MarketData(
        symbol=symbol,
        data_1h=s1h.to_dict("records"),
        data_15m=s15.to_dict("records"),
        data_1m=s1m.to_dict("records"),
        timestamp=utc_time,
    )
    setup = engine.analyze(md)
    return setup, eligibility_reason(setup), utc_time


# ---------------------------------------------------------------------
# Trade outcome simulator (for label generation)
# ---------------------------------------------------------------------
AMBIGUOUS = -2


def _simulate_outcome(df_future: pd.DataFrame, entry: float, sl: float, tp: float, direction: int,
                      half_spread: float = 0.0) -> int:
    """Return 1 (TP first), 0 (SL first), -1 (neither) or AMBIGUOUS.

    AMBIGUOUS = one 1m bar touched BOTH SL and TP; the intra-bar order is
    unknowable, so the sample is dropped instead of being counted as SL.
    ``half_spread`` (price units) shifts the path against the trade - the
    spread cost a real fill pays.
    """
    if df_future is None or len(df_future) == 0:
        return -1
    hs = abs(float(half_spread))
    lows = df_future["low"].to_numpy(dtype=float)
    highs = df_future["high"].to_numpy(dtype=float)
    for lo, hi in zip(lows, highs):
        if direction == 1:
            hit_sl, hit_tp = lo - hs <= sl, hi - hs >= tp
        else:
            hit_sl, hit_tp = hi + hs >= sl, lo + hs <= tp
        if hit_sl and hit_tp:
            return AMBIGUOUS
        if hit_sl:
            return 0
        if hit_tp:
            return 1
    return -1


def _half_spread_at(df_1m: pd.DataFrame, t: float, point: float, spread_price: float | None) -> float:
    """Half the spread (price units) at time ``t``.

    ``spread_price`` (fixed override, price units) wins; otherwise the MT5
    per-bar ``spread`` column (points) x ``point`` is used; otherwise 0.
    """
    if spread_price is not None:
        return spread_price / 2.0
    if point > 0 and "spread" in df_1m.columns:
        prev = df_1m[df_1m["time"] < t]
        if len(prev):
            return float(prev["spread"].iloc[-1]) * point / 2.0
    return 0.0


# ---------------------------------------------------------------------
# Historical stream (per symbol)
# ---------------------------------------------------------------------
def collect_for_symbol(
    engine: StrategyEngine,
    symbol: str,
    broker_symbol: str,
    df_1h: pd.DataFrame,
    df_15m: pd.DataFrame,
    df_1m: pd.DataFrame,
    config: dict,
    future_bars_1m: int = 480,
    stride: int = 2,
    point: float = 0.0,
    spread_price: float | None = None,
    clock_mode: str | None = None,
    *,
    stats: dict | None = None,
) -> list[dict]:
    """Walk the 15m bars, evaluate a setup at each bar via the engine,
    keep only ``setup.valid`` samples, and label with future outcome.

    ``stride`` evaluates every N-th 15m bar - neighbouring samples share
    almost the same forward window, so stride > 1 decorrelates labels.

    ``clock_mode`` overrides ``config.broker_clock.mode`` (synthetic data is
    generated in UTC -> "utc").

    ``stats`` (optional dict) is filled with counters for every decision
    moment, including the ones that do NOT become samples: timeout (neither
    SL nor TP inside the forward window) and ambiguous (SL and TP inside the
    same 1m bar). Those are counted and reported only - never labelled.
    """
    clock_cfg = config if clock_mode is None else {**config, "broker_clock": {
        **(config.get("broker_clock") or {}), "mode": clock_mode}}
    st = new_symbol_stats() if stats is None else stats
    for k, v in new_symbol_stats().items():
        st.setdefault(k, v)
    samples: list[dict] = []
    n_15m = len(df_15m)
    min_ctx = history_lengths(config)["M15"] - 1     # first index with a full canonical 15m window
    if n_15m < min_ctx + 10:
        log.info("%s: not enough 15m bars (%d)", symbol, n_15m)
        st["insufficient_history"] = True
        return samples

    df_1h = df_1h.copy(); df_1h["time"] = df_1h["time"].astype(float)
    df_15m = df_15m.copy(); df_15m["time"] = df_15m["time"].astype(float)
    df_1m = df_1m.copy(); df_1m["time"] = df_1m["time"].astype(float)

    tp_hits = sl_hits = ambiguous = 0
    scanned = 0

    for i in range(min_ctx, n_15m - future_bars_1m // 15, max(1, int(stride))):
        # Decision moment = CLOSE of 15m bar i. Only bars fully closed by then
        # are visible - exactly what the live EA sends (CopyRates start=1).
        cur_time = df_15m.iloc[i]["time"] + TF_15M
        utc_time = broker_to_utc(cur_time, clock_cfg)       # sessions need true UTC
        if engine.killzone_blocks(utc_time):
            st["killzone_skipped"] += 1
            continue                                         # engine would reject it anyway
        scanned += 1
        st["scanned"] += 1

        # Same canonical windows + eligibility rule as the live server
        try:
            setup, reason, _ = evaluate_at(engine, symbol, df_1h, df_15m, df_1m, cur_time, clock_cfg)
        except Exception as e:
            log.debug("engine error @ %s: %s", cur_time, e)
            st["engine_errors"] += 1
            continue
        if reason:
            key = str(reason).split(":", 1)[0].strip()[:80] or "unspecified"
            st["ineligible"][key] = st["ineligible"].get(key, 0) + 1
            continue
        st["eligible"] += 1

        entry = setup.entry
        direction = setup.direction
        sl_price = setup.stoploss.price
        tp_price = setup.takeprofit.price

        # Get future 1m data for outcome
        future_1m = df_1m[df_1m["time"] >= cur_time].head(future_bars_1m)
        if len(future_1m) < 60:
            st["short_future"] += 1
            continue

        hs = _half_spread_at(df_1m, cur_time, point, spread_price)
        outcome = _simulate_outcome(future_1m, entry, sl_price, tp_price, direction, half_spread=hs)
        if outcome == AMBIGUOUS:
            ambiguous += 1
            st["ambiguous"] += 1                             # counted only - no label invented
            continue
        if outcome == -1:
            st["timeout"] += 1                               # counted only - no label invented
            continue
        entry = entry + hs if direction == 1 else entry - hs   # fill price after spread

        feats = engine.build_features(setup)
        feats["outcome"] = outcome
        feats["symbol"] = symbol
        feats["timestamp"] = float(cur_time)
        feats["entry"] = float(entry)
        feats["sl_price"] = float(sl_price)
        feats["tp_price"] = float(tp_price)
        samples.append(feats)

        if outcome == 1:
            tp_hits += 1
            st["tp"] += 1
        else:
            sl_hits += 1
            st["sl"] += 1
        st["samples"] += 1

        if scanned % 500 == 0:
            log.info("  %s scanned=%d setups=%d TP=%d SL=%d", symbol, scanned, len(samples), tp_hits, sl_hits)

    wr = tp_hits / max(1, tp_hits + sl_hits) * 100
    log.info("%s: %d samples (TP=%d SL=%d WR=%.1f%%) | not labelled: timeout=%d ambiguous(same-bar SL+TP)=%d "
             "short_future=%d engine_errors=%d",
             symbol, len(samples), tp_hits, sl_hits, wr, st["timeout"], ambiguous,
             st["short_future"], st["engine_errors"])
    return samples


def new_symbol_stats() -> dict:
    """Empty per-symbol counter set used by ``collect_for_symbol``."""
    return {"scanned": 0, "killzone_skipped": 0, "engine_errors": 0, "ineligible": {},
            "eligible": 0, "short_future": 0, "timeout": 0, "ambiguous": 0,
            "tp": 0, "sl": 0, "samples": 0, "insufficient_history": False}


# ---------------------------------------------------------------------
# Synthetic bar generator (used for the smoke-training fallback model
# and for CI-style testing without MT5).
# ---------------------------------------------------------------------
def synthetic_ohlc(bars: int, tf_seconds: int, base_price: float = 2000.0, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = int((datetime.now(tz=timezone.utc) - timedelta(seconds=bars * tf_seconds)).timestamp())
    times = np.array([start + i * tf_seconds for i in range(bars)], dtype=float)
    # Random walk with occasional impulses
    steps = rng.normal(0, base_price * 0.0007, size=bars)
    impulse_idx = rng.choice(bars, size=max(1, bars // 60), replace=False)
    steps[impulse_idx] *= 6.0
    closes = base_price + np.cumsum(steps)
    opens = np.concatenate([[base_price], closes[:-1]])
    high_noise = np.abs(rng.normal(0, base_price * 0.0004, size=bars))
    low_noise = np.abs(rng.normal(0, base_price * 0.0004, size=bars))
    highs = np.maximum(opens, closes) + high_noise
    lows = np.minimum(opens, closes) - low_noise
    df = pd.DataFrame({
        "time": times, "open": opens, "high": highs, "low": lows, "close": closes,
        "tick_volume": rng.integers(50, 500, size=bars),
    })
    return df


def _resample_to_15m(df_1m: pd.DataFrame) -> pd.DataFrame:
    if df_1m.empty:
        return df_1m
    d = df_1m.copy()
    d["dt"] = pd.to_datetime(d["time"], unit="s")
    d = d.set_index("dt")
    o = d["open"].resample("15min").first()
    h = d["high"].resample("15min").max()
    l = d["low"].resample("15min").min()
    c = d["close"].resample("15min").last()
    v = d["tick_volume"].resample("15min").sum()
    out = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "tick_volume": v}).dropna()
    # unit-agnostic (pandas 2.x may give datetime64[us] -> old code broke)
    out["time"] = (out.index - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
    return out.reset_index(drop=True)[["time", "open", "high", "low", "close", "tick_volume"]]


def _resample_to_1h(df_1m: pd.DataFrame) -> pd.DataFrame:
    if df_1m.empty:
        return df_1m
    d = df_1m.copy()
    d["dt"] = pd.to_datetime(d["time"], unit="s")
    d = d.set_index("dt")
    o = d["open"].resample("1h").first()
    h = d["high"].resample("1h").max()
    l = d["low"].resample("1h").min()
    c = d["close"].resample("1h").last()
    v = d["tick_volume"].resample("1h").sum()
    out = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "tick_volume": v}).dropna()
    # unit-agnostic (pandas 2.x may give datetime64[us] -> old code broke)
    out["time"] = (out.index - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
    return out.reset_index(drop=True)[["time", "open", "high", "low", "close", "tick_volume"]]


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def _configure_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")


# ---------------------------------------------------------------------
# Output protection
# ---------------------------------------------------------------------
class OutputPathError(Exception):
    """The requested output path is refused (missing, protected or would overwrite)."""


def protected_training_csv(config: dict) -> Path:
    """The repo's checked-in training CSV - never written by the collector."""
    return (_ROOT / config["paths"]["training_dir"] / config["paths"]["training_csv"]).resolve()


def resolve_output_path(out: str | os.PathLike | None, overwrite: bool, config: dict) -> Path:
    """Validate ``--out`` BEFORE any collection work starts.

    * ``--out`` is mandatory (no implicit default path);
    * the protected ``data/training/training_data.csv`` is refused even with ``--overwrite``;
    * an existing file is refused unless ``--overwrite`` is given;
    * a directory is refused.
    """
    if out is None or str(out).strip() == "":
        raise OutputPathError("--out is required: pass an explicit output CSV path "
                              "(e.g. --out data/training/run_YYYYMMDD.csv)")
    path = Path(out).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    resolved = path.resolve()
    if resolved == protected_training_csv(config):
        raise OutputPathError(f"refusing to write the protected training CSV {resolved}; "
                              f"choose a different --out path (--overwrite does not apply to this file)")
    if resolved.exists() and resolved.is_dir():
        raise OutputPathError(f"--out points to a directory: {resolved}")
    if resolved.exists() and not overwrite:
        raise OutputPathError(f"output file already exists: {resolved}; "
                              f"pass --overwrite to replace it or choose a new path")
    stats_path = stats_path_for(resolved)
    if stats_path.exists() and not overwrite:
        raise OutputPathError(f"stats file already exists: {stats_path}; "
                              f"pass --overwrite to replace it or choose a new path")
    return resolved


def stats_path_for(out_path: Path) -> Path:
    return out_path.with_name(out_path.name + ".stats.json")


def _atomic_write_text(path: Path, writer) -> None:
    """Write via a temp file in the same directory, then ``os.replace``.

    A crash mid-write never leaves a truncated file at ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            writer(fh)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_outputs(df: pd.DataFrame, out_path: Path, stats: dict, config: dict) -> None:
    """Atomically write the training CSV and its ``.stats.json`` sidecar."""
    if out_path.resolve() == protected_training_csv(config):
        raise OutputPathError(f"refusing to write the protected training CSV {out_path}")
    _atomic_write_text(out_path, lambda fh: df.to_csv(fh, index=False))
    _atomic_write_text(stats_path_for(out_path),
                       lambda fh: json.dump(stats, fh, indent=2, sort_keys=True, default=str))


def summarize_stats(per_symbol: dict) -> dict:
    keys = ("scanned", "killzone_skipped", "engine_errors", "eligible", "short_future",
            "timeout", "ambiguous", "tp", "sl", "samples")
    totals = {k: sum(int(s.get(k, 0)) for s in per_symbol.values()) for k in keys}
    return {"per_symbol": per_symbol, "totals": totals,
            "note": "timeout and ambiguous decision moments are counted only; they are not labelled "
                    "and are not in the training CSV"}


def load_history_csv(path: Path, symbol: str, timeframe_seconds: int) -> pd.DataFrame:
    """Read + validate one history CSV (raises ``DataValidationError``)."""
    try:
        df = pd.read_csv(path)
    except Exception as e:  # unreadable / empty file
        raise DataValidationError(str(path), [f"cannot read CSV: {e}"]) from e
    file_symbol = path.stem.rsplit("_", 1)[0]
    return validate_history_csv(df, file_symbol, timeframe_seconds, str(path), expected_symbol=symbol)


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="*", default=None, help="Override symbol list")
    parser.add_argument("--years", type=int, default=2)
    parser.add_argument("--synthetic", action="store_true",
                        help="Skip MT5, generate synthetic bars (dev/CI/smoke tests)")
    parser.add_argument("--from-csv", default=None, metavar="FOLDER",
                        help="Read history CSVs (from history_dump.mq5) instead of using MT5 Python bindings")
    parser.add_argument("--out", default=None,
                        help="Output CSV path (REQUIRED). The protected data/training/training_data.csv "
                             "is always refused. A <out>.stats.json sidecar is written next to it.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing an existing --out file (never the protected training CSV)")
    parser.add_argument("--synthetic-days", type=int, default=120,
                        help="Days of synthetic 1m data per symbol (strict entry filters need ~90+ for a fallback model)")
    parser.add_argument("--stride", type=int, default=2,
                        help="Evaluate every N-th 15m bar (decorrelates overlapping forward windows)")
    parser.add_argument("--spread-pips", type=float, default=None,
                        help="Fixed spread in pips for label cost (default: MT5 per-bar spread; 0 in CSV/synthetic mode)")
    args = parser.parse_args(argv)

    def spread_for(sym: str) -> float | None:
        return None if args.spread_pips is None else args.spread_pips * pip_value_for(sym, config)

    config = load_config()

    # Output protection is checked BEFORE any (slow) collection work.
    try:
        out_path = resolve_output_path(args.out, args.overwrite, config)
    except OutputPathError as e:
        log.error("Output refused: %s", e)
        return 2

    engine = StrategyEngine(config)
    symbols = args.symbols or list(config["symbols"].keys())
    unknown = [s for s in symbols if s not in config["symbols"]]
    if unknown:
        log.error("Unknown symbol(s) %s - not in config.symbols %s", unknown, list(config["symbols"]))
        return 2

    all_samples: list[dict] = []
    per_symbol: dict[str, dict] = {}

    if args.synthetic:
        log.info("=== SYNTHETIC MODE (dev/smoke) ===")
        for sym in symbols:
            base_price = {"XAUUSD": 2000, "NAS100": 17000, "US30": 38000,
                          "EURUSD": 1.08, "GBPUSD": 1.27, "USDJPY": 150, "AUDUSD": 0.65}.get(sym, 1.0)
            df_1m = synthetic_ohlc(bars=int(60 * 24 * args.synthetic_days), tf_seconds=60,
                                   base_price=base_price, seed=zlib.crc32(sym.encode()) & 0xFFFF)
            df_15m = _resample_to_15m(df_1m)
            df_1h = _resample_to_1h(df_1m)
            st = per_symbol.setdefault(sym, new_symbol_stats())
            samples = collect_for_symbol(engine, sym, sym, df_1h, df_15m, df_1m, config,
                                         future_bars_1m=240, stride=args.stride,
                                         spread_price=spread_for(sym), clock_mode="utc", stats=st)
            all_samples.extend(samples)
    elif args.from_csv:
        log.info("=== CSV MODE - reading from %s ===", args.from_csv)
        csv_dir = Path(args.from_csv)
        if not csv_dir.is_dir():
            log.error("CSV folder not found: %s", csv_dir)
            return 2
        # Load + validate EVERY requested symbol first: a bad or missing file
        # stops the run before any samples are produced (fail closed).
        loaded: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
        failures: list[str] = []
        for sym in symbols:
            files = {tf: csv_dir / f"{sym}_{tf}.csv" for tf in ("H1", "M15", "M1")}
            missing = [p.name for p in files.values() if not p.exists()]
            if missing:
                failures.append(f"{sym}: missing {missing} in {csv_dir} "
                                f"(use --symbols to restrict the run to symbols you have)")
                continue
            try:
                df_1h = load_history_csv(files["H1"], sym, TF_1H)
                df_15m = load_history_csv(files["M15"], sym, TF_15M)
                df_1m = load_history_csv(files["M1"], sym, TF_1M)
            except DataValidationError as e:
                failures.append(str(e))
                continue
            loaded[sym] = (df_1h, df_15m, df_1m)
        if failures:
            log.error("History CSV validation failed - nothing collected:\n%s", "\n".join(failures))
            return 2
        for sym, (df_1h, df_15m, df_1m) in loaded.items():
            log.info("=== %s ===", sym)
            log.info("  loaded: 1h=%d  15m=%d  1m=%d", len(df_1h), len(df_15m), len(df_1m))
            st = per_symbol.setdefault(sym, new_symbol_stats())
            samples = collect_for_symbol(engine, sym, sym, df_1h, df_15m, df_1m, config,
                                         stride=args.stride, spread_price=spread_for(sym), stats=st)
            all_samples.extend(samples)
    else:
        try:
            import MetaTrader5 as mt5   # type: ignore
        except ImportError:
            log.error("MetaTrader5 package not available. Use --synthetic for dev runs.")
            return 2

        if not mt5.initialize():
            log.error("Failed to initialise MT5 - is the terminal running?")
            return 2
        log.info("MT5 version: %s", mt5.version())

        end = datetime.now()
        start = end - timedelta(days=365 * args.years)

        try:
            for sym in symbols:
                broker = _find_broker_symbol(sym, config, mt5)
                if broker is None:
                    log.error("%s: broker symbol not found (aliases %s)", sym,
                              config["symbols"][sym].get("aliases", [sym]))
                    return 2
                log.info("=== %s (%s) ===", sym, broker)
                frames = {}
                for tf_name, tf_const, tf_sec in (("H1", mt5.TIMEFRAME_H1, TF_1H),
                                                  ("M15", mt5.TIMEFRAME_M15, TF_15M),
                                                  ("M1", mt5.TIMEFRAME_M1, TF_1M)):
                    rates = mt5.copy_rates_range(broker, tf_const, start, end)
                    if rates is None or not len(rates):
                        log.error("%s: no %s bars from MT5", sym, tf_name)
                        return 2
                    try:
                        frames[tf_name] = validate_history_csv(pd.DataFrame(rates), sym, tf_sec,
                                                               f"MT5 {broker} {tf_name}", expected_symbol=sym)
                    except DataValidationError as e:
                        log.error("MT5 history validation failed - nothing written:\n%s", e)
                        return 2
                info = mt5.symbol_info(broker)
                st = per_symbol.setdefault(sym, new_symbol_stats())
                samples = collect_for_symbol(engine, sym, broker, frames["H1"], frames["M15"], frames["M1"],
                                             config, stride=args.stride,
                                             point=float(getattr(info, "point", 0.0) or 0.0),
                                             spread_price=spread_for(sym), stats=st)
                all_samples.extend(samples)
        finally:
            mt5.shutdown()

    stats = summarize_stats(per_symbol)
    t = stats["totals"]
    log.info("Decision moments: scanned=%d eligible=%d -> labelled=%d (TP=%d SL=%d); "
             "NOT labelled: timeout=%d ambiguous=%d short_future=%d engine_errors=%d",
             t["scanned"], t["eligible"], t["samples"], t["tp"], t["sl"],
             t["timeout"], t["ambiguous"], t["short_future"], t["engine_errors"])

    if not all_samples:
        log.error("No training samples produced - nothing written to %s", out_path)
        return 1

    df = pd.DataFrame(all_samples)
    # Ensure column order: features first (canonical), then metadata columns
    metadata_cols = [c for c in df.columns if c not in FEATURE_ORDER]
    df = df[list(FEATURE_ORDER) + [c for c in metadata_cols if c != "outcome"] + ["outcome"]]
    stats["out"] = str(out_path)
    stats["rows_written"] = int(len(df))
    write_outputs(df, out_path, stats, config)
    log.info("Saved %d samples -> %s (stats -> %s)", len(df), out_path, stats_path_for(out_path))
    if "outcome" in df.columns and len(df):
        log.info("Overall win rate: %.1f%%", df["outcome"].mean() * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
