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
import logging
import math
import random
import sys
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
) -> list[dict]:
    """Walk the 15m bars, evaluate a setup at each bar via the engine,
    keep only ``setup.valid`` samples, and label with future outcome.

    ``stride`` evaluates every N-th 15m bar - neighbouring samples share
    almost the same forward window, so stride > 1 decorrelates labels.

    ``clock_mode`` overrides ``config.broker_clock.mode`` (synthetic data is
    generated in UTC -> "utc").
    """
    clock_cfg = config if clock_mode is None else {**config, "broker_clock": {
        **(config.get("broker_clock") or {}), "mode": clock_mode}}
    samples: list[dict] = []
    n_15m = len(df_15m)
    min_ctx = history_lengths(config)["M15"] - 1     # first index with a full canonical 15m window
    if n_15m < min_ctx + 10:
        log.info("%s: not enough 15m bars (%d)", symbol, n_15m)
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
            continue                                         # engine would reject it anyway
        scanned += 1

        # Same canonical windows + eligibility rule as the live server
        try:
            setup, reason, _ = evaluate_at(engine, symbol, df_1h, df_15m, df_1m, cur_time, clock_cfg)
        except Exception as e:
            log.debug("engine error @ %s: %s", cur_time, e)
            continue
        if reason:
            continue

        entry = setup.entry
        direction = setup.direction
        sl_price = setup.stoploss.price
        tp_price = setup.takeprofit.price

        # Get future 1m data for outcome
        future_1m = df_1m[df_1m["time"] >= cur_time].head(future_bars_1m)
        if len(future_1m) < 60:
            continue

        hs = _half_spread_at(df_1m, cur_time, point, spread_price)
        outcome = _simulate_outcome(future_1m, entry, sl_price, tp_price, direction, half_spread=hs)
        if outcome == AMBIGUOUS:
            ambiguous += 1
            continue
        if outcome == -1:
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
        else:
            sl_hits += 1

        if scanned % 500 == 0:
            log.info("  %s scanned=%d setups=%d TP=%d SL=%d", symbol, scanned, len(samples), tp_hits, sl_hits)

    wr = tp_hits / max(1, tp_hits + sl_hits) * 100
    log.info("%s: %d samples (TP=%d SL=%d WR=%.1f%%, skipped same-bar SL+TP=%d)",
             symbol, len(samples), tp_hits, sl_hits, wr, ambiguous)
    return samples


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


def main():
    _configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="*", default=None, help="Override symbol list")
    parser.add_argument("--years", type=int, default=2)
    parser.add_argument("--synthetic", action="store_true",
                        help="Skip MT5, generate synthetic bars (dev/CI/smoke tests)")
    parser.add_argument("--from-csv", default=None, metavar="FOLDER",
                        help="Read history CSVs (from history_dump.mq5) instead of using MT5 Python bindings")
    parser.add_argument("--out", default=None, help="Output CSV path")
    parser.add_argument("--synthetic-days", type=int, default=120,
                        help="Days of synthetic 1m data per symbol (strict entry filters need ~90+ for a fallback model)")
    parser.add_argument("--stride", type=int, default=2,
                        help="Evaluate every N-th 15m bar (decorrelates overlapping forward windows)")
    parser.add_argument("--spread-pips", type=float, default=None,
                        help="Fixed spread in pips for label cost (default: MT5 per-bar spread; 0 in CSV/synthetic mode)")
    args = parser.parse_args()

    def spread_for(sym: str) -> float | None:
        return None if args.spread_pips is None else args.spread_pips * pip_value_for(sym, config)

    config = load_config()
    engine = StrategyEngine(config)

    symbols = args.symbols or list(config["symbols"].keys())
    out_path = Path(args.out) if args.out else _ROOT / config["paths"]["training_dir"] / config["paths"]["training_csv"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_samples: list[dict] = []

    if args.synthetic:
        log.info("=== SYNTHETIC MODE (dev/smoke) ===")
        for sym in symbols:
            base_price = {"XAUUSD": 2000, "NAS100": 17000, "US30": 38000,
                          "EURUSD": 1.08, "GBPUSD": 1.27, "USDJPY": 150, "AUDUSD": 0.65}.get(sym, 1.0)
            df_1m = synthetic_ohlc(bars=int(60 * 24 * args.synthetic_days), tf_seconds=60,
                                   base_price=base_price, seed=zlib.crc32(sym.encode()) & 0xFFFF)
            df_15m = _resample_to_15m(df_1m)
            df_1h = _resample_to_1h(df_1m)
            samples = collect_for_symbol(engine, sym, sym, df_1h, df_15m, df_1m, config,
                                         future_bars_1m=240, stride=args.stride,
                                         spread_price=spread_for(sym), clock_mode="utc")
            all_samples.extend(samples)
    elif args.from_csv:
        log.info("=== CSV MODE - reading from %s ===", args.from_csv)
        csv_dir = Path(args.from_csv)
        if not csv_dir.exists():
            log.error("CSV folder not found: %s", csv_dir)
            return
        for sym in symbols:
            f1h  = csv_dir / f"{sym}_H1.csv"
            f15m = csv_dir / f"{sym}_M15.csv"
            f1m  = csv_dir / f"{sym}_M1.csv"
            missing = [p.name for p in (f1h, f15m, f1m) if not p.exists()]
            if missing:
                log.warning("%s: missing %s in %s", sym, missing, csv_dir)
                continue
            log.info("=== %s ===", sym)
            df_1h  = pd.read_csv(f1h)
            df_15m = pd.read_csv(f15m)
            df_1m  = pd.read_csv(f1m)
            log.info("  loaded: 1h=%d  15m=%d  1m=%d", len(df_1h), len(df_15m), len(df_1m))
            samples = collect_for_symbol(engine, sym, sym, df_1h, df_15m, df_1m, config,
                                         stride=args.stride, spread_price=spread_for(sym))
            all_samples.extend(samples)
    else:
        try:
            import MetaTrader5 as mt5   # type: ignore
        except ImportError:
            log.error("MetaTrader5 package not available. Use --synthetic for dev runs.")
            return

        if not mt5.initialize():
            log.error("Failed to initialise MT5 - is the terminal running?")
            return
        log.info("MT5 version: %s", mt5.version())

        end = datetime.now()
        start = end - timedelta(days=365 * args.years)

        for sym in symbols:
            broker = _find_broker_symbol(sym, config, mt5)
            if broker is None:
                log.warning("%s: broker symbol not found, skipping", sym)
                continue
            log.info("=== %s (%s) ===", sym, broker)
            rates_1h = mt5.copy_rates_range(broker, mt5.TIMEFRAME_H1, start, end)
            rates_15m = mt5.copy_rates_range(broker, mt5.TIMEFRAME_M15, start, end)
            rates_1m = mt5.copy_rates_range(broker, mt5.TIMEFRAME_M1, start, end)
            if not len(rates_1h) or not len(rates_15m) or not len(rates_1m):
                log.warning("%s: no bars from MT5", sym)
                continue
            df_1h = pd.DataFrame(rates_1h); df_15m = pd.DataFrame(rates_15m); df_1m = pd.DataFrame(rates_1m)
            info = mt5.symbol_info(broker)
            samples = collect_for_symbol(engine, sym, broker, df_1h, df_15m, df_1m, config,
                                         stride=args.stride, point=float(getattr(info, "point", 0.0) or 0.0),
                                         spread_price=spread_for(sym))
            all_samples.extend(samples)

        mt5.shutdown()

    if not all_samples:
        log.warning("No training samples produced")
        return

    df = pd.DataFrame(all_samples)
    # Ensure column order: features first (canonical), then metadata columns
    metadata_cols = [c for c in df.columns if c not in FEATURE_ORDER]
    df = df[list(FEATURE_ORDER) + [c for c in metadata_cols if c != "outcome"] + ["outcome"]]
    df.to_csv(out_path, index=False)
    log.info("Saved %d samples -> %s", len(df), out_path)
    if "outcome" in df.columns and len(df):
        log.info("Overall win rate: %.1f%%", df["outcome"].mean() * 100)


if __name__ == "__main__":
    main()
