"""
Stage 1 - train/live parity.

SCOPE OF EVIDENCE - read before citing these results:
  These tests prove CODE-PATH parity on SYNTHETIC data only: given the same
  bars, the collector and the live server compute the same gate outcome and
  the same feature vector. The data is a seeded random walk, not market data,
  and the "EA" is a Python emulator of the MQL5 request code, not the compiled
  EA running in MT5. They say nothing about real-market correctness, real
  broker feeds (gaps, tick timing, DST clock offsets), the profitability of
  any setup, or the quality of any model. Do not describe them as such.

The SAME broker-clock history is fed to
  * the collector:   collector.collect_training_data.evaluate_at(...)
  * the live server: Orchestrator.prepare_setup(<EA request>)
where the EA request is built by an emulator of GrimHybridEA_ZMQ.mq5:
  - CopyRates(sym, tf, start=1, count=100): drops index 0 (the bar that
    contains TimeCurrent, or the newest existing bar if that minute/hour has
    no bar yet), sends the 100 bars before it, oldest first;
  - prices written with DoubleToString(x, 5), times/volumes as integers;
  - timestamp = TimeCurrent() (broker clock), gmt_offset = TimeCurrent()-TimeGMT().

Tolerance policy (documented): EXACT equality for every feature and every
gate field. Justification: both paths run identical code on identical
numbers. MT5 prices sit on the symbol's tick grid (<= 5 decimals for every
symbol in config), so the EA's 5-decimal text is lossless and JSON parsing
returns the same doubles; the test data is generated on that grid. If a
symbol with > 5 digits is ever added, the EA formatting becomes lossy and
this test will report it (it is not hidden by a tolerance).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from collector.collect_training_data import evaluate_at, TF_15M
from strategy_engine.feature_builder import FEATURE_ORDER
from strategy_engine.parity import history_lengths
from strategy_engine.sessions import broker_offset_seconds, broker_to_utc

ROOT = Path(__file__).resolve().parents[1]

# Monday 2024-01-08 00:00 broker clock (ny_plus_7 broker, stamps are broker wall time)
EPOCH = 1_704_672_000


# ---------------------------------------------------------------- data
def _broker_history(days: int, seed: int, base: float, digits: int) -> dict:
    """1m random walk on the tick grid + exact 15m/1h aggregation, broker clock."""
    rng = np.random.default_rng(seed)
    n = 1440 * days
    t = EPOCH + np.arange(n) * 60
    steps = rng.normal(0, base * 0.0007, n)
    steps[rng.choice(n, n // 60, replace=False)] *= 6.0
    close = base + np.cumsum(steps)
    open_ = np.r_[base, close[:-1]]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, base * 0.0004, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, base * 0.0004, n))
    m1 = pd.DataFrame({"time": t.astype(float), "open": open_, "high": high, "low": low,
                       "close": close, "tick_volume": rng.integers(50, 500, n)})
    for c in ("open", "high", "low", "close"):
        m1[c] = m1[c].round(digits)              # tick grid
    m1["high"] = m1[["open", "high", "close"]].max(axis=1)
    m1["low"] = m1[["open", "low", "close"]].min(axis=1)

    def agg(sec: int) -> pd.DataFrame:
        g = (m1["time"] // sec) * sec
        out = m1.groupby(g).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                close=("close", "last"), tick_volume=("tick_volume", "sum"))
        out = out.reset_index().rename(columns={"time": "time"})
        out["time"] = out["time"].astype(float)
        return out[["time", "open", "high", "low", "close", "tick_volume"]]

    return {"H1": agg(3600), "M15": agg(900), "M1": m1, "digits": digits}


# ---------------------------------------------------------------- EA emulator
def _ea_ohlc_json(df: pd.DataFrame, broker_now: float, count: int) -> str:
    existing = df[df["time"] <= broker_now]          # bars MT5 knows about at TimeCurrent
    closed = existing.iloc[:-1]                      # start=1: drop index 0 (newest)
    rows = closed.tail(count)
    parts = []
    for r in rows.itertuples(index=False):
        parts.append('{"time":%d,"open":%.5f,"high":%.5f,"low":%.5f,"close":%.5f,"tick_volume":%d}'
                     % (int(r.time), r.open, r.high, r.low, r.close, int(r.tick_volume)))
    return "[" + ",".join(parts) + "]"


def ea_request(symbol: str, hist: dict, broker_now: float, gmt_offset: int, count: int = 100) -> dict:
    """Byte-level emulation of BuildRequestJSON() + the server's json.loads."""
    wire = ('{"type":"PRICE_DATA_MTF","request_id":1,"symbol":"%s","timestamp":%d,"gmt_offset":%d,'
            '"spread":20,"data_1h":%s,"data_15m":%s,"data_1m":%s}'
            % (symbol, int(broker_now), int(gmt_offset),
               _ea_ohlc_json(hist["H1"], broker_now, count),
               _ea_ohlc_json(hist["M15"], broker_now, count),
               _ea_ohlc_json(hist["M1"], broker_now, count)))
    return json.loads(wire)


# ---------------------------------------------------------------- comparison
GATE_FIELDS = ("valid", "hold_reason", "filter_failed", "direction", "trigger", "in_killzone",
               "poi_kind", "poi_top", "poi_bottom", "poi_tapped", "ltf_confirmed",
               "ltf_reversal_strength", "entry", "timestamp", "volume_ratio")


def _gate_view(setup) -> dict:
    d = {f: getattr(setup, f) for f in GATE_FIELDS}
    d["session"] = setup.session.name if setup.session else None
    d["score_overall"] = setup.score.overall if setup.score else None
    d["grade"] = setup.score.grade if setup.score else None
    for side, obj in (("sl", setup.stoploss), ("tp", setup.takeprofit)):
        d[f"{side}_kind"] = getattr(obj, "kind", None)
        d[f"{side}_price"] = getattr(obj, "price", None)
        d[f"{side}_distance"] = getattr(obj, "distance", None)
    d["tp_rr"] = getattr(setup.takeprofit, "rr", None)
    return d


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b                                     # EXACT (see module docstring)


def compare_decision(engine, orch, config, symbol, hist, decision_t, delay_s=0, offset=None):
    """Return (mismatch_list, info) for one decision moment."""
    off = int(broker_offset_seconds(decision_t, config)) if offset is None else offset
    c_setup, c_reason, _ = evaluate_at(engine, symbol, hist["H1"], hist["M15"], hist["M1"],
                                       decision_t, config)
    l_setup, l_feats, l_reason = orch.prepare_setup(ea_request(symbol, hist, decision_t + delay_s, off))
    mism = []
    if c_reason != l_reason:
        mism.append(("eligibility_reason", c_reason, l_reason))
    c_reached, l_reached = c_setup is not None, l_setup.session is not None
    if not (c_reached and l_reached):
        # a window check failed on at least one side -> nothing more to compare
        if c_reached != l_reached:
            mism.append(("reached_engine", c_reached, l_reached))
        return mism, {"eligible": False, "reason": c_reason}
    cg, lg = _gate_view(c_setup), _gate_view(l_setup)
    mism += [(f"gate.{k}", cg[k], lg[k]) for k in cg if not _same(cg[k], lg[k])]
    cf, lf = engine.build_features(c_setup), engine.build_features(l_setup)
    if list(cf) != list(lf) or list(cf) != list(FEATURE_ORDER):
        mism.append(("feature_schema", list(cf), list(lf)))
    mism += [(f"feature.{k}", cf[k], lf[k]) for k in FEATURE_ORDER if not _same(cf[k], lf[k])]
    if l_feats is not None:                           # server's own vector == recomputed one
        mism += [(f"server_vector.{k}", lf[k], l_feats[k]) for k in FEATURE_ORDER
                 if not _same(lf[k], l_feats[k])]
    return mism, {"eligible": c_reason == "", "reason": c_reason}


def _decision_times(hist: dict, config, first_day: int, days: int, killzone_only: bool, engine=None):
    m15 = hist["M15"]
    t = m15["time"].to_numpy() + TF_15M
    lo, hi = EPOCH + first_day * 86400, EPOCH + (first_day + days) * 86400
    out = [float(x) for x in t if lo <= x < hi]
    if killzone_only:
        out = [x for x in out if not engine.killzone_blocks(broker_to_utc(x, config))]
    return out


@pytest.fixture(scope="module")
def orch(config, tmp_path_factory):
    from server.silver_bullet_server import Orchestrator
    return Orchestrator(config, logs_dir=tmp_path_factory.mktemp("logs"))


@pytest.fixture(scope="module")
def histories():
    # 11 days from Mon 2024-01-08; the 3-day sweep below is Mon-Wed 15-17 Jan
    return {"XAUUSD": _broker_history(11, seed=11, base=2000.0, digits=2),
            "EURUSD": _broker_history(11, seed=12, base=1.08, digits=5)}


@pytest.fixture(scope="module")
def long_xau():
    return _broker_history(36, seed=21, base=2000.0, digits=2)


# ---------------------------------------------------------------- tests
def test_canonical_lengths_match_ea_and_collector(config):
    n = history_lengths(config)
    assert n == {"H1": 100, "M15": 100, "M1": 100}
    src = (ROOT / "mt5" / "GrimHybridEA_ZMQ.mq5").read_text()
    for tf, key in (("H1", "PERIOD_H1"), ("M15", "PERIOD_M15"), ("M1", "PERIOD_M1")):
        m = re.search(rf"GetOHLCArray\({key},\s*(\d+)\)", src)
        assert m and int(m.group(1)) == n[tf], f"EA sends {m and m.group(1)} {tf} bars, config says {n[tf]}"
    import inspect
    from collector.collect_training_data import closed_slices
    d = inspect.signature(closed_slices).parameters
    assert (d["n_1h"].default, d["n_15m"].default, d["n_1m"].default) == (n["H1"], n["M15"], n["M1"])


@pytest.mark.parametrize("symbol", ["XAUUSD", "EURUSD"])
@pytest.mark.parametrize("delay_s", [0, 20, 59])
def test_every_decision_matches(symbol, delay_s, engine, orch, config, histories):
    """Every 15m close over 3 days (Mon-Wed) after warm-up: identical
    eligibility, gate fields and all 73 features. delay_s = seconds between the
    bar close and the EA's TimeCurrent() (20 = next timer tick, 59 = last
    second of the same minute); the closed bars are the same in all cases."""
    hist = histories[symbol]
    times = _decision_times(hist, config, first_day=7, days=3, killzone_only=False)
    assert len(times) == 3 * 96
    report = []
    for t in times:
        mism, _ = compare_decision(engine, orch, config, symbol, hist, t, delay_s=delay_s)
        report += [(int(t),) + m for m in mism]
    assert not report, f"{len(report)} mismatches, first 20: {report[:20]}"


def test_eligible_setups_match(engine, orch, config, long_xau):
    """Killzone decisions over 30 days: the gate must agree on every one and
    the eligible ones (the only ones a model ever scores) must be identical."""
    times = _decision_times(long_xau, config, first_day=5, days=30, killzone_only=True, engine=engine)
    eligible, report = 0, []
    for t in times:
        mism, info = compare_decision(engine, orch, config, "XAUUSD", long_xau, t)
        eligible += info["eligible"]
        report += [(int(t),) + m for m in mism]
    assert not report, f"{len(report)} mismatches, first 20: {report[:20]}"
    assert eligible >= 5, f"only {eligible} eligible setups - test data too thin to prove parity"


def test_collector_killzone_shortcut_matches_live_gate(engine, orch, config, histories):
    """collect_for_symbol skips killzone-blocked times without analysing them;
    the live server must reject every such time too."""
    hist = histories["XAUUSD"]
    blocked = [t for t in _decision_times(hist, config, 7, 3, False)
               if engine.killzone_blocks(broker_to_utc(t, config))]
    assert blocked
    for t in blocked:
        setup, feats, reason = orch.prepare_setup(
            ea_request("XAUUSD", hist, t, int(broker_offset_seconds(t, config))))
        # Gate OUTCOME must match (not eligible). The text may be an earlier
        # engine check (e.g. "No structure/liquidity trigger") - the engine
        # reports its first failing check before the killzone filter.
        assert feats is None and reason, f"live would score a killzone-blocked time {t}"
        assert setup.session is None or not setup.in_killzone or not setup.valid


# ---------------------------------------------------------------- documented divergences
def test_missing_forming_bar_is_held_not_mismatched(engine, orch, config, long_xau):
    """Known live edge case: if the new 1m bar has no tick yet at TimeCurrent,
    CopyRates(start=1) drops the last CLOSED bar. The collector would still see
    it, so features would differ. The shared window check makes the server HOLD
    ('Stale M1 history') instead of scoring a different feature vector."""
    times = _decision_times(long_xau, config, 5, 30, True, engine)
    t = next(t for t in times if evaluate_at(engine, "XAUUSD", long_xau["H1"], long_xau["M15"],
                                             long_xau["M1"], t, config)[1] == "")
    gap = dict(long_xau)
    gap["M1"] = long_xau["M1"][long_xau["M1"]["time"] != t]       # no tick yet in minute t
    _, feats, reason = orch.prepare_setup(
        ea_request("XAUUSD", gap, t + 20, int(broker_offset_seconds(t, config))))
    assert feats is None and reason.startswith("Stale M1 history")


def test_broker_clock_rule_disagreement_is_a_known_divergence(engine, orch, config, histories):
    """Out of Stage 1 scope (audit H10): if the EA's real gmt_offset differs
    from config.broker_clock (e.g. a DST-transition week), live and training
    sessions differ. Documented here so it cannot be forgotten: only
    session/time features and the killzone gate may differ."""
    hist = histories["XAUUSD"]
    t = _decision_times(hist, config, 7, 1, False)[40]
    good = int(broker_offset_seconds(t, config))
    mism, _ = compare_decision(engine, orch, config, "XAUUSD", hist, t, offset=good + 3600)
    names = {m[0] for m in mism}
    assert names, "expected a divergence when the EA clock disagrees with the rule"
    allowed = {"feature.hour_of_day", "feature.minutes_since_open", "feature.day_of_week",
               "feature.is_session", "feature.silver_bullet", "feature.session_ny",
               "feature.session_london", "feature.session_asian", "feature.session_ny_am_sb",
               "feature.session_ny_pm_sb", "feature.session_london_kz", "feature.score_session",
               "feature.score_overall", "gate.timestamp", "gate.session", "gate.in_killzone",
               "gate.hold_reason", "gate.filter_failed", "gate.valid", "gate.score_overall",
               "gate.grade", "eligibility_reason"}
    assert names <= allowed, f"unexpected divergence beyond session/time: {names - allowed}"
