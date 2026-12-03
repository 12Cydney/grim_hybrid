"""
Stage 1 - safe server behaviour (fail closed).

Every scenario must end in HOLD with a non-empty reason that is returned,
printed and written to the decision log. No model is trained here: model
packs are stub objects with fixed outputs.
"""

from __future__ import annotations

import copy
import csv
import re
from pathlib import Path

import numpy as np
import pytest

from strategy_engine.feature_builder import FEATURE_ORDER
from strategy_engine.sessions import broker_offset_seconds, broker_to_utc
from .test_stage1_parity import EPOCH, _broker_history, ea_request

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- stubs (no training)
class StubScaler:
    def transform(self, X):
        return np.asarray(X, dtype=float)


class StubModel:
    def __init__(self, p_tp=0.9, raise_on_predict=False, proba=None):
        self.p_tp, self.raise_on_predict, self.proba = p_tp, raise_on_predict, proba

    def predict(self, X):
        if self.raise_on_predict:
            raise RuntimeError("boom")
        return np.array([1 if self.p_tp >= 0.5 else 0])

    def predict_proba(self, X):
        if self.proba is not None:
            return np.array([self.proba])
        return np.array([[1 - self.p_tp, self.p_tp]])


def pack(p_tp=0.9, validated=True, threshold=0.6, features=None, **model_kw):
    p = {"model": StubModel(p_tp, **model_kw), "scaler": StubScaler(),
         "features": list(FEATURE_ORDER) if features is None else features,
         "threshold": threshold, "is_trained": True}
    if validated:
        p["validation"] = {"status": "VALIDATED"}
    return p


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def eligible_req(config):
    """A real EA-style request whose setup passes every engine gate."""
    from collector.collect_training_data import evaluate_at, TF_15M
    from strategy_engine import StrategyEngine
    eng = StrategyEngine(config)
    h = _broker_history(36, seed=21, base=2000.0, digits=2)
    for t in (h["M15"]["time"].to_numpy() + TF_15M):
        t = float(t)
        if t < EPOCH + 5 * 86400 or eng.killzone_blocks(broker_to_utc(t, config)):
            continue
        if evaluate_at(eng, "XAUUSD", h["H1"], h["M15"], h["M1"], t, config)[1] == "":
            return ea_request("XAUUSD", h, t + 20, int(broker_offset_seconds(t, config)))
    pytest.fail("no eligible setup in test history")


def make_orch(config, tmp_path, symbol_pack=None, fallback_pack=None, **model_cfg):
    from server.silver_bullet_server import Orchestrator
    cfg = copy.deepcopy(config)
    cfg["models"].update(model_cfg)
    o = Orchestrator(cfg, logs_dir=tmp_path)
    o.registry.models = {"XAUUSD": symbol_pack} if symbol_pack is not None else {}
    o.registry.fallback = fallback_pack
    return o


def assert_logged_hold(resp, tmp_path, capsys, reason_pattern):
    assert resp["action"] == "HOLD" and resp["signal"] == 0
    assert resp["hold_reason"], "HOLD without a reason"
    assert re.search(reason_pattern, resp["hold_reason"]), resp["hold_reason"]
    out = capsys.readouterr().out
    assert resp["hold_reason"] in out, "HOLD reason not printed"
    rows = list(csv.DictReader(next(tmp_path.glob("decisions_*.csv")).open()))
    assert rows[-1]["action"] == "HOLD" and rows[-1]["hold_reason"] == resp["hold_reason"]
    return out


# ---------------------------------------------------------------- sanity: the path CAN trade
def test_validated_symbol_model_trades(config, tmp_path, eligible_req):
    o = make_orch(config, tmp_path, symbol_pack=pack(0.9, threshold=0.6))
    r = o.handle_price_data(eligible_req)
    assert r["action"] in ("BUY", "SELL") and r["method"] == "ML"
    assert r["decision_threshold"] == config["models"]["min_confidence"] == 0.65   # not the pack's 0.6


# ---------------------------------------------------------------- missing / unvalidated models
def test_no_model_holds_and_never_score_trades(config, tmp_path, capsys, eligible_req):
    o = make_orch(config, tmp_path)
    r = o.handle_price_data(eligible_req)
    assert r["method"] == "NO_MODEL"
    assert_logged_hold(r, tmp_path, capsys, r"No model available")
    src = (ROOT / "server" / "silver_bullet_server.py").read_text()
    assert "SCORE_ONLY" not in src and "ML_FALLBACK" not in src


def test_unvalidated_symbol_model_holds(config, tmp_path, capsys, eligible_req):
    o = make_orch(config, tmp_path, symbol_pack=pack(0.99, validated=False))
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, r"not validated")


def test_unvalidated_symbol_model_does_not_fall_through_to_fallback(config, tmp_path, capsys, eligible_req):
    o = make_orch(config, tmp_path, symbol_pack=pack(0.99, validated=False),
                  fallback_pack=pack(0.99), allow_fallback_trading=True)
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, r"not validated")


def test_fallback_disabled_by_default(config, tmp_path, capsys, eligible_req):
    assert config["models"]["allow_fallback_trading"] is False
    o = make_orch(config, tmp_path, fallback_pack=pack(0.99))
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, r"fallback trading disabled")


def test_unvalidated_fallback_never_trades(config, tmp_path, capsys, eligible_req):
    o = make_orch(config, tmp_path, fallback_pack=pack(0.99, validated=False), allow_fallback_trading=True)
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, r"Fallback model not validated")


def test_no_max_confidence_switching(config, tmp_path, capsys, eligible_req):
    """Low-confidence symbol model + confident validated fallback => still the
    symbol model's decision (HOLD), never the higher raw probability."""
    o = make_orch(config, tmp_path, symbol_pack=pack(0.30), fallback_pack=pack(0.99),
                  allow_fallback_trading=True)
    r = o.handle_price_data(eligible_req)
    assert r["model_type"].startswith("Symbol-specific") and r["confidence"] == pytest.approx(0.30)
    assert_logged_hold(r, tmp_path, capsys, r"Confidence 30\.0% below")


def test_removed_config_keys_are_gone(config):
    assert "auto_fallback_to_global" not in config["models"]
    assert "low_confidence_threshold" not in config["models"]


# ---------------------------------------------------------------- features
def test_missing_feature_holds_and_logs_name(config, tmp_path, capsys, eligible_req):
    o = make_orch(config, tmp_path, symbol_pack=pack(features=list(FEATURE_ORDER) + ["not_a_live_feature"]))
    r = o.handle_price_data(eligible_req)
    assert r["method"] == "FEATURE_ERROR"
    out = assert_logged_hold(r, tmp_path, capsys, r"Missing features: \['not_a_live_feature'\]")
    assert "missing features" in out and "not_a_live_feature" in out


def test_pack_without_schema_holds(config, tmp_path, capsys, eligible_req):
    p = pack(); del p["features"]
    o = make_orch(config, tmp_path, symbol_pack=p)
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, r"no feature schema")


def test_schema_order_or_subset_mismatch_holds(config, tmp_path, capsys, eligible_req):
    o = make_orch(config, tmp_path, symbol_pack=pack(features=list(reversed(FEATURE_ORDER))))
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, r"schema differs")
    o2 = make_orch(config, tmp_path, symbol_pack=pack(features=list(FEATURE_ORDER)[:-1]))
    assert_logged_hold(o2.handle_price_data(eligible_req), tmp_path, capsys,
                       r"live features absent from model: \['volume_ratio'\]")


def test_non_finite_feature_holds(config, tmp_path, capsys, eligible_req, monkeypatch):
    o = make_orch(config, tmp_path, symbol_pack=pack())
    real = o.engine.build_features
    monkeypatch.setattr(o.engine, "build_features", lambda s: {**real(s), "atr_15m": float("nan")})
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, r"Non-finite features: \['atr_15m'\]")


def test_feature_builder_refuses_to_zero_fill(config, eligible_req, tmp_path, monkeypatch):
    from strategy_engine import feature_builder as fb
    o = make_orch(config, tmp_path)
    setup, feats, reason = o.prepare_setup(eligible_req)
    assert reason == "" and list(feats) == list(FEATURE_ORDER)
    monkeypatch.setattr(fb, "FEATURE_ORDER", tuple(FEATURE_ORDER) + ("uncomputed_feature",))
    with pytest.raises(KeyError, match="uncomputed_feature"):
        fb.build_features(setup, config)


def test_feature_build_error_holds(config, tmp_path, capsys, eligible_req, monkeypatch):
    o = make_orch(config, tmp_path, symbol_pack=pack())

    def bad(_):
        raise KeyError("build_features did not compute: ['x']")
    monkeypatch.setattr(o.engine, "build_features", bad)
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, r"Feature build error")


# ---------------------------------------------------------------- prediction
@pytest.mark.parametrize("kw,pattern", [
    ({"raise_on_predict": True}, r"Prediction error: RuntimeError"),
    ({"proba": [float("nan"), 0.5]}, r"invalid probability"),
    ({"proba": [1.0]}, r"invalid probability"),
    ({"proba": [-0.2, 1.2]}, r"invalid probability"),
])
def test_prediction_failures_hold(config, tmp_path, capsys, eligible_req, kw, pattern):
    o = make_orch(config, tmp_path, symbol_pack=pack(**kw))
    r = o.handle_price_data(eligible_req)
    assert r["method"] == "PREDICTION_ERROR"
    assert_logged_hold(r, tmp_path, capsys, pattern)


# ---------------------------------------------------------------- data / engine faults
def _mut(req, tf_key, fn):
    r = copy.deepcopy(req)
    r[tf_key] = fn(r[tf_key])
    return r


@pytest.mark.parametrize("mutate,pattern", [
    (lambda r: _mut(r, "data_1m", lambda b: b[1:]), r"Incomplete M1 history: 99 bars"),
    (lambda r: _mut(r, "data_1h", lambda b: []), r"Incomplete H1 history: 0 bars"),
    (lambda r: _mut(r, "data_15m", lambda b: b[:50] + [b[51], b[50]] + b[52:]), r"M15 history: bar times not strictly"),
    (lambda r: _mut(r, "data_15m", lambda b: b[:1] + b[:-1]), r"M15 history: bar times not strictly"),
    (lambda r: _mut(r, "data_1m", lambda b: b[:-1]), r"(Incomplete|Stale) M1 history"),
    (lambda r: {**r, "timestamp": r["timestamp"] + 120}, r"Stale M1 history"),
    (lambda r: {**r, "timestamp": r["timestamp"] - 60}, r"last bar not closed"),
    (lambda r: {**r, "timestamp": "abc"}, r"invalid timestamp"),
    (lambda r: _mut(r, "data_1m", lambda b: [{**x, "close": "bad"} if i == 5 else x for i, x in enumerate(b)]),
     r"Incomplete M1 history: 99 bars"),
])
def test_bad_market_data_holds(config, tmp_path, capsys, eligible_req, mutate, pattern):
    o = make_orch(config, tmp_path, symbol_pack=pack())
    r = o.handle_price_data(mutate(eligible_req))
    assert r["method"] == "ENGINE"
    assert_logged_hold(r, tmp_path, capsys, pattern)


def test_engine_exception_holds(config, tmp_path, capsys, eligible_req, monkeypatch):
    o = make_orch(config, tmp_path, symbol_pack=pack())

    def boom(md):
        raise ValueError("engine blew up")
    monkeypatch.setattr(o.engine, "analyze", boom)
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, r"Engine error: ValueError")


@pytest.mark.parametrize("side", ["stoploss", "takeprofit"])
def test_valid_setup_without_usable_sl_tp_holds(config, tmp_path, capsys, eligible_req, monkeypatch, side):
    """Collector never trains on these; live now never trades them (gate parity)."""
    o = make_orch(config, tmp_path, symbol_pack=pack())
    real = o.engine.analyze

    def broken(md):
        s = real(md)
        getattr(s, side).distance = 0.0
        return s
    monkeypatch.setattr(o.engine, "analyze", broken)
    word = "stop-loss" if side == "stoploss" else "take-profit"
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, rf"Invalid {word}")


# ---------------------------------------------------------------- threshold authority
def test_server_threshold_is_the_authority(config, tmp_path, eligible_req):
    """Stage 1 correction: config models.min_confidence (0.65) decides; a pack's
    own threshold never overrides it, whether stricter or looser."""
    assert config["models"]["use_model_threshold"] is False
    thr = config["models"]["min_confidence"]
    assert thr == 0.65
    # pack says 0.80 (stricter) - 0.75 still trades because the server threshold is 0.65
    looser_server = make_orch(config, tmp_path, symbol_pack=pack(0.75, threshold=0.80)).handle_price_data(eligible_req)
    assert looser_server["action"] in ("BUY", "SELL") and looser_server["decision_threshold"] == thr
    # pack says 0.50 (looser) - 0.60 still HOLDs because the server threshold is 0.65
    stricter_server = make_orch(config, tmp_path, symbol_pack=pack(0.60, threshold=0.50)).handle_price_data(eligible_req)
    assert stricter_server["action"] == "HOLD" and stricter_server["decision_threshold"] == thr
    assert "below 65%" in stricter_server["hold_reason"]
    # boundary: exactly the threshold trades
    at = make_orch(config, tmp_path, symbol_pack=pack(0.65, threshold=0.99)).handle_price_data(eligible_req)
    assert at["action"] in ("BUY", "SELL")
    # pack with no threshold at all - same authority
    p = pack(0.70); p.pop("threshold")
    assert make_orch(config, tmp_path, symbol_pack=p).handle_price_data(eligible_req)["decision_threshold"] == thr


def test_pack_threshold_cannot_unlock_an_unvalidated_pack(config, tmp_path, capsys, eligible_req):
    o = make_orch(config, tmp_path, symbol_pack=pack(0.99, validated=False, threshold=0.01))
    assert_logged_hold(o.handle_price_data(eligible_req), tmp_path, capsys, r"not validated")


# ---------------------------------------------------------------- spread (no silent default)
@pytest.mark.parametrize("mutate,pattern", [
    (lambda r: {k: v for k, v in r.items() if k != "spread"}, r"^Missing spread$"),
    (lambda r: {**r, "spread": None}, r"^Missing spread$"),
    (lambda r: {**r, "spread": -1}, r"^Negative spread: -1$"),
    (lambda r: {**r, "spread": -0.5}, r"^Negative spread: -0\.5$"),
    (lambda r: {**r, "spread": float("nan")}, r"^Non-finite spread: nan$"),
    (lambda r: {**r, "spread": float("inf")}, r"^Non-finite spread: inf$"),
    (lambda r: {**r, "spread": float("-inf")}, r"^Non-finite spread: -inf$"),
    (lambda r: {**r, "spread": "20"}, r"^Invalid spread: '20'$"),
    (lambda r: {**r, "spread": True}, r"^Invalid spread: True$"),
    (lambda r: {**r, "spread": [20]}, r"^Invalid spread: \[20\]$"),
], ids=["missing", "null", "negative_int", "negative_float", "nan", "inf", "neg_inf",
        "string", "bool", "list"])
def test_bad_spread_holds(config, tmp_path, capsys, eligible_req, mutate, pattern):
    o = make_orch(config, tmp_path, symbol_pack=pack(0.99))
    r = o.handle_price_data(mutate(eligible_req))
    assert r["method"] == "ENGINE"
    assert_logged_hold(r, tmp_path, capsys, pattern)


def test_bad_spread_on_the_wire_holds(config, tmp_path, eligible_req):
    """JSON tokens NaN / Infinity (accepted by json.loads) must also HOLD."""
    import json
    o = make_orch(config, tmp_path, symbol_pack=pack(0.99))
    for token, pattern in (("NaN", "Non-finite"), ("Infinity", "Non-finite"), ("-3", "Negative")):
        wire = json.dumps({**eligible_req, "spread": 0}).replace('"spread": 0', f'"spread": {token}')
        r = o.handle_price_data(json.loads(wire))
        assert r["action"] == "HOLD" and r["hold_reason"].startswith(pattern), r["hold_reason"]


def test_zero_spread_is_a_reported_value_not_a_default(config, tmp_path, eligible_req, monkeypatch):
    """0 is accepted only when the EA actually sends 0; it is passed through
    unchanged, and the same request without the key HOLDs."""
    o = make_orch(config, tmp_path, symbol_pack=pack(0.99))
    seen = {}
    real = o.engine.analyze

    def spy(md):
        seen["spread"] = md.spread
        return real(md)
    monkeypatch.setattr(o.engine, "analyze", spy)
    for v in (0, 0.0):
        r = o.handle_price_data({**eligible_req, "spread": v})
        assert r["action"] in ("BUY", "SELL") and seen["spread"] == 0.0
    r = o.handle_price_data({**eligible_req, "spread": 37})
    assert r["action"] in ("BUY", "SELL") and seen["spread"] == 37.0     # passed through as sent
    seen.clear()
    r = o.handle_price_data({k: v for k, v in eligible_req.items() if k != "spread"})
    assert r["hold_reason"] == "Missing spread" and "spread" not in seen  # engine never ran


def test_no_silent_spread_default_in_server_source():
    src = (ROOT / "server" / "silver_bullet_server.py").read_text()
    assert 'req.get("spread", 0.0)' not in src and "or 0.0)" not in src


def test_ea_spread_limit_unchanged():
    src = (ROOT / "mt5" / "GrimHybridEA_ZMQ.mq5").read_text()
    assert re.search(r"input int\s+InpMaxSpread\s*=\s*300;", src)
    assert "if(spread > InpMaxSpread) { UpdatePanel(); return; }" in src
    assert '"\\"spread\\":" + IntegerToString((int)SymbolInfoInteger(g_symbol, SYMBOL_SPREAD))' in src


def test_ea_has_no_independent_confidence_gate():
    src = (ROOT / "mt5" / "GrimHybridEA_ZMQ.mq5").read_text()
    code = "\n".join(l.split("//")[0] for l in src.splitlines())       # strip comments
    assert "InpMinConfidence" not in code
    assert not re.search(r"confidence\s*>=", code), "EA must not re-gate on confidence"
    # execution safety checks the EA keeps
    assert "spread > InpMaxSpread" in code
    assert "!g_tradeInfo.hasPosition && cooled" in code
    assert 'g_currentSignal.action == "BUY" || g_currentSignal.action == "SELL"' in code
