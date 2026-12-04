"""
server.silver_bullet_server
===========================

Thin TCP orchestrator.  ZERO trading logic - all decisions go through
``strategy_engine.StrategyEngine``.

Protocol (v3.1-compatible; v1.1 adds POSITION_STATE + extra response keys):
  PING                      -> {status, server, symbol_models, model_count, ...}
  PRICE_DATA_MTF            -> full decision JSON (action, confidence, risk_pct, ...)
  POSITION_STATE            -> EA reports open trades / deals; feeds the risk guardrails
"""

from __future__ import annotations

import json
import os
import socket
import socketserver
import sys
import re
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Make project root importable when run as a script
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from strategy_engine import StrategyEngine, MarketData         # noqa: E402
from strategy_engine.engine import SetupResult                 # noqa: E402
from strategy_engine.feature_builder import FEATURE_ORDER       # noqa: E402
from strategy_engine.parity import (                           # noqa: E402
    REQUEST_KEYS, check_windows, eligibility_reason, history_lengths,
)
from strategy_engine.utils import load_config, to_ohlc_df      # noqa: E402
from risk.risk_engine import RiskEngine, AccountState, PositionBook   # noqa: E402
from server.decision_log import DecisionLog                    # noqa: E402
from strategy_engine.sessions import broker_to_utc, broker_offset_seconds   # noqa: E402


# ---------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------
def runtime_versions() -> dict[str, str | None]:
    """Library versions installed on THIS machine."""
    out: dict[str, str | None] = {"sklearn": None, "xgboost": None}
    try:
        import sklearn
        out["sklearn"] = sklearn.__version__
    except ImportError:
        pass
    try:
        import xgboost
        out["xgboost"] = xgboost.__version__
    except ImportError:
        pass
    return out


_SK_VER_RE = re.compile(rb"_sklearn_version\x94?\x8c.([0-9][0-9A-Za-z.\-+]*)")


def trained_versions(pack: dict, path: Path | None = None) -> dict[str, str | None]:
    """Library versions a model pack was trained with.

    New packs carry an explicit ``versions`` stamp (trainer >= v1.1).
    Older packs are inspected: sklearn's version is embedded in the
    pickle bytes, xgboost's in the booster config.
    """
    stamp = pack.get("versions") if isinstance(pack, dict) else None
    if isinstance(stamp, dict) and stamp:
        return {"sklearn": stamp.get("sklearn"), "xgboost": stamp.get("xgboost")}
    out: dict[str, str | None] = {"sklearn": None, "xgboost": None}
    if path is not None and path.exists():
        m = _SK_VER_RE.search(path.read_bytes())
        if m:
            out["sklearn"] = m.group(1).decode("ascii", errors="replace")
    model = pack.get("model") if isinstance(pack, dict) else None
    if model is not None and hasattr(model, "get_booster"):
        try:
            ver = json.loads(model.get_booster().save_config()).get("version")
            if ver:
                out["xgboost"] = ".".join(str(v) for v in ver)
        except Exception:
            pass
    return out


def version_verdict(trained: dict, runtime: dict) -> str:
    """MATCH when every known trained version equals the runtime one."""
    known = [k for k, v in trained.items() if v]
    if not known:
        return "UNKNOWN"
    for k in known:
        if trained[k] != runtime.get(k):
            return "MISMATCH"
    return "MATCH"


def load_model_file(path: Path, name: str) -> tuple[dict | None, dict]:
    """Load one model pack and return (pack, status_row)."""
    rt = runtime_versions()
    row: dict[str, Any] = {
        "name": name, "file": path.name, "status": "MISSING",
        "trained_sklearn": None, "trained_xgboost": None,
        "runtime_sklearn": rt["sklearn"], "runtime_xgboost": rt["xgboost"],
        "version_check": "N/A", "error": "",
    }
    if not path.exists():
        return None, row
    try:
        with warnings.catch_warnings():
            # we report version drift ourselves, in one readable table
            warnings.filterwarnings("ignore", message=".*Trying to unpickle.*")
            try:
                from sklearn.exceptions import InconsistentVersionWarning
                warnings.simplefilter("ignore", InconsistentVersionWarning)
            except ImportError:
                pass
            pack = joblib.load(path)
        if not isinstance(pack, dict) or "model" not in pack or "scaler" not in pack:
            raise ValueError("not a Grim Hybrid model pack (missing model/scaler)")
    except Exception as e:
        row["status"] = "FAILED"
        row["error"] = f"{type(e).__name__}: {e}"
        return None, row
    tv = trained_versions(pack, path)
    row["trained_sklearn"] = tv["sklearn"]
    row["trained_xgboost"] = tv["xgboost"]
    row["version_check"] = version_verdict(tv, rt)
    row["status"] = "REACHED"
    return pack, row


def format_status_table(rows: list[dict]) -> str:
    hdr = f"  {'MODEL':<9} {'STATUS':<8} {'SKLEARN trained/runtime':<24} {'XGBOOST trained/runtime':<24} CHECK"
    lines = [hdr, "  " + "-" * (len(hdr) - 2)]
    for r in rows:
        sk = f"{r['trained_sklearn'] or '-'} / {r['runtime_sklearn'] or '-'}"
        xg = f"{r['trained_xgboost'] or '-'} / {r['runtime_xgboost'] or '-'}"
        lines.append(f"  {r['name']:<9} {r['status']:<8} {sk:<24} {xg:<24} {r['version_check']}")
        if r.get("error"):
            lines.append(f"            error: {r['error']}")
    reached = sum(1 for r in rows if r["status"] == "REACHED")
    lines.append(f"  Models reached: {reached}/{len(rows)}")
    bad = [r for r in rows if r["version_check"] == "MISMATCH"]
    if bad:
        want = {k: v for r in bad for k, v in
                (("scikit-learn", r["trained_sklearn"]), ("xgboost", r["trained_xgboost"])) if v}
        pins = " ".join(f"{k}=={v}" for k, v in want.items())
        lines.append("")
        lines.append("  !!! VERSION MISMATCH - predictions from these models may be INVALID: "
                     + ", ".join(r["name"] for r in bad))
        lines.append(f"  !!! Fix: pip install {pins}   (or retrain: python grim_hybrid/trainer/train_model.py)")
    return "\n".join(lines)


class ModelRegistry:
    """Loads symbol-specific + fallback models from ``models/``."""

    def __init__(self, config: dict, models_dir: Path | None = None, verbose: bool = True):
        self.config = config
        self.models_dir = Path(models_dir) if models_dir else Path(_ROOT / config["models"]["base_dir"])
        self.models: dict[str, dict] = {}
        self.fallback: dict | None = None
        self.status: list[dict] = []
        self._load(verbose)

    def _load(self, verbose: bool = True):
        self.models_dir.mkdir(parents=True, exist_ok=True)
        for base in self.config["symbols"].keys():
            pack, row = load_model_file(self.models_dir / f"{base.lower()}_model.pkl", base.upper())
            if pack is not None:
                self.models[base.upper()] = pack
            self.status.append(row)

        fb_path = self.models_dir / self.config["models"]["fallback_file"]
        self.fallback, row = load_model_file(fb_path, "FALLBACK")
        self.status.append(row)

        if verbose:
            print("=" * 60)
            print("MODELS REACHED")
            print("=" * 60)
            print(format_status_table(self.status))
            print("=" * 60)
            if not self.models and self.fallback is None:
                print("WARNING: No models loaded - engine will emit HOLDs for missing model.")

    @property
    def all_versions_match(self) -> bool:
        return not any(r["version_check"] == "MISMATCH" for r in self.status)

    def resolve(self, symbol: str) -> tuple[dict | None, str]:
        s = (symbol or "").upper()
        if s in self.models:
            return self.models[s], f"Symbol-specific ({s})"
        # Alias matching
        for base, spec in self.config["symbols"].items():
            aliases = [a.upper() for a in spec.get("aliases", [])]
            if s in aliases or any(a in s or s in a for a in aliases):
                b = base.upper()
                if b in self.models:
                    return self.models[b], f"Symbol-specific ({b})"
        if self.fallback:
            return self.fallback, "Fallback (global)"
        return None, "None (no model)"

    def select(self, symbol: str) -> tuple[dict | None, str, str]:
        """Fail-closed model choice for a LIVE decision.

        Returns ``(pack, model_type, hold_reason)``; ``pack is None`` => HOLD.
          * a symbol that has its own model uses it only if it is VALIDATED
            (no fall-through to the fallback - an unvalidated own model HOLDs);
          * a symbol without its own model may use the global fallback only if
            ``models.allow_fallback_trading`` is true AND the fallback is VALIDATED;
          * no max-raw-confidence switching between models.
        """
        pack, model_type = self.resolve(symbol)
        if pack is None:
            return None, model_type, "No model available for symbol"
        is_fallback = self.fallback is not None and pack is self.fallback
        if is_fallback and not bool(self.config["models"].get("allow_fallback_trading", False)):
            return None, model_type, "No symbol model; fallback trading disabled (models.allow_fallback_trading)"
        if not is_validated(pack):
            who = "Fallback model" if is_fallback else "Model"
            return None, model_type, f"{who} not validated (pack has no validation.status == VALIDATED)"
        return pack, model_type, ""


def is_validated(pack: dict | None) -> bool:
    """A pack may trade only with an explicit validation record.

    Stage 1 defines the marker; the walk-forward validation stage is what will
    write it. Nothing in the current trainer sets it, so every existing pack
    is treated as unvalidated and HOLDs.
    """
    if not isinstance(pack, dict):
        return False
    v = pack.get("validation")
    return isinstance(v, dict) and v.get("status") == "VALIDATED"


# ---------------------------------------------------------------------
# Prediction glue
# ---------------------------------------------------------------------
class ModelInputError(Exception):
    """Live features cannot be given to the model exactly as it was trained."""

    def __init__(self, message: str, missing: list[str] | None = None):
        super().__init__(message)
        self.missing = list(missing or [])


def _predict(model_pack: dict, features: dict) -> tuple[int, float]:
    """Vectorise ``features`` in the schema the model was trained on.

    Fail-closed (Stage 1): no zero-fill, no guessing the schema.
      * pack must carry its training ``features`` list, identical (names and
        order) to the engine's ``FEATURE_ORDER``;
      * every schema feature must be present and finite;
      * the model must return a finite 2-class probability in [0, 1].
    Raises ``ModelInputError`` for input problems, other exceptions for
    model failures; the caller turns both into HOLD.
    """
    model = model_pack["model"]
    scaler = model_pack["scaler"]
    schema = model_pack.get("features")
    if not isinstance(schema, (list, tuple)) or not schema:
        raise ModelInputError("Model pack has no feature schema")
    schema = list(schema)
    missing = [f for f in schema if f not in features]
    if missing:
        raise ModelInputError(f"Missing features: {missing}", missing)
    if schema != list(FEATURE_ORDER):
        not_trained = [f for f in FEATURE_ORDER if f not in schema]
        raise ModelInputError(
            "Model feature schema differs from engine FEATURE_ORDER "
            f"(live features absent from model: {not_trained}; order/length differ)")
    bad = [f for f in schema if not np.isfinite(float(features[f]))]
    if bad:
        raise ModelInputError(f"Non-finite features: {bad}")
    vec = [float(features[f]) for f in schema]
    # named columns -> sklearn verifies the live schema matches the trained one
    X = pd.DataFrame([vec], columns=schema, dtype=float) if hasattr(scaler, "feature_names_in_") \
        else np.array([vec], dtype=float)
    Xs = scaler.transform(X)
    pred = int(model.predict(Xs)[0])
    proba = np.asarray(model.predict_proba(Xs)[0], dtype=float)
    # binary classifier - index 1 = "TP"
    if proba.shape != (2,) or not np.all(np.isfinite(proba)) or proba.min() < 0 or proba.max() > 1:
        raise ValueError(f"Model returned an invalid probability vector: {proba.tolist()}")
    if pred not in (0, 1):
        raise ValueError(f"Model returned an invalid class: {pred}")
    return pred, float(proba[1])


def _validated_spread(req: dict) -> tuple[float, str]:
    """Spread as reported by the EA (``SymbolInfoInteger(SYMBOL_SPREAD)``, points).

    Stage 1 correction - no silent default: a missing, non-numeric, boolean,
    negative or non-finite value returns a HOLD reason. A reported 0 is a real
    value and is passed through unchanged (nothing is substituted). Spread
    limits stay where they were (EA ``InpMaxSpread``); this only validates.
    """
    if "spread" not in req or req["spread"] is None:
        return 0.0, "Missing spread"
    v = req["spread"]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 0.0, f"Invalid spread: {v!r}"
    v = float(v)
    if not np.isfinite(v):
        return 0.0, f"Non-finite spread: {v}"
    if v < 0:
        return 0.0, f"Negative spread: {v:g}"
    return v, ""


def decision_threshold(config: dict, pack: dict | None) -> float:
    """The server's confidence threshold: ``models.min_confidence``.

    Stage 1 correction: the configured value is authoritative. A pack's own
    ``threshold`` is consulted ONLY if ``models.use_model_threshold`` is
    explicitly true (config ships false; a missing key also means false)."""
    mconf = config["models"]
    if pack is not None and mconf.get("use_model_threshold", False) is True:
        t = pack.get("threshold")
        if isinstance(t, (int, float)) and 0.0 < float(t) < 1.0:
            return float(t)
    return float(mconf["min_confidence"])


# ---------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------
class Orchestrator:
    def __init__(self, config: dict, logs_dir: Path | None = None):
        self.config = config
        self.engine = StrategyEngine(config)
        self.registry = ModelRegistry(config)
        self.risk = RiskEngine(config)
        self.logs_dir = Path(logs_dir) if logs_dir else _ROOT / config["paths"].get("logs_dir", "logs")
        # Live exposure / daily caps, fed by the EA's POSITION_STATE and persisted across restarts
        self.book = PositionBook(self.risk, self.logs_dir / "account_state.json")
        self.decisions = DecisionLog(self.logs_dir, config.get("sessions", {}).get("timezone", "America/New_York"))
        self.decisions.write_model_status(self.registry.status, self.registry.all_versions_match)

    def handle_ping(self) -> dict:
        return {
            "status": "ok",
            "timestamp": datetime.now().isoformat(),
            "server": "Grim Hybrid Silver Bullet Server v1.0",
            "symbol_models": list(self.registry.models.keys()),
            "model_count": len(self.registry.models),
            "has_fallback": self.registry.fallback is not None,
            "feature_count": len(self.engine.feature_names()),
            # "Models Reached" (additive - EA ignores unknown keys)
            "models_reached": sum(1 for r in self.registry.status if r["status"] == "REACHED"),
            "models_expected": len(self.registry.status),
            "versions_ok": self.registry.all_versions_match,
            "model_status": self.registry.status,
            # Stage 1 (additive): only VALIDATED packs may trade
            "validated_models": sorted(s for s, p in self.registry.models.items() if is_validated(p)),
            "fallback_validated": is_validated(self.registry.fallback),
            "fallback_trading_allowed": bool(self.config["models"].get("allow_fallback_trading", False)),
        }

    @property
    def account(self) -> AccountState:
        return self.book.state()

    def handle_position_state(self, req: dict) -> dict:
        st = self.book.update(req)
        return {
            "status": "ok",
            "open_trades": st.open_trades,
            "daily_trades": st.daily_trades,
            "daily_pnl_pct": round(st.daily_pnl_pct, 4),
            "trading_day": st.last_reset,
        }

    def _utc_timestamp(self, req: dict) -> float | None:
        """EA timestamps are broker server time -> convert to UTC for sessions.

        Uses the EA's exact ``gmt_offset`` when sent, and warns once if it
        disagrees with ``config.broker_clock`` (which training data relies on).
        """
        ts = req.get("timestamp")
        if ts is None:
            bars = req.get("data_1m") or []
            if not bars:
                return None
            ts = float(bars[-1]["time"]) + 60       # close of the last closed 1m bar
        off = req.get("gmt_offset")
        if off is not None and not getattr(self, "_clock_checked", False):
            self._clock_checked = True
            rule = broker_offset_seconds(float(ts), self.config)
            if abs(float(off) - rule) > 1800:
                print(f"!!! BROKER CLOCK MISMATCH: EA reports GMT{float(off)/3600:+.1f}h but "
                      f"config.broker_clock gives GMT{rule/3600:+.1f}h - fix broker_clock in "
                      f"config.yaml, then re-collect + retrain (training sessions use the rule).")
        return broker_to_utc(ts, self.config, off)

    def prepare_setup(self, req: dict) -> tuple[SetupResult, dict | None, str]:
        """Live view of one decision moment: canonical windows -> engine ->
        eligibility -> features. Returns ``(setup, features, hold_reason)``;
        ``hold_reason == ""`` means a model may score ``features``.

        Uses the SAME window and eligibility rules as the collector
        (``strategy_engine.parity``); the parity tests call this directly.
        """
        symbol = req.get("symbol", "UNKNOWN")
        empty = SetupResult(symbol=symbol)
        try:
            n = history_lengths(self.config)
            frames = {tf: to_ohlc_df(req.get(key) or []) for tf, key in REQUEST_KEYS.items()}
        except Exception as e:
            return empty, None, f"Bad market data: {e}"
        # The EA sends exactly the canonical count. A longer payload is trimmed
        # to its most recent canonical bars; a shorter one HOLDs (check below).
        frames = {tf: df.tail(n[tf]).reset_index(drop=True) for tf, df in frames.items()}

        # Window checks run in BROKER clock (the clock the bars are stamped in)
        broker_ts = req.get("timestamp")
        if broker_ts is None:
            if frames["M1"].empty:
                return empty, None, "Bad market data: no timestamp and no 1m bars"
            broker_ts = float(frames["M1"]["time"].iloc[-1]) + 60
        try:
            broker_ts = float(broker_ts)
        except (TypeError, ValueError):
            return empty, None, f"Bad market data: invalid timestamp {broker_ts!r}"
        reason = check_windows(frames, n, broker_ts)
        if reason:
            return empty, None, reason
        spread, reason = _validated_spread(req)
        if reason:
            return empty, None, reason

        # Decision moment = close of the newest closed 1m bar, exactly as in
        # training (the collector decides AT the bar close). Using the raw
        # TimeCurrent() second instead moved decisions at a session's end
        # boundary (e.g. 11:00:00 vs 11:00:20 NY) out of the killzone. The
        # window check above guarantees this close is within the current minute.
        decision_ts = float(frames["M1"]["time"].iloc[-1]) + 60

        md = MarketData(
            symbol=symbol,
            data_1h=frames["H1"].to_dict("records"),
            data_15m=frames["M15"].to_dict("records"),
            data_1m=frames["M1"].to_dict("records"),
            spread=spread,                       # validated above - never defaulted
            timestamp=self._utc_timestamp({**req, "timestamp": decision_ts}),
        )
        try:
            setup = self.engine.analyze(md)
        except Exception as e:
            return empty, None, f"Engine error: {type(e).__name__}: {e}"

        reason = eligibility_reason(setup)
        if reason:
            return setup, None, reason
        try:
            features = self.engine.build_features(setup)
        except Exception as e:
            return setup, None, f"Feature build error: {type(e).__name__}: {e}"
        return setup, features, ""

    def _hold(self, setup, symbol: str, reason: str, *, method: str, model_type: str = "N/A",
              confidence: float = 0.0, prediction: int = 0, threshold: float | None = None) -> dict:
        """Every HOLD goes through here: a reason is mandatory and is logged."""
        if not reason:
            reason = "HOLD (no reason recorded)"   # should never happen - made visible, not silent
        return self._build_response(setup, symbol, action="HOLD", confidence=confidence,
                                    model_type=model_type, method=method, hold_reason=reason,
                                    prediction=prediction, threshold=threshold)

    def handle_price_data(self, req: dict) -> dict:
        symbol = req.get("symbol", "UNKNOWN")

        # ---- 1) Canonical data -> engine gate (identical to the collector) ----
        setup, features, reason = self.prepare_setup(req)
        if reason:
            return self._hold(setup, symbol, reason, method="ENGINE")

        # ---- 2) Fail-closed model selection (no score-only, no max-confidence switching) ----
        pack, model_type, reason = self.registry.select(symbol)
        if pack is None:
            return self._hold(setup, symbol, reason, method="NO_MODEL", model_type=model_type)

        # ---- 3) Prediction (no zero-fill; any error => HOLD) ----
        try:
            pred, confidence = _predict(pack, features)
        except ModelInputError as e:
            if e.missing:
                print(f"[features] {symbol}: missing features for {model_type}: {e.missing}")
            return self._hold(setup, symbol, f"Feature error: {e}", method="FEATURE_ERROR",
                              model_type=model_type)
        except Exception as e:
            print(f"[predict] {symbol}: {type(e).__name__}: {e}")
            return self._hold(setup, symbol, f"Prediction error: {type(e).__name__}: {e}",
                              method="PREDICTION_ERROR", model_type=model_type)
        method = "ML"

        # ---- 4) Decision: the server config is the ONLY confidence authority ----
        min_conf = decision_threshold(self.config, pack)
        if pred == 1 and confidence >= min_conf:
            action = "BUY" if setup.direction == 1 else ("SELL" if setup.direction == -1 else "HOLD")
            hold_reason = "" if action != "HOLD" else "No direction"
        else:
            action = "HOLD"
            if confidence < min_conf:
                hold_reason = f"Confidence {confidence:.1%} below {min_conf:.0%}"
            else:
                hold_reason = "Model predicts SL"

        # ---- Risk guardrails + sizing (only for an actual entry) ----
        risk: dict = {}
        if action in ("BUY", "SELL"):
            state = self.book.state()
            allow, why = self.risk.guardrails(state)
            if not allow:
                action, hold_reason = "HOLD", f"Risk: {why}"
                risk = {"risk_allowed": False}
            else:
                sl_p = setup.stoploss.price if setup.stoploss else 0.0
                tp_p = setup.takeprofit.price if setup.takeprofit else 0.0
                dec = self.risk.size(symbol, setup.entry, sl_p, tp_p, confidence, state)
                risk = {"risk_allowed": dec.allow_trade, "risk_pct": float(dec.risk_pct),
                        "lot_size": float(dec.lot_size)}
                if not dec.allow_trade:
                    action, hold_reason = "HOLD", f"Risk: {dec.reason}"

        setup.ml_prediction = pred
        setup.ml_confidence = confidence
        setup.ml_model_type = model_type

        return self._build_response(setup, symbol, action=action, confidence=confidence,
                                    model_type=model_type, method=method,
                                    hold_reason=hold_reason, prediction=pred, risk=risk,
                                    threshold=min_conf)

    # -----------------------------------------------------------------
    def _build_response(self, setup, symbol, *, action: str, confidence: float,
                        model_type: str, method: str, hold_reason: str, prediction: int,
                        risk: dict | None = None, threshold: float | None = None) -> dict:
        sl = setup.stoploss
        tp = setup.takeprofit
        session_name = setup.session.name if setup.session else "OFF"
        liq_type = setup.liquidity.liquidity_type if setup.liquidity else "NONE"

        signal = 1 if action == "BUY" else (-1 if action == "SELL" else 0)
        tp_prob = confidence if prediction == 1 else 1 - confidence
        sl_prob = 1.0 - tp_prob

        # SL distance in pips (protocol backwards compat with the EA)
        pip = setup.pip_value or 0.0001
        sl_dist_pips = (sl.distance / pip) if (sl and sl.distance > 0) else 0.0

        response = {
            "status": "success",
            "symbol": symbol,
            "signal": signal,
            "action": action,
            "confidence": float(confidence),
            # Stage 1: the threshold the SERVER applied (sole confidence authority); 0 when no model ran
            "decision_threshold": float(threshold) if threshold is not None else 0.0,
            "tp_probability": float(tp_prob),
            "sl_probability": float(sl_prob),
            "session": session_name,
            "liquidity_type": liq_type,
            "sweep_confirmed": bool(setup.ltf_confirmed),
            "method": method,
            "model_type": model_type,
            "hold_reason": hold_reason,
            "sl_distance": float(sl_dist_pips),
            "direction": int(setup.direction),
            "htf_bias": int(setup.structure_1h.bos_direction if setup.structure_1h else 0),
            "model_version": "v1.0-grim-hybrid",
            "timestamp": datetime.now().isoformat(),
            # Rich engine context (new in v1)
            "setup_score": float(setup.score.overall if setup.score else 0.0),
            "setup_grade": setup.score.grade if setup.score else "F",
            "setup_description": setup.score.description if setup.score else "",
            "sl_kind": sl.kind if sl else "NONE",
            "tp_kind": tp.kind if tp else "NONE",
            "sl_price": float(sl.price if sl else 0.0),
            "tp_price": float(tp.price if tp else 0.0),
            "rr_planned": float(tp.rr if tp else 0.0),
            "volatility_regime": setup.vol_15m.regime if setup.vol_15m else "UNKNOWN",
            # Entry filters (v1.2) - why a setup passed / was blocked
            "trigger": setup.trigger,
            "in_killzone": bool(setup.in_killzone),
            "poi_kind": setup.poi_kind,
            "poi_tapped": bool(setup.poi_tapped),
            "filter_failed": setup.filter_failed,
            # Risk engine (v1.1) - EA uses risk_pct for its own tick-value lot sizing
            "risk_allowed": bool((risk or {}).get("risk_allowed", action != "HOLD")),
            "risk_pct": float((risk or {}).get("risk_pct", 0.0)),
            "lot_size": float((risk or {}).get("lot_size", 0.0)),
        }

        self.decisions.append(response)
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] {symbol} | {action} "
            f"| conf={confidence:.1%} | score={response['setup_score']:.2f} "
            f"| {method} | {model_type} | {hold_reason}"
        )
        return response


# ---------------------------------------------------------------------
# TCP handler
# ---------------------------------------------------------------------
ORCH: Orchestrator | None = None
CFG: dict | None = None


class EAHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(float(CFG["server"]["socket_timeout"]))
        try:
            buf = bytearray()
            while True:
                chunk = self.request.recv(int(CFG["server"]["recv_buf"]))
                if not chunk:
                    break
                buf.extend(chunk)
                if b"\n" in buf:
                    break
                if len(buf) > 10 * 1024 * 1024:
                    return
            if not buf:
                return
            line = buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
            if not line:
                return
            try:
                req = json.loads(line)
            except json.JSONDecodeError as e:
                err = json.dumps({"status": "error", "message": f"bad json: {e}",
                                  "request_id": None}) + "\n"
                try:
                    self.request.sendall(err.encode("utf-8"))
                except Exception:
                    pass
                return

            msg_type = req.get("type", "")
            if msg_type == "PING":
                resp = ORCH.handle_ping()
            elif msg_type == "PRICE_DATA_MTF":
                resp = ORCH.handle_price_data(req)
            elif msg_type == "POSITION_STATE":
                resp = ORCH.handle_position_state(req)
            else:
                resp = {"status": "error", "message": f"Unknown type: {msg_type}"}

            resp["request_id"] = req.get("request_id")   # EA ties the reply to its request
            self.request.sendall((json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8"))
        except socket.timeout:
            pass
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[{self.client_address[0]}] handler error: {e}")


class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


def is_loopback_host(host: str) -> bool:
    """True only for a loopback bind address (127.0.0.0/8, ::1, 'localhost')."""
    import ipaddress
    host = str(host).strip()
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_bind_host(host: str, allow_remote: bool) -> str | None:
    """Return an error message if binding to *host* is not allowed, else None."""
    if is_loopback_host(host) or allow_remote:
        return None
    return (f"Refusing to bind to non-loopback host {host!r}: the server has no authentication. "
            f"Set server.host to 127.0.0.1 in config.yaml, or start with --allow-remote "
            f"if remote access is really intended.")


def main():
    global ORCH, CFG
    args = sys.argv[1:]
    allow_remote = "--allow-remote" in args
    positional = [a for a in args if not a.startswith("--")]

    CFG = load_config()
    host = CFG["server"]["host"]
    err = check_bind_host(host, allow_remote)
    if err:
        print(f"ERROR: {err}")
        sys.exit(2)
    if not is_loopback_host(host):
        print(f"WARNING: --allow-remote given; binding to {host} (no authentication)")

    print("=" * 60)
    print("GRIM HYBRID SILVER BULLET SERVER v1.0")
    print("=" * 60)

    ORCH = Orchestrator(CFG)

    port = int(positional[0]) if positional else int(CFG["server"]["port"])
    print(f"TCP listening on: {host}:{port}")
    print(f"Feature count:    {len(ORCH.engine.feature_names())}")
    print(f"Symbol models:    {list(ORCH.registry.models.keys()) or 'none'}")
    print(f"Fallback model:   {'yes' if ORCH.registry.fallback else 'no'}")
    print("=" * 60)

    with ThreadedTCPServer((host, port), EAHandler) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()


if __name__ == "__main__":
    main()
