"""
trainer.train_model
===================
Read CSV (from the collector) and train per-symbol models + one global
fallback.  Feature schema comes from
``strategy_engine.feature_builder.FEATURE_ORDER`` so the trainer and
the live server are guaranteed to agree.

Data integrity (Stage 2):

* The CSV is validated on load (``collector.validation.validate_training_csv``):
  required columns, symbol identity, timestamps, duplicates, labels in {0, 1},
  missing / non-finite features. Any problem stops training (exit code 2).
  Nothing is filled with zeros.
* Splits are chronological by the verified ``timestamp`` column, with ONE set
  of time boundaries computed over all symbols pooled, shared by every
  per-symbol model and the fallback model. An embargo of ``EMBARGO_SECONDS``
  (8 h = the collector's 480-bar M1 label window) separates train from
  validation and validation from test, so no training label can see prices
  from a later split.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from strategy_engine.feature_builder import FEATURE_ORDER     # noqa: E402
from strategy_engine.utils import load_config                 # noqa: E402
from collector.validation import (                            # noqa: E402
    DataValidationError, non_finite_report, validate_training_csv,
)


log = logging.getLogger("trainer")


try:
    import xgboost as xgb   # type: ignore
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def library_versions() -> dict:
    """Versions stamped into every saved model pack."""
    import sklearn
    return {
        "sklearn": sklearn.__version__,
        "xgboost": xgb.__version__ if HAS_XGB else None,
        "python": sys.version.split()[0],
    }


def _make_model():
    if HAS_XGB:
        return xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            eval_metric="logloss", random_state=42,
        )
    return GradientBoostingClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, min_samples_split=10, min_samples_leaf=5, random_state=42,
    )


def _prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Feature matrix + labels. Fails closed: no column is dropped and nothing is filled.

    Raises ``DataValidationError`` listing missing feature columns, or each
    feature / label column with missing, non-numeric or infinite values
    (with the offending 0-based row positions).
    """
    missing = [f for f in FEATURE_ORDER if f not in df.columns]
    if "outcome" not in df.columns:
        missing.append("outcome")
    if missing:
        raise DataValidationError("training data", [f"missing required column(s) {missing}"])
    problems = non_finite_report(df, list(FEATURE_ORDER) + ["outcome"])
    if problems:
        raise DataValidationError("training data", problems)
    X = df[list(FEATURE_ORDER)].astype(float).copy()
    y = df["outcome"].astype(int).copy()
    return X, y, list(FEATURE_ORDER)


# ---------------------------------------------------------------------
# Chronological split with embargo
# ---------------------------------------------------------------------
# The collector labels a decision at time t with the M1 bars in [t, t + 480 min),
# so a label is only known 8 h after its timestamp. A sample in an earlier split
# must therefore be at least 8 h older than the first sample of the next split.
EMBARGO_SECONDS = 8 * 3600
SPLIT_FRACTIONS = (0.64, 0.16, 0.20)    # train / validation (threshold) / test


def compute_time_boundaries(timestamps) -> tuple[float, float]:
    """(val_start, test_start) from the pooled, sorted timestamps of ALL symbols."""
    ts = np.sort(np.asarray(timestamps, dtype=float))
    if len(ts) == 0 or not np.all(np.isfinite(ts)):
        raise ValueError("compute_time_boundaries needs a non-empty array of finite timestamps")
    n = len(ts)
    c1 = float(ts[min(int(n * SPLIT_FRACTIONS[0]), n - 1)])
    c2 = float(ts[min(int(n * (SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1])), n - 1)])
    return c1, c2


def time_split_masks(timestamps, boundaries: tuple[float, float], embargo_seconds: float = EMBARGO_SECONDS):
    """Boolean masks (train, val, test) plus the number of rows dropped by the embargo.

    train: t <= val_start - embargo
    val:   val_start <= t <= test_start - embargo
    test:  t >= test_start
    """
    t = np.asarray(timestamps, dtype=float)
    c1, c2 = boundaries
    train = t <= c1 - embargo_seconds
    val = (t >= c1) & (t <= c2 - embargo_seconds)
    test = t >= c2
    dropped = int(len(t) - train.sum() - val.sum() - test.sum())
    return train, val, test, dropped


def pick_threshold(y_true, proba, lo: float = 0.50, hi: float = 0.95, default: float = 0.65) -> float:
    """Confidence threshold that maximises F1 on the VALIDATION split.

    Falls back to ``default`` when no threshold yields a positive prediction.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    best_t, best_f1 = default, -1.0
    for t in np.round(np.arange(lo, hi + 1e-9, 0.01), 2):
        pred = (proba >= t).astype(int)
        if pred.sum() == 0:
            continue
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def _span(ts) -> list[str | None]:
    if len(ts) == 0:
        return [None, None]
    return [datetime.fromtimestamp(float(np.min(ts)), tz=timezone.utc).isoformat(),
            datetime.fromtimestamp(float(np.max(ts)), tz=timezone.utc).isoformat()]


def _train_and_eval(X, y, features, label: str, default_threshold: float = 0.65, *,
                    timestamps, boundaries: tuple[float, float] | None = None,
                    embargo_seconds: float = EMBARGO_SECONDS) -> tuple[object, StandardScaler, dict]:
    """Train on the earliest period, pick the threshold on the next, test on the last.

    ``timestamps`` (epoch seconds, one per row) is required: the split is by
    time, never by row order. ``boundaries`` should be the global
    ``compute_time_boundaries`` of the whole dataset so that every model
    shares the same train / validation / test periods; when omitted they are
    computed from ``timestamps`` alone.
    """
    log.info("--- Training %s (%d samples, %d features) ---", label, len(X), len(features))
    ts = np.asarray(timestamps, dtype=float)
    if len(ts) != len(X) or len(y) != len(X):
        raise ValueError(f"{label}: timestamps/labels length does not match features")
    if not np.all(np.isfinite(ts)):
        raise ValueError(f"{label}: non-finite timestamps")
    if len(X) < 40 or pd.Series(y).nunique() < 2:
        log.warning("%s: not enough data / single class - skipping", label)
        return None, None, None

    order = np.argsort(ts, kind="stable")
    X = pd.DataFrame(X).iloc[order].reset_index(drop=True)
    y = pd.Series(np.asarray(y)[order]).astype(int)
    ts = ts[order]

    if boundaries is None:
        boundaries = compute_time_boundaries(ts)
    tr, va, te, dropped = time_split_masks(ts, boundaries, embargo_seconds)
    X_tr, y_tr = X[tr], y[tr]
    X_va, y_va = X[va], y[va]
    X_te, y_te = X[te], y[te]
    for name, part in (("training", y_tr), ("validation", y_va), ("test", y_te)):
        if len(part) == 0:
            log.warning("%s: empty %s period after the time split - skipping", label, name)
            return None, None, None
    if y_tr.nunique() < 2:
        log.warning("%s: single class in training split - skipping", label)
        return None, None, None

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    model = _make_model()
    model.fit(X_tr_s, y_tr)

    threshold = pick_threshold(y_va, model.predict_proba(X_va_s)[:, 1], default=default_threshold)
    y_proba = model.predict_proba(X_te_s)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    metrics = {
        "threshold": threshold,
        "val_samples": int(len(X_va)),
        "label": label,
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "precision": float(precision_score(y_te, y_pred, zero_division=0)),
        "recall": float(recall_score(y_te, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_te, y_pred, zero_division=0)),
        "train_samples": int(len(X_tr)),
        "test_samples": int(len(X_te)),
        "features": features,
        "trained_at": datetime.now().isoformat(),
        "algorithm": "XGBoost" if HAS_XGB else "GradientBoosting",
        "split": "chronological (global time boundaries, embargo)",
        "split_boundaries": {"val_start": float(boundaries[0]), "test_start": float(boundaries[1])},
        "embargo_seconds": float(embargo_seconds),
        "embargo_dropped": dropped,
        "train_period": _span(ts[tr]),
        "val_period": _span(ts[va]),
        "test_period": _span(ts[te]),
    }

    log.info("%s | thr=%.2f acc=%.3f prec=%.3f rec=%.3f f1=%.3f (train %d / val %d / test %d, embargo dropped %d)",
             label, threshold, metrics["accuracy"], metrics["precision"], metrics["recall"],
             metrics["f1_score"], len(X_tr), len(X_va), len(X_te), dropped)
    return model, scaler, metrics


def _save(model, scaler, metrics: dict, features: list[str], out_dir: Path, filename: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = out_dir / filename
    versions = library_versions()
    metrics = {**metrics, "versions": versions}
    joblib.dump({
        "model": model,
        "scaler": scaler,
        "features": features,
        "metrics": metrics,
        "versions": versions,   # read by the server's "Models Reached" check
        "threshold": metrics.get("threshold"),   # validation-picked confidence threshold
        "is_trained": True,
    }, pkl_path)
    metrics_path = pkl_path.with_suffix(".json")
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    log.info("Saved %s (+ %s)", pkl_path.name, metrics_path.name)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="Training CSV (defaults to config path)")
    ap.add_argument("--models-dir", default=None)
    args = ap.parse_args(argv)

    config = load_config()
    csv_path = Path(args.csv) if args.csv else _ROOT / config["paths"]["training_dir"] / config["paths"]["training_csv"]
    if not csv_path.exists():
        log.error("Training CSV not found: %s", csv_path)
        log.error("Run: python collector/collect_training_data.py --synthetic --out <path> (or with MT5)")
        return 1

    models_dir = Path(args.models_dir) if args.models_dir else _ROOT / config["models"]["base_dir"]
    default_thr = float(config["models"]["min_confidence"])
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        log.error("Cannot read training CSV %s: %s", csv_path, e)
        return 2
    log.info("Loaded %d rows from %s", len(df), csv_path)

    try:
        notes = validate_training_csv(df, FEATURE_ORDER, config["symbols"].keys(), str(csv_path))
    except DataValidationError as e:
        log.error("Training CSV failed validation - nothing trained:\n%s", e)
        return 2
    for n in notes:
        log.info("note: %s", n)

    # Chronological order by verified timestamp; ties broken by symbol for determinism.
    df = df.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
    boundaries = compute_time_boundaries(df["timestamp"].to_numpy())
    log.info("Global time split (all symbols): val starts %s, test starts %s, embargo %dh",
             *_span([boundaries[0]])[:1], *_span([boundaries[1]])[:1], EMBARGO_SECONDS // 3600)

    try:
        # Per-symbol models (same global boundaries)
        trained_syms = []
        for sym in df["symbol"].unique():
            sub = df[df["symbol"] == sym]
            if len(sub) < 40:
                log.info("%s: only %d samples, skipping per-symbol model", sym, len(sub))
                continue
            X, y, feats = _prepare(sub)
            model, scaler, metrics = _train_and_eval(X, y, feats, sym, default_thr,
                                                     timestamps=sub["timestamp"].to_numpy(),
                                                     boundaries=boundaries)
            if model is None:
                continue
            _save(model, scaler, metrics, feats, models_dir, f"{sym.lower()}_model.pkl")
            trained_syms.append(sym)

        # Global fallback model (all data, same chronological boundaries)
        X, y, feats = _prepare(df)
        model, scaler, metrics = _train_and_eval(X, y, feats, "FALLBACK", default_thr,
                                                 timestamps=df["timestamp"].to_numpy(),
                                                 boundaries=boundaries)
        if model is not None:
            _save(model, scaler, metrics, feats, models_dir, config["models"]["fallback_file"])
    except DataValidationError as e:
        log.error("Training data failed validation - stopped:\n%s", e)
        return 2

    log.info("Training complete. Per-symbol: %s", trained_syms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
