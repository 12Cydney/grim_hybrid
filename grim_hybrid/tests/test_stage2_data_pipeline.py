"""
Stage 2 data-pipeline correction tests.

1. Collector output protection (explicit --out, no overwrite, protected CSV refused).
2. Trainer missing-value integrity (no fillna; fail closed with columns + rows).
3. Temporal leakage (global time split across symbols, >= 8h embargo, fallback same split).
4. CSV validation on load (timestamps, order, duplicates, missing, symbol identity, columns).
+ timeout / ambiguous outcomes are counted only, never labelled.

Everything writes to pytest tmp paths only; no real model or data file is touched.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import collector.collect_training_data as ctd
import trainer.train_model as tm
from collector.validation import DataValidationError, validate_history_csv, validate_training_csv
from strategy_engine.feature_builder import FEATURE_ORDER

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = ROOT / "data" / "training" / "training_data.csv"
T0 = 1_704_067_200.0          # 2024-01-01 00:00 UTC
H8 = 8 * 3600
NOW = 1_800_000_000.0         # fixed "now" for range checks (2027-01-15)


# ---------------------------------------------------------------- helpers
def _training_df(n_per_symbol=150, symbols=("XAUUSD", "EURUSD", "NAS100"), seed=0, step=1800.0):
    """Interleaved multi-symbol training rows with unique timestamps, outcome in {0,1}."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, sym in enumerate(symbols):
        ts = T0 + np.arange(n_per_symbol) * step + k * 60.0   # offset per symbol -> unique
        feats = rng.normal(size=(n_per_symbol, len(FEATURE_ORDER)))
        y = (feats[:, 0] + 0.5 * rng.normal(size=n_per_symbol) > 0).astype(int)
        d = pd.DataFrame(feats, columns=list(FEATURE_ORDER))
        d["symbol"] = sym
        d["timestamp"] = ts
        d["entry"] = 1.0
        d["sl_price"] = 0.9
        d["tp_price"] = 1.2
        d["outcome"] = y
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def _fast_model():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=200)


def _history(n=50, tf=60, start=T0):
    t = start + np.arange(n) * tf
    c = 100.0 + np.arange(n) * 0.01
    return pd.DataFrame({"time": t, "open": c, "high": c + 0.05, "low": c - 0.05, "close": c,
                         "tick_volume": 10})


# ================================================================ 1. output protection
def test_out_is_required(config):
    for out in (None, "", "   "):
        with pytest.raises(ctd.OutputPathError, match="--out is required"):
            ctd.resolve_output_path(out, False, config)


@pytest.mark.parametrize("overwrite", [False, True])
def test_protected_training_csv_refused_even_with_overwrite(config, overwrite):
    assert ctd.protected_training_csv(config) == PROTECTED.resolve()
    with pytest.raises(ctd.OutputPathError, match="protected"):
        ctd.resolve_output_path(str(PROTECTED), overwrite, config)


def test_existing_output_and_stats_refused_without_overwrite(config, tmp_path):
    out = tmp_path / "run.csv"
    out.write_text("keep me")
    with pytest.raises(ctd.OutputPathError, match="already exists"):
        ctd.resolve_output_path(str(out), False, config)
    assert out.read_text() == "keep me"                       # untouched

    out2 = tmp_path / "run2.csv"
    ctd.stats_path_for(out2).write_text("{}")
    with pytest.raises(ctd.OutputPathError, match="stats file already exists"):
        ctd.resolve_output_path(str(out2), False, config)

    assert ctd.resolve_output_path(str(out), True, config) == out.resolve()


def test_directory_refused(config, tmp_path):
    with pytest.raises(ctd.OutputPathError, match="directory"):
        ctd.resolve_output_path(str(tmp_path), True, config)


def test_new_path_accepted_and_write_outputs_atomic(config, tmp_path):
    out = ctd.resolve_output_path(str(tmp_path / "sub" / "new.csv"), False, config)
    df = pd.DataFrame({"a": [1, 2]})
    ctd.write_outputs(df, out, {"totals": {"samples": 2}}, config)
    assert pd.read_csv(out)["a"].tolist() == [1, 2]
    assert json.loads(ctd.stats_path_for(out).read_text())["totals"]["samples"] == 2
    assert not [p for p in out.parent.iterdir() if p.suffix == ".tmp"]


def test_write_outputs_refuses_protected(config):
    before = PROTECTED.stat().st_mtime if PROTECTED.exists() else None
    with pytest.raises(ctd.OutputPathError):
        ctd.write_outputs(pd.DataFrame({"a": [1]}), PROTECTED, {}, config)
    after = PROTECTED.stat().st_mtime if PROTECTED.exists() else None
    assert before == after


def test_collector_main_refuses_before_collecting(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(ctd, "collect_for_symbol", lambda *a, **k: called.append(1) or [])
    assert ctd.main(["--synthetic", "--symbols", "XAUUSD"]) == 2                     # no --out
    assert ctd.main(["--synthetic", "--symbols", "XAUUSD", "--out", str(PROTECTED)]) == 2
    assert ctd.main(["--synthetic", "--symbols", "XAUUSD", "--out", str(PROTECTED), "--overwrite"]) == 2
    existing = tmp_path / "x.csv"
    existing.write_text("old")
    assert ctd.main(["--synthetic", "--symbols", "XAUUSD", "--out", str(existing)]) == 2
    assert existing.read_text() == "old"
    assert called == []                                       # refused before any work


def test_collector_main_unknown_symbol(tmp_path):
    assert ctd.main(["--synthetic", "--symbols", "NOPE", "--out", str(tmp_path / "o.csv")]) == 2


def test_collector_from_csv_bad_history_fails_closed(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(ctd, "collect_for_symbol", lambda *a, **k: called.append(1) or [])
    hist = tmp_path / "hist"
    hist.mkdir()
    for tf, sec in (("H1", 3600), ("M15", 900), ("M1", 60)):
        _history(50, sec).to_csv(hist / f"XAUUSD_{tf}.csv", index=False)
    bad = _history(50, 60)
    bad.loc[10, "time"] = bad.loc[9, "time"]                  # duplicate timestamp
    bad.to_csv(hist / "XAUUSD_M1.csv", index=False)
    out = tmp_path / "o.csv"
    assert ctd.main(["--from-csv", str(hist), "--symbols", "XAUUSD", "--out", str(out)]) == 2
    assert called == [] and not out.exists()
    # missing file for a requested symbol is fatal too
    assert ctd.main(["--from-csv", str(hist), "--symbols", "EURUSD", "--out", str(out)]) == 2
    assert not out.exists()


# ================================================================ 2. missing values
@pytest.mark.parametrize("bad, expect", [
    (np.nan, "missing value"),
    (np.inf, "infinite value"),
    ("abc", "non-numeric value"),
])
def test_prepare_fails_closed_with_column_and_rows(bad, expect):
    df = _training_df(20, symbols=("XAUUSD",))
    col = FEATURE_ORDER[3]
    df[col] = df[col].astype(object)
    df.loc[[2, 7], col] = bad
    with pytest.raises(DataValidationError) as ei:
        tm._prepare(df)
    msg = str(ei.value)
    assert f"'{col}'" in msg and expect in msg and "rows [2, 7]" in msg


def test_prepare_missing_column_and_outcome():
    df = _training_df(20, symbols=("XAUUSD",)).drop(columns=[FEATURE_ORDER[0], "outcome"])
    with pytest.raises(DataValidationError) as ei:
        tm._prepare(df)
    assert FEATURE_ORDER[0] in str(ei.value) and "outcome" in str(ei.value)


def test_prepare_has_no_fillna():
    import inspect
    assert "fillna" not in inspect.getsource(tm)


def test_prepare_clean_passes():
    df = _training_df(20, symbols=("XAUUSD",))
    X, y, feats = tm._prepare(df)
    assert list(X.columns) == list(FEATURE_ORDER) == feats
    assert X.notna().all().all() and set(y.unique()) <= {0, 1}


# ================================================================ 3. temporal leakage
def test_global_split_embargo_on_interleaved_unsorted_data():
    df = _training_df(300).sample(frac=1.0, random_state=3)   # shuffled, 3 symbols interleaved
    ts = df["timestamp"].to_numpy()
    b = tm.compute_time_boundaries(ts)
    tr, va, te, dropped = tm.time_split_masks(ts, b, tm.EMBARGO_SECONDS)
    assert tm.EMBARGO_SECONDS >= H8
    assert tr.any() and va.any() and te.any() and dropped > 0
    assert not (tr & va).any() and not (va & te).any() and not (tr & te).any()
    assert ts[va].min() - ts[tr].max() >= H8
    assert ts[te].min() - ts[va].max() >= H8
    assert ts[te].min() - ts[tr].max() >= H8
    # the split is by time for EVERY symbol: each symbol's train rows precede its test rows
    for sym in df["symbol"].unique():
        m = (df["symbol"] == sym).to_numpy()
        assert ts[m & te].min() - ts[m & tr].max() >= H8


def test_boundaries_reject_bad_input():
    with pytest.raises(ValueError):
        tm.compute_time_boundaries([])
    with pytest.raises(ValueError):
        tm.compute_time_boundaries([T0, np.nan])


def test_train_and_eval_requires_timestamps():
    X = pd.DataFrame(np.zeros((50, 2)), columns=["a", "b"])
    with pytest.raises(TypeError):
        tm._train_and_eval(X, np.zeros(50), ["a", "b"], "T")      # no timestamps kw
    with pytest.raises(ValueError):
        tm._train_and_eval(X, np.zeros(50), ["a", "b"], "T", timestamps=np.arange(49.0))
    with pytest.raises(ValueError):
        tm._train_and_eval(X, np.zeros(50), ["a", "b"], "T", timestamps=np.full(50, np.nan))


def test_train_and_eval_row_order_irrelevant_and_periods_embargoed(monkeypatch):
    monkeypatch.setattr(tm, "_make_model", _fast_model)
    df = _training_df(200)
    feats = list(FEATURE_ORDER)

    def run(d):
        X, y, f = tm._prepare(d)
        return tm._train_and_eval(X, y, f, "T", timestamps=d["timestamp"].to_numpy())[2]

    m_sorted = run(df.sort_values("timestamp"))
    m_shuf = run(df.sample(frac=1.0, random_state=11))
    for k in ("threshold", "accuracy", "precision", "recall", "f1_score", "train_samples",
              "val_samples", "test_samples", "split_boundaries", "embargo_dropped",
              "train_period", "val_period", "test_period"):
        assert m_sorted[k] == m_shuf[k], k
    iso = pd.Timestamp
    assert iso(m_shuf["val_period"][0]) - iso(m_shuf["train_period"][1]) >= pd.Timedelta(hours=8)
    assert iso(m_shuf["test_period"][0]) - iso(m_shuf["val_period"][1]) >= pd.Timedelta(hours=8)
    assert m_shuf["embargo_seconds"] >= H8
    assert feats == m_shuf["features"]


def test_trainer_main_same_global_split_for_symbols_and_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(tm, "_make_model", _fast_model)
    calls = []
    real = tm._train_and_eval

    def spy(X, y, features, label, *a, **k):
        res = real(X, y, features, label, *a, **k)
        calls.append((label, k["boundaries"], np.asarray(k["timestamps"]).copy(), res[2]))
        return res

    monkeypatch.setattr(tm, "_train_and_eval", spy)
    csv = tmp_path / "train.csv"
    _training_df(200).sample(frac=1.0, random_state=5).to_csv(csv, index=False)   # unsorted file
    models = tmp_path / "models"
    assert tm.main([str(csv), "--models-dir", str(models)]) == 0

    labels = [c[0] for c in calls]
    assert set(labels) == {"XAUUSD", "EURUSD", "NAS100", "FALLBACK"} and labels[-1] == "FALLBACK"
    bounds = {c[1] for c in calls}
    assert len(bounds) == 1                                    # one global split for all models
    for label, b, ts, metrics in calls:
        assert np.all(np.diff(ts) >= 0)                        # handed over in time order
        assert metrics["split_boundaries"] == {"val_start": b[0], "test_start": b[1]}
        assert pd.Timestamp(metrics["test_period"][0]) - pd.Timestamp(metrics["val_period"][1]) \
            >= pd.Timedelta(hours=8)
    assert (models / "xauusd_model.pkl").exists()
    assert len(list(models.glob("*.pkl"))) == 4


def _write_invalid(tmp_path, mutate):
    df = _training_df(60)
    df["outcome"] = df["outcome"].astype(object)
    df = mutate(df)
    p = tmp_path / "bad.csv"
    df.to_csv(p, index=False)
    return p


@pytest.mark.parametrize("name, mutate", [
    ("nan_feature", lambda d: d.assign(**{FEATURE_ORDER[5]: d[FEATURE_ORDER[5]].where(d.index != 4)})),
    ("duplicate", lambda d: pd.concat([d, d.iloc[[3]]], ignore_index=True)),
    ("unknown_symbol", lambda d: d.assign(symbol=d["symbol"].where(d.index != 2, "BTCUSD"))),
    ("timeout_label", lambda d: d.assign(outcome=d["outcome"].where(d.index != 1, -1))),
    ("ambiguous_label", lambda d: d.assign(outcome=d["outcome"].where(d.index != 1, -2))),
    ("missing_column", lambda d: d.drop(columns=["timestamp"])),
    ("bad_timestamp", lambda d: d.assign(timestamp=d["timestamp"].where(d.index != 0, 12345.0))),
])
def test_trainer_main_rejects_invalid_csv_and_writes_nothing(monkeypatch, tmp_path, name, mutate):
    monkeypatch.setattr(tm, "_make_model", _fast_model)
    p = _write_invalid(tmp_path, mutate)
    models = tmp_path / "models"
    assert tm.main([str(p), "--models-dir", str(models)]) == 2, name
    assert not models.exists() or not any(models.iterdir())


# ================================================================ 4. CSV validation
def test_history_csv_clean_passes():
    df = _history(30, 900)
    assert validate_history_csv(df, "XAUUSD", 900, "x", expected_symbol="XAUUSD", now=NOW) is df


@pytest.mark.parametrize("mutate, expect", [
    (lambda d: d.drop(columns=["close"]), "missing required column"),
    (lambda d: d.iloc[0:0], "no rows"),
    (lambda d: d.assign(close=d["close"].where(d.index != 3)), "missing value"),
    (lambda d: d.assign(time=d["time"].where(d.index != 4, d["time"][3])), "duplicate timestamp"),
    (lambda d: d.iloc[[0, 2, 1, 3]].reset_index(drop=True), "not chronological"),
    (lambda d: d.assign(time=d["time"] + 30), "not aligned"),
    (lambda d: d.assign(time=d["time"] / 1000), "outside"),
    (lambda d: d.assign(high=d["high"].where(d.index != 2, 1.0)), "OHLC"),
    (lambda d: d.assign(symbol="EURUSD"), "symbol identity"),
])
def test_history_csv_failures(mutate, expect):
    df = mutate(_history(30, 900))
    with pytest.raises(DataValidationError, match=expect):
        validate_history_csv(df, "XAUUSD", 900, "src", now=NOW)


def test_history_csv_file_symbol_mismatch():
    with pytest.raises(DataValidationError, match="symbol identity"):
        validate_history_csv(_history(30, 900), "EURUSD", 900, "src", expected_symbol="XAUUSD", now=NOW)


def test_load_history_csv_uses_file_name_symbol(tmp_path):
    p = tmp_path / "EURUSD_M15.csv"
    _history(30, 900).to_csv(p, index=False)
    with pytest.raises(DataValidationError, match="symbol identity"):
        ctd.load_history_csv(p, "XAUUSD", 900)
    assert len(ctd.load_history_csv(p, "EURUSD", 900)) == 30


def test_training_csv_validation(config):
    syms = config["symbols"].keys()
    df = _training_df(30)
    assert validate_training_csv(df, FEATURE_ORDER, syms, "ok", now=NOW) == []
    notes = validate_training_csv(df.iloc[::-1], FEATURE_ORDER, syms, "rev", now=NOW)
    assert notes and all("out of chronological order" in n for n in notes)

    bad = df.copy()
    bad["outcome"] = bad["outcome"].astype(float)
    bad.loc[0, "symbol"] = ""
    bad.loc[1, "symbol"] = "BTCUSD"
    bad.loc[2, "timestamp"] = np.nan
    bad.loc[3, "outcome"] = -1
    bad.loc[4, FEATURE_ORDER[0]] = np.inf
    bad = pd.concat([bad, bad.iloc[[10]]], ignore_index=True)
    with pytest.raises(DataValidationError) as ei:
        validate_training_csv(bad, FEATURE_ORDER, syms, "bad", now=NOW)
    msg = str(ei.value)
    for part in ("empty value", "not in config ['BTCUSD']", "'timestamp': 1 missing",
                 "not in {0, 1}", "infinite value", "duplicate (symbol, timestamp)"):
        assert part in msg, part


# ================================================================ timeout / ambiguous counting
class _Lvl:
    def __init__(self, p):
        self.price = p


class _Setup:
    entry, direction = 100.0, 1
    stoploss, takeprofit = _Lvl(99.0), _Lvl(102.0)


class _Engine:
    def killzone_blocks(self, t):
        return False

    def build_features(self, setup):
        return {f: 0.0 for f in FEATURE_ORDER}


def test_timeout_and_ambiguous_counted_never_labelled(config, monkeypatch):
    n1m = 15 * 400
    t0 = T0
    df_1m = _history(n1m, 60, t0)
    df_15m = _history(400, 900, t0)
    df_1h = _history(100, 3600, t0)
    monkeypatch.setattr(ctd, "evaluate_at", lambda *a, **k: (_Setup(), None, a[5]))
    seq = [1, 0, -1, ctd.AMBIGUOUS]
    it = iter(range(10 ** 6))
    monkeypatch.setattr(ctd, "_simulate_outcome", lambda *a, **k: seq[next(it) % 4])

    st = ctd.new_symbol_stats()
    samples = ctd.collect_for_symbol(_Engine(), "XAUUSD", "XAUUSD", df_1h, df_15m, df_1m, config,
                                     stride=2, clock_mode="utc", stats=st)
    assert st["eligible"] > 8
    assert st["timeout"] > 0 and st["ambiguous"] > 0
    assert st["tp"] + st["sl"] == st["samples"] == len(samples)
    assert st["samples"] + st["timeout"] + st["ambiguous"] + st["short_future"] == st["eligible"]
    assert {s["outcome"] for s in samples} <= {0, 1}
    summary = ctd.summarize_stats({"XAUUSD": st})
    assert summary["totals"]["timeout"] == st["timeout"]
    assert summary["totals"]["ambiguous"] == st["ambiguous"]
    assert "not labelled" in summary["note"]
