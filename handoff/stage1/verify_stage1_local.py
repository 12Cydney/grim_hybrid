#!/usr/bin/env python3
"""
verify_stage1_local.py  -  GRIM HYBRID Stage 1 local verification (READ-ONLY)

Not part of the repo patch. Run it on YOUR machine, from anywhere:

  python verify_stage1_local.py models    --repo C:\\path\\to\\grim_hybrid_repo
  python verify_stage1_local.py decisions --repo C:\\path\\to\\grim_hybrid_repo [--since 2026-12-04]

  models     Checklist item 2: loads every real model pack (incl. XGBoost) with the
             server's own loader, builds ONE engine feature vector, and calls the
             server's own _predict() on each pack. Confirms load, schema, finite
             probabilities, that every pack is still UNVALIDATED (=> live HOLD),
             and that the pack threshold is ignored (config 0.65 rules).
  decisions  Checklist item 4: audits the server decision logs written while the
             real EA was connected. Every action must be HOLD with a reason;
             flags data/parity faults.

Safety: no training, no data export, no network, no orders. It writes nothing
(ModelRegistry only creates models/ if that folder is missing). The feature
vector comes from a seeded synthetic series: it proves the prediction CODE PATH
on real packs, not prediction quality.

Exit code: 0 = PASS, 1 = FAIL (details printed).
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import platform
import re
import sys
from collections import Counter
from pathlib import Path


def _setup_paths(repo: str) -> Path:
    root = Path(repo).resolve()
    pkg = root / "grim_hybrid" if (root / "grim_hybrid" / "config.yaml").exists() else root
    if not (pkg / "config.yaml").exists():
        sys.exit(f"FAIL: cannot find grim_hybrid/config.yaml under {root}")
    sys.path.insert(0, str(pkg))
    return pkg


# ------------------------------------------------------------------ item 2
def _synthetic_eligible_features(config):
    """One eligible setup from a seeded broker-clock series (same generator
    as tests/test_stage1_parity.py)."""
    import numpy as np
    import pandas as pd
    from strategy_engine import StrategyEngine
    from strategy_engine.sessions import broker_to_utc
    from collector.collect_training_data import evaluate_at, TF_15M

    epoch, days, base, digits = 1_704_672_000, 36, 2000.0, 2
    rng = np.random.default_rng(21)
    n = 1440 * days
    t = epoch + np.arange(n) * 60
    steps = rng.normal(0, base * 0.0007, n)
    steps[rng.choice(n, n // 60, replace=False)] *= 6.0
    close = base + np.cumsum(steps)
    open_ = np.r_[base, close[:-1]]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, base * 0.0004, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, base * 0.0004, n))
    m1 = pd.DataFrame({"time": t.astype(float), "open": open_, "high": high, "low": low,
                       "close": close, "tick_volume": rng.integers(50, 500, n)})
    for c in ("open", "high", "low", "close"):
        m1[c] = m1[c].round(digits)
    m1["high"] = m1[["open", "high", "close"]].max(axis=1)
    m1["low"] = m1[["open", "low", "close"]].min(axis=1)

    def agg(sec):
        g = (m1["time"] // sec) * sec
        o = m1.groupby(g).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                              close=("close", "last"), tick_volume=("tick_volume", "sum")).reset_index()
        o["time"] = o["time"].astype(float)
        return o[["time", "open", "high", "low", "close", "tick_volume"]]

    h1, m15 = agg(3600), agg(900)
    eng = StrategyEngine(config)
    for dt in (m15["time"].to_numpy() + TF_15M):
        dt = float(dt)
        if dt < epoch + 5 * 86400 or eng.killzone_blocks(broker_to_utc(dt, config)):
            continue
        setup, reason, _ = evaluate_at(eng, "XAUUSD", h1, m15, m1, dt, config)
        if reason == "":
            return eng.build_features(setup)
    raise RuntimeError("no eligible synthetic setup found")


def _pins(pkg: Path) -> dict:
    pins = {}
    req = (pkg / "requirements.txt").read_text() if (pkg / "requirements.txt").exists() else ""
    for line in req.splitlines():
        m = re.match(r"\s*([A-Za-z0-9_\-]+)\s*==\s*([^\s#]+)", line)
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


def cmd_models(pkg: Path) -> int:
    from strategy_engine.utils import load_config
    from strategy_engine.feature_builder import FEATURE_ORDER
    from server.silver_bullet_server import (ModelRegistry, _predict, decision_threshold,
                                             is_validated, runtime_versions, format_status_table)
    fails, warns = [], []
    cfg = load_config(pkg / "config.yaml")

    print("== Environment ==")
    rv = runtime_versions()
    print(f"python {platform.python_version()} | sklearn {rv['sklearn']} | xgboost {rv['xgboost']}")
    for lib, want in _pins(pkg).items():
        have = rv.get(lib.replace("scikit-learn", "sklearn"))
        if lib in ("scikit-learn", "xgboost"):
            ok = have == want
            print(f"  pin {lib}=={want}: installed {have} -> {'OK' if ok else 'MISMATCH'}")
            if not ok:
                fails.append(f"{lib} installed {have}, requirements pin {want}")
    if rv["xgboost"] is None:
        fails.append("xgboost not installed - the XGBoost path cannot be verified")

    print("\n== Config authority ==")
    mc = cfg["models"]
    print(f"  min_confidence={mc['min_confidence']} use_model_threshold={mc.get('use_model_threshold')} "
          f"allow_fallback_trading={mc.get('allow_fallback_trading')}")
    if mc.get("use_model_threshold") is not False or mc["min_confidence"] != 0.65:
        fails.append("config: expected use_model_threshold false and min_confidence 0.65")
    if mc.get("allow_fallback_trading") is not False:
        fails.append("config: allow_fallback_trading must be false")

    print("\n== Packs (server loader) ==")
    reg = ModelRegistry(cfg, verbose=False)
    print(format_status_table(reg.status))
    packs = [(k, p) for k, p in reg.models.items()]
    if reg.fallback is not None:
        packs.append(("FALLBACK", reg.fallback))
    for r in reg.status:
        if r["status"] != "REACHED":
            fails.append(f"{r['name']}: {r['status']} {r.get('error') or ''}".strip())
    if not packs:
        print("No packs loaded.")
        return _verdict(fails + ["no model packs loaded"], warns)

    print("\n== Prediction through server _predict() (synthetic feature vector) ==")
    feats = _synthetic_eligible_features(cfg)
    print(f"  feature vector: {len(feats)} features, all finite: "
          f"{all(math.isfinite(v) for v in feats.values())}")
    for name, p in packs:
        model = p.get("model")
        kind = type(model).__module__.split(".")[0] + "." + type(model).__name__
        schema = p.get("features")
        schema_ok = isinstance(schema, (list, tuple)) and list(schema) == list(FEATURE_ORDER)
        thr = decision_threshold(cfg, p)
        line = f"  {name:<9} {kind:<38} schema={'OK' if schema_ok else 'DIFFERS'}"
        line += f" validated={is_validated(p)} pack_thr={p.get('threshold')} applied_thr={thr}"
        try:
            pred, conf = _predict(p, feats)
            line += f" -> pred={pred} p(TP)={conf:.4f} OK"
        except Exception as e:                       # reported, never hidden
            line += f" -> ERROR {type(e).__name__}: {e}"
            fails.append(f"{name}: _predict raised {type(e).__name__}: {e}")
        print(line)
        if not schema_ok:
            fails.append(f"{name}: feature schema differs from FEATURE_ORDER (live would HOLD FEATURE_ERROR)")
        if is_validated(p):
            warns.append(f"{name}: pack is marked VALIDATED - confirm the evidence before any live use")
        if thr != cfg["models"]["min_confidence"]:
            fails.append(f"{name}: applied threshold {thr} is not config min_confidence")
        if "xgboost" not in kind.lower():
            warns.append(f"{name}: model is {kind}, not XGBoost")
    return _verdict(fails, warns)


# ------------------------------------------------------------------ item 4
FORBIDDEN = [
    (r"^Missing spread$|^Invalid spread|^Non-finite spread|^Negative spread", "spread not sent correctly by EA"),
    (r"^Incomplete (H1|M15|M1) history", "EA did not send 100 closed bars"),
    (r"bar times not strictly increasing", "EA bar order/duplicates"),
    (r"last bar not closed", "EA sent a forming bar"),
    (r"^Bad market data", "malformed payload"),
    (r"^Engine error", "engine exception"),
    (r"^Feature (error|build error)", "feature schema/build problem"),
    (r"^Prediction error", "model call failed"),
]


def cmd_decisions(pkg: Path, since: str | None, files: list[str] | None) -> int:
    from strategy_engine.utils import load_config
    cfg = load_config(pkg / "config.yaml")
    logs = pkg / cfg["paths"].get("logs_dir", "logs")
    paths = files or sorted(glob.glob(str(logs / "decisions_*.csv")))
    if since:
        tag = since.replace("-", "")
        paths = [p for p in paths if Path(p).stem.split("_")[-1] >= tag]
    if not paths:
        return _verdict([f"no decision logs found in {logs}"], [])
    rows = []
    for p in paths:
        with open(p, newline="") as fh:
            rows += list(csv.DictReader(fh))
    print(f"files: {len(paths)}  rows: {len(rows)}")
    fails, warns = [], []
    actions = Counter(r["action"] for r in rows)
    methods = Counter(r["method"] for r in rows)
    reasons = Counter(r["hold_reason"] for r in rows)
    symbols = Counter(r["symbol"] for r in rows)
    print("actions:", dict(actions))
    print("methods:", dict(methods))
    print("symbols:", dict(symbols))
    print("top hold reasons:")
    for k, v in reasons.most_common(15):
        print(f"  {v:>6}  {k or '<EMPTY>'}")

    trades = [r for r in rows if r["action"] in ("BUY", "SELL")]
    if trades:
        fails.append(f"{len(trades)} BUY/SELL decisions - impossible with no VALIDATED model; investigate")
    empty = [r for r in rows if r["action"] == "HOLD" and not r["hold_reason"].strip()]
    if empty:
        fails.append(f"{len(empty)} HOLD rows without a reason")
    for pat, why in FORBIDDEN:
        n = sum(1 for r in rows if re.search(pat, r["hold_reason"]))
        if n:
            fails.append(f"{n} rows match '{pat}' ({why})")
    stale = sum(1 for r in rows if r["hold_reason"].startswith("Stale "))
    rate = stale / max(1, len(rows))
    print(f"stale-window HOLDs: {stale} ({rate:.1%})")
    if rate > 0.05:
        fails.append(f"stale-window HOLD rate {rate:.1%} > 5% - EA/server clock or bar timing problem")
    elif stale:
        warns.append(f"{stale} stale-window HOLDs (thin minutes); acceptable below 5%")
    nm = methods.get("NO_MODEL", 0)
    if nm == 0:
        warns.append("no NO_MODEL rows: no setup passed the engine gate during the run "
                     "(run through a killzone to exercise the model gate)")
    if methods.get("ML", 0):
        fails.append("ML method rows present - a model scored live; no pack should be VALIDATED")
    return _verdict(fails, warns)


def _verdict(fails, warns) -> int:
    print()
    for w in warns:
        print("WARN:", w)
    for f in fails:
        print("FAIL:", f)
    print("RESULT:", "PASS" if not fails else "FAIL")
    return 0 if not fails else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GRIM HYBRID Stage 1 local verification (read-only)")
    ap.add_argument("command", choices=["models", "decisions"])
    ap.add_argument("--repo", default=os.getcwd(), help="repo root (folder containing grim_hybrid/)")
    ap.add_argument("--since", default=None, help="decisions: only logs on/after YYYY-MM-DD")
    ap.add_argument("--files", nargs="*", default=None, help="decisions: explicit CSV files")
    a = ap.parse_args(argv)
    pkg = _setup_paths(a.repo)
    if a.command == "models":
        return cmd_models(pkg)
    return cmd_decisions(pkg, a.since, a.files)


if __name__ == "__main__":
    sys.exit(main())
