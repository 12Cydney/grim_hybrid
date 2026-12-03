# STAGE 1 RECOVERY REPORT

**Project:** GRIM HYBRID (`12Cydney/grim_hybrid`)
**Stage:** Phase 1 / Stage 1: train/live parity and safe model decisions (+ accepted corrections)
**Branch:** `stage1-handoff` (based on `main` @ `37535dba91f046a1565250bd150c94b2174e8c28`)
**Status:** Code complete, provisionally accepted by the owner. **Final sign-off pending V1–V4** (§6). **Not merged to main.**

## 1. Commits on `stage1-handoff`

| Commit | Content | Byte-identical to |
|---|---|---|
| `853233668e991d3fa773802eaade2a0a64a0e648` | Stage 1: train/live parity and fail-closed model decisions | `handoff/stage1/patches/grim_stage1.patch` |
| `7cb83e51d8a3f05d98bc710e8fee4db37eef0e9f` | Stage 1 corrections: config threshold authority, fail-closed spread | `handoff/stage1/patches/grim_stage1_corrections.patch` |
| *(next commit)* | Handoff package: this report, master handoff, `CLAUDE.md`, `handoff/stage1/` | — |

`git diff 37535db 7cb83e5` is byte-identical to `handoff/stage1/patches/grim_stage1_cumulative.patch`. This was checked with `cmp` when the commits were made.

## 2. Owner decisions in force (review of 2026-12-03)

| # | Decision | Where |
|---|---|---|
| D1 | Zero spread accepted (passed through unchanged) | `server/silver_bullet_server.py::_validated_spread` |
| D2 | Missing/invalid spread → HOLD (missing, null, non-numeric, bool, negative, NaN, ±inf) | same |
| D3 | `models.min_confidence: 0.65` is the sole confidence threshold | `config.yaml`, `decision_threshold` |
| D4 | Model-file thresholds never override config (`use_model_threshold: false`; missing key = false) | same |
| D5 | Decision timestamp = close of the newest closed M1 bar | `Orchestrator.prepare_setup` |
| D6 | A model may trade only with an evidence-backed `validation.status == "VALIDATED"` marker. **Nothing writes it yet** (future validation stage). | `is_validated`, `ModelRegistry.select` |
| D7 | Unvalidated symbol-specific model → HOLD (no fall-back to the global model) | `ModelRegistry.select` |
| D8 | Stale/incomplete/unsorted bar history → HOLD | `strategy_engine/parity.py::check_window` |

Also in force: fallback trading disabled (`allow_fallback_trading: false`); no score-only trading; no max-raw-confidence model switching; EA has no confidence gate of its own.

## 3. What was implemented

**Parity (train = live)**
- `config.yaml` `history: {bars_h1: 100, bars_m15: 100, bars_m1: 100}`, equal to what the EA sends (`GetOHLCArray(…, 100)`).
- New `strategy_engine/parity.py`: `history_lengths`, `check_window(s)` (exact count, strictly increasing, all closed, newest bar = latest close), `eligibility_reason` (engine-valid + positive SL/TP).
- Collector: `evaluate_at()` uses those windows and that rule; `closed_slices` defaults 100/100/100.
- Server: `prepare_setup()` uses the same rules. A longer payload is trimmed to the newest 100 bars; a shorter one HOLDs.
- Session end-boundary flip fixed by D5.

**Fail-closed server**
- Every non-trade path goes through `_hold()` with a mandatory reason, which is printed and written to the decision CSV.
- Methods: `ENGINE` (data/setup gate), `NO_MODEL`, `FEATURE_ERROR`, `PREDICTION_ERROR`, `ML`. `SCORE_ONLY` and `ML_FALLBACK` removed.
- `_predict`: pack must carry a feature schema identical to `FEATURE_ORDER`; features present and finite; output a finite 2-class probability. No zero-fill.
- `feature_builder.build_features` raises instead of zero-filling. (It never fired before, so feature values are unchanged.)
- Ping adds `validated_models`, `fallback_validated` and `fallback_trading_allowed` (additive).
- Response adds `decision_threshold` (additive).

**EA (`mt5/GrimHybridEA_ZMQ.mq5`)**
- Removed `input double InpMinConfidence` and the `confidence >= InpMinConfidence` entry condition.
- Kept: `InpMaxSpread` skip, entry cooldown, one-position rule, server SL/TP, server risk_pct. **Not yet compiled** (V1).

**Not changed** (verified with git): `engine.py`, `sessions.py`, every detector module, `stoploss.py`, `takeprofit.py`, `trade_score.py`, `risk/`, `trainer/`, `mt5/history_dump.mq5`, `data/`, `models/`. Config sections `thresholds`, `sessions`, `entry_filters`, `direction`, `score_weights`, `min_setup_score` and `risk` are unchanged.

## 4. Files changed (relative to `37535db`)

| File | Status |
|---|---|
| `grim_hybrid/GUIDE.md` | modified (docs for removed EA input / new methods) |
| `grim_hybrid/collector/collect_training_data.py` | modified |
| `grim_hybrid/config.yaml` | modified (`history`, model policy keys) |
| `grim_hybrid/mt5/GrimHybridEA_ZMQ.mq5` | modified (confidence gate removed) |
| `grim_hybrid/server/silver_bullet_server.py` | modified |
| `grim_hybrid/strategy_engine/feature_builder.py` | modified (no zero-fill) |
| `grim_hybrid/strategy_engine/parity.py` | **new** |
| `grim_hybrid/tests/conftest.py` | modified (12-day + 40-day fixtures) |
| `grim_hybrid/tests/test_end_to_end.py` | modified (`spread` in TCP request) |
| `grim_hybrid/tests/test_review_fixes.py` | modified (threshold authority; stride/risk tests use canonical windows; spread) |
| `grim_hybrid/tests/test_stage1_fail_closed.py` | **new** (47 tests) |
| `grim_hybrid/tests/test_stage1_parity.py` | **new** (11 tests) |

Handoff-only additions (no runtime effect): `GRIM_HYBRID_MASTER_HANDOFF.md`, `STAGE1_RECOVERY_REPORT.md`, `CLAUDE.md`, `handoff/stage1/**`.

## 5. Test results

| Run | Environment | Result |
|---|---|---|
| Baseline `37535db` (before Stage 1) | sandbox | 72 passed, 4 skipped |
| Stage 1 | sandbox | 115 passed, 4 skipped, 0 failed |
| Stage 1 + corrections | sandbox | 130 passed, 4 skipped, 0 failed |
| **Branch `stage1-handoff` @ `7cb83e5`** | sandbox | **130 passed, 4 skipped, 0 failed** (`handoff/stage1/test_results/stage1_branch_test_results.txt`) |

**Skipped (all 4 need local `.pkl` packs, untracked):**
- `test_model_status.py::test_shipped_models_reached_and_match_pinned_versions`
- `test_model_status.py::test_missing_and_failed_reported`
- `test_model_status.py::test_ping_backwards_compatible_and_extended`
- `test_model_status.py::test_check_models_script_exit_code`

**Sandbox limitations:**
- xgboost **not installed** (package installs blocked), so the XGBoost path is untested.
- scikit-learn 1.9.1 instead of the pinned 1.9.0.
- pytz 2025.2 loaded from a gcloud SDK copy via `PYTHONPATH`.

**Genuinely exercised integration:** `test_end_to_end.py::test_tcp_server_ping_and_analyze` starts the real server subprocess and talks over a TCP socket. PASSED.

**Parity evidence scope:** the 1,728 decision comparisons and the 30-day eligible-setup sweep show **code-path parity on synthetic data only** (a seeded random walk; the EA is a Python emulator of the MQL5 request code). They say nothing about real-market correctness, broker feeds, profitability or model quality.

**Failures met during implementation (all resolved, none hidden):**
- Stride test produced 0 samples on the 5-day fixture → it now uses a 40-day fixture.
- Risk test had turned into a silent skip → it now searches for an eligible setup and uses a validated stub.
- Parity at +20 s showed session end-boundary flips → fixed by D5.
- One over-specific assertion on killzone hold text → it now asserts the outcome.
- Existing tests now send `spread` so they still reach the engine.

## 6. Outstanding verification (blocks final sign-off)

All four need the owner's Windows machine. The procedure, pass criteria and what to send back are in `handoff/stage1/GRIM_STAGE1_VERIFICATION_CHECKLIST.md`. The read-only helper is `handoff/stage1/verify_stage1_local.py`.

| # | Item | Status |
|---|---|---|
| V1 | Compile `GrimHybridEA_ZMQ.mq5` in MetaEditor: 0 errors; warnings no worse than the original | **PENDING** |
| V2 | Real XGBoost packs load and predict through server `_predict` (`check_models.py` + `verify_stage1_local.py models`) | **PENDING** |
| V3 | 4 local-model tests pass (expect 134 passed, 0 skipped) | **PENDING** |
| V4 | Real EA ↔ server on a demo login with Algo Trading OFF: HOLD-only, ≥ 1 `NO_MODEL` in a killzone, no data/spread faults, stale HOLDs ≤ 5%, no orders | **PENDING** |

Known limitations carried forward (not Stage 1 blockers): broker clock rule vs real offset (H10); 20 s live cadence vs 15m training sampling (M2); existing packs trained on pre-Stage-1 windows and synthetic data (never mark them VALIDATED); all other audit findings open by design.

## 7. Restore and check

See `GRIM_HYBRID_MASTER_HANDOFF.md` §8. Quick check after restoring:
```bash
git log --oneline -4
git diff 37535db 7cb83e5 > /tmp/x.patch && cmp /tmp/x.patch handoff/stage1/patches/grim_stage1_cumulative.patch && echo OK
sha256sum -c handoff/stage1/MANIFEST.sha256
cd grim_hybrid && python -m pytest tests -rs -q
```
