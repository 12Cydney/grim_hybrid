# GRIM HYBRID: Stage 1 Sign-off Report (DRAFT)

**Status: NOT SIGNED OFF. Four verification items pending on the owner's machine.**
**Scope:** Stage 1 (train/live parity + safe model decisions) and the accepted correction pass.
**Base:** `12Cydney/grim_hybrid` @ `37535db` + `grim_stage1_cumulative.patch`. Not merged, not pushed.

---

## 1. Approved decisions (owner review, 2026-12-03)

| # | Decision | Implemented as |
|---|---|---|
| D1 | Zero spread remains accepted | `_validated_spread`: 0 passed through unchanged; tested |
| D2 | Missing or invalid spread must HOLD | missing / null / non-numeric / bool / negative / NaN / ±inf → HOLD; tested |
| D3 | `min_confidence: 0.65` is the sole confidence threshold | `use_model_threshold: false`; missing key also means false; tested |
| D4 | Model-file thresholds must not override config | stricter and looser pack thresholds both ignored; tested |
| D5 | Decision timestamp = newest closed M1 bar | `prepare_setup`: `decision_ts = last M1 open + 60` |
| D6 | VALIDATED needs a genuine evidence-backed marker | `is_validated()` requires `validation.status == "VALIDATED"`; nothing writes it yet. **Producing the evidence is future work, not Stage 1.** |
| D7 | Unvalidated symbol model must HOLD, not fall back | `ModelRegistry.select()`; tested |
| D8 | Stale bar history must HOLD | `parity.check_window`; tested for H1/M15/M1 |

## 2. Verified in the sandbox

| Item | Result |
|---|---|
| Full Python suite | **130 passed, 0 failed, 4 skipped** (skips need local `.pkl` packs) |
| Code-path parity, **synthetic data only** | 1,728 decisions + 30-day eligible-setup sweep: identical gate outcome and 73-feature vector, collector vs live server (Python EA emulator). **Not evidence of real-market correctness.** |
| Fail-closed scenarios | 47 tests: no model, unvalidated model or fallback, schema / missing / non-finite features, prediction errors, bad or stale data, engine error, invalid SL/TP, spread matrix, threshold authority |
| Real TCP server subprocess | `test_tcp_server_ping_and_analyze` PASSED over a real socket (plain TCP; the server does not use ZMQ) |
| Patch integrity | Working tree == reviewed cumulative patch; applies cleanly to `37535db` |
| Untouched files (git) | engine, sessions, all detection modules, stoploss, takeprofit, trade_score, risk/, trainer/, `history_dump.mq5`, `data/`, `models/` |
| Config | Only `history` (added), `allow_fallback_trading: false` (added), `use_model_threshold` true→false, `auto_fallback_to_global` and `low_confidence_threshold` (removed). `min_confidence` = 0.65 unchanged. Thresholds, sessions, entry filters, direction, weights, min_setup_score and risk unchanged. |

## 3. Pending verification (owner's machine)

| # | Item | Status | Evidence required |
|---|---|---|---|
| V1 | EA compiles in MetaEditor (0 errors; warnings no worse than original) | **PENDING** | Errors-tab output for new + original EA |
| V2 | Real XGBoost packs load and predict through server `_predict` | **PENDING** | `check_models.py` + `verify_stage1_local.py models` = PASS |
| V3 | Four local-model tests pass | **PENDING** | pytest log: 134 passed, 0 skipped, 0 failed |
| V4 | Real EA ↔ server integration, HOLD-only, no data faults | **PENDING** | `verify_stage1_local.py decisions` = PASS, ≥ 1 `NO_MODEL` row in a killzone, no orders |

## 4. Known limitations carried forward (not Stage 1 blockers)
- **No model can trade** until a later stage produces evidence-backed VALIDATED packs (D6). Intended.
- **Existing packs** were trained on 60/60/30 windows and the synthetic dataset. Even if V2 passes (the code path works), they are not valid for the 100/100/100 features and must not be marked VALIDATED.
- **Broker clock rule vs real offset** (audit H10): deferred; the server warns on mismatch.
- **Decision cadence** (audit M2): live evaluates every 20 s; training samples at 15m closes. Deferred.
- **Stale-window HOLDs** in thin minutes (D8): expected to be rare; V4 measures the rate.
- All other Phase 1 audit findings (C1, C2, H1–H9, M1–M11) remain open by design.

## 5. Remaining blockers to sign-off
1. V1 EA compilation.
2. V2 real XGBoost loading and prediction.
3. V3 four local-model tests.
4. V4 real EA-to-server integration.

---
*Final sign-off will be issued only after V1–V4 evidence is received and checked. Any failure will be listed here with its exact output.*
