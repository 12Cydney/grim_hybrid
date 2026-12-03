# GRIM HYBRID: Stage 1 Implementation Report

**Stage:** 1 — Train/live parity and safe model decisions
**Base:** `12Cydney/grim_hybrid` @ `37535db` (local clone; nothing pushed)
**Status:** Complete. **Stopped for review.** No other audit findings were started.

Deliverables in this hand-off:
- `grim_stage1.patch`: all changes as one git patch (verified: `git apply --check` succeeds on a clean HEAD).
- `grim_stage1_files.zip`: the 11 changed or new files at their repo paths.
- `stage1_test_results.txt`: full verbose pytest log of the final run.
- this report.

---

## 1. Restrictions respected

| Restriction | How it was kept |
|---|---|
| No ICT rule, entry filter, SL, TP or risk-limit changes | No edits to `engine.py`, `liquidity.py`, `fvg.py`, `order_blocks.py`, `market_structure.py`, `displacement.py`, `premium_discount.py`, `volatility.py`, `sessions.py`, `stoploss.py`, `takeprofit.py`, `trade_score.py`, `risk/`. `config.yaml` sections `thresholds`, `entry_filters`, `direction`, `weights`, `min_setup_score`, `risk` unchanged (diff in §3). |
| ATR / MSS formulas not changed | Unchanged. Parity was achieved by giving both paths the same 100/100/100 windows, not by editing formulas. |
| Synthetic dataset not deleted or overwritten | `data/training/training_data.csv` blob unchanged (git status clean for `data/`). |
| No model training | No trainer run, nothing written to `models/` (clean). New tests use stub model objects. See the note in §7 on two **pre-existing** tests that fit toy sklearn models on random numbers. |
| No historical export, no live account, no orders | None. `history_dump.mq5` untouched. No MT5 or network connection. |

---

## 2. Files changed

| File | Change |
|---|---|
| `strategy_engine/parity.py` **(new)** | Single source of truth shared by collector and server: `history_lengths(config)`, `check_window(s)` (exact count, strictly increasing times, all closed, newest bar is the latest close), `eligibility_reason(setup)` (engine-valid + positive SL and TP). |
| `config.yaml` | Added `history: {bars_h1: 100, bars_m15: 100, bars_m1: 100}`. In `models`: removed `auto_fallback_to_global` and `low_confidence_threshold`; added `allow_fallback_trading: false`; comments documenting server confidence authority. |
| `collector/collect_training_data.py` | `closed_slices` defaults 60/60/30 → 100/100/100. New `evaluate_at(...)` (collector view of one decision, used by `collect_for_symbol` and by the parity tests). Loop uses config lengths + shared window and eligibility checks; `min_ctx` derived from config. Label logic unchanged. |
| `server/silver_bullet_server.py` | New `prepare_setup(req)` (same windows/eligibility as collector). Fail-closed `ModelRegistry.select()`, `is_validated()`, strict `_predict()` with `ModelInputError`, `_hold()` helper. Removed score-only trading and max-confidence fallback switching. Response gains `decision_threshold`; ping gains `validated_models`, `fallback_validated`, `fallback_trading_allowed` (additive). Decision timestamp = close of newest closed 1m bar (see §5.1). |
| `strategy_engine/feature_builder.py` | The "safety net" that zero-filled missing feature keys now raises `KeyError` listing them. It never fired before, so current feature values are unchanged. |
| `mt5/GrimHybridEA_ZMQ.mq5` | Removed `input double InpMinConfidence` and the `confidence >= InpMinConfidence` entry condition. Kept: spread check, entry cooldown, one-position rule, server risk sizing, server SL/TP. **Not compiled here** (no MetaEditor) — compile with F7 before use. |
| `GUIDE.md` | Updated the sections that described `InpMinConfidence`, `SCORE_ONLY` and `ML_FALLBACK`. |
| `tests/test_stage1_parity.py` **(new)** | Train/live parity tests (§4). |
| `tests/test_stage1_fail_closed.py` **(new)** | Fail-closed tests (§5). |
| `tests/conftest.py` | Shared `synthetic_market` fixture 5 → 12 days (needed after 100-bar warm-up); new 40-day `long_synthetic_market` fixture. |
| `tests/test_review_fixes.py` | `test_stride_reduces_overlapping_samples` uses the 40-day fixture. `test_guardrails_veto_live_signal_and_survive_restart` now uses a stub pack marked VALIDATED and searches for an eligible decision time instead of silently skipping. Assertions unchanged. |

---

## 3. Requirement by requirement

### 3.1 Canonical history lengths (H1/M15/M1 = 100)
- One config block (`history`) read by both paths via `history_lengths()`. It fails loudly if missing.
- The EA already sends `GetOHLCArray(PERIOD_*, 100)`. A test parses the EA source and asserts it equals the config, and that the collector defaults equal it too.
- The server trims a longer payload to the newest 100 bars and HOLDs on fewer.
- **Measured effect on the gate (synthetic, 2 × 30 days, 966 killzone decisions):** old 60/60/30 gave 33 eligible setups; new gives 26. All 26 were also eligible before. **All 7 lost setups were in the first ~100 hours of each series (the new H1 warm-up).** After warm-up the gate outcome was identical on this data. Feature values do change (`atr_ratio_15m`, `atr_ratio_1h` average over the whole window), so models trained on 60/60/30 data are not valid inputs for the new windows. That is a retrain for a later stage.

### 3.2 Feature parity: see §4.

### 3.3 Safe server behaviour: see §5.

### 3.4 Confidence threshold
- The server is the only confidence authority: `decision_threshold(config, pack)` is unchanged in logic and governed by `config.models` (`use_model_threshold`, `min_confidence`). The threshold applied is returned in every response as `decision_threshold`.
- The EA no longer has `InpMinConfidence`; it acts on the server's BUY/SELL, which the server only emits after the threshold and risk guardrails pass.

### 3.5 Fallback
- Max-raw-confidence switching is deleted (code and config keys).
- `ModelRegistry.select()`:
  - a symbol **with its own model** uses it only if VALIDATED. An unvalidated own model HOLDs and does **not** fall through to the fallback;
  - a symbol **without its own model** may use the fallback only if `allow_fallback_trading: true` (default false) **and** the fallback is VALIDATED.
- "Validated" = the pack contains `validation: {status: "VALIDATED"}`. **No current trainer writes this**, so every existing pack HOLDs. The system stays in HOLD until the validation stage writes that record. This is intended per item 5.

---

## 4. Parity tests (`tests/test_stage1_parity.py`)

**Method.** One broker-clock history (1m random walk on the tick grid, with 15m and 1h aggregated exactly from it) is fed to:
- the collector: `evaluate_at(engine, symbol, H1, M15, M1, decision_time, config)`;
- the live server: `Orchestrator.prepare_setup(request)`, where `request` is produced by an **EA emulator**: `CopyRates(start=1, count=100)` semantics (drop the newest existing bar, send the 100 before it), `DoubleToString(x, 5)` price text, integer times and volumes, `timestamp = TimeCurrent()`, `gmt_offset = TimeCurrent() - TimeGMT()`, then `json.loads` as the server does.

**Compared at each decision:** eligibility reason; gate fields (`valid`, `hold_reason`, `filter_failed`, `direction`, `trigger`, `in_killzone`, POI kind/top/bottom/tapped, LTF confirmed/strength, entry, timestamp, volume ratio, session, score, grade, SL kind/price/distance, TP kind/price/distance/RR); all **73** features in `FEATURE_ORDER`; and the server's own returned feature vector.

**Tolerance policy: exact equality everywhere (no tolerance).** Both paths run identical code on identical doubles. MT5 prices sit on the tick grid and every configured symbol has ≤ 5 digits, so the EA's 5-decimal text is lossless. If a > 5-digit symbol is ever added, this test will report it rather than hide it.

| Test | Coverage | Result |
|---|---|---|
| `test_canonical_lengths_match_ea_and_collector` | config = EA source = collector defaults | PASS |
| `test_every_decision_matches` × {XAUUSD 2-digit, EURUSD 5-digit} × {0 s, 20 s, 59 s after bar close} | every 15m close Mon–Wed (288 per case, 1,728 decisions) | PASS, 0 mismatches |
| `test_eligible_setups_match` | every killzone decision over 30 days; asserts ≥ 5 eligible | PASS, 0 mismatches |
| `test_collector_killzone_shortcut_matches_live_gate` | times the collector skips without analysis are also rejected live | PASS |
| `test_missing_forming_bar_is_held_not_mismatched` | documented edge case (§6.1) | PASS (live HOLDs) |
| `test_broker_clock_rule_disagreement_is_a_known_divergence` | documented deferred divergence (§6.2) | PASS (only session/time fields differ) |

---

## 5. Fail-closed tests (`tests/test_stage1_fail_closed.py`)

Each HOLD test checks that the response is HOLD, the reason is non-empty and matches the scenario, the reason is printed to the server log, and the same reason is in the last row of the decision CSV.

| Scenario | Method | Reason (pattern) |
|---|---|---|
| Validated model, confident (sanity: the path can still trade) | ML | BUY/SELL |
| No model at all | NO_MODEL | `No model available` (and `SCORE_ONLY` / `ML_FALLBACK` no longer exist in source) |
| Symbol model not validated | NO_MODEL | `not validated` |
| Unvalidated symbol model + validated, allowed fallback | NO_MODEL | `not validated` (no fall-through) |
| Fallback only, default config | NO_MODEL | `fallback trading disabled` |
| Fallback only, allowed but unvalidated | NO_MODEL | `Fallback model not validated` |
| Symbol model 0.30 + fallback 0.99 (both validated, allowed) | ML | `Confidence 30.0% below` (no switching) |
| Pack schema contains a feature live does not compute | FEATURE_ERROR | `Missing features: ['not_a_live_feature']`, name also printed |
| Pack has no feature schema | FEATURE_ERROR | `no feature schema` |
| Pack schema reordered / missing a live feature | FEATURE_ERROR | `schema differs ... absent from model: ['volume_ratio']` |
| NaN feature value | FEATURE_ERROR | `Non-finite features: ['atr_15m']` |
| `build_features` would need to zero-fill | — | raises `KeyError` naming the feature |
| `build_features` raises | ENGINE | `Feature build error` |
| `model.predict` raises | PREDICTION_ERROR | `Prediction error: RuntimeError` |
| Probability NaN / one class / outside [0, 1] | PREDICTION_ERROR | `invalid probability` |
| 99 M1 bars; empty H1; unsorted M15; duplicate M15; missing last M1; stale timestamp; timestamp before last close; non-numeric timestamp; one non-numeric price | ENGINE | `Incomplete … history` / `bar times not strictly` / `Stale M1 history` / `last bar not closed` / `invalid timestamp` |
| `engine.analyze` raises | ENGINE | `Engine error: ValueError` |
| Valid setup with SL or TP distance 0 | ENGINE | `Invalid stop-loss` / `Invalid take-profit` |
| Threshold authority | ML | pack 0.80: conf 0.75 HOLD, 0.85 trades; `use_model_threshold: false` → 0.65 from config |
| EA source | — | no `InpMinConfidence`, no `confidence >=` gate; spread, cooldown, position and BUY/SELL checks still present |

---

## 6. Mismatches found, resolved and unresolved

### 6.0 Resolved during Stage 1
1. **Window lengths (audit C3).** 60/60/30 in training vs 100/100/100 live. Resolved: both use the config block.
2. **Session end-boundary flip.** First parity run at +20 s: 12 session/score feature mismatches and **3 eligibility flips** over 3 days. Cause: session windows are inclusive to the second (`start <= t <= end`). Training decides at exactly 11:00:00 (inside NY AM), live at 11:00:20 (outside). **Fix:** the server stamps the decision at the close of the newest closed 1m bar, which is exactly the training decision moment. The new window check guarantees that close is within the current minute. Session rules themselves are unchanged. **Please confirm this choice (Q1 in §8).**
3. **Gate difference on SL/TP.** The collector dropped valid setups with SL or TP distance ≤ 0; live would have scored them. Resolved: shared `eligibility_reason`, live HOLDs.
4. **Engine exceptions.** The collector skipped them; live raised inside the TCP handler (no response). Resolved: live HOLDs with a reason.

### 6.1 Remaining, made safe (live HOLDs instead of diverging)
- **New bar without a tick yet.** If `TimeCurrent()` is in a minute whose 1m bar has no tick yet, `CopyRates(start=1)` drops the last *closed* bar. The collector still sees it, so features would differ. The window check detects it and the server HOLDs with `Stale M1 history`. The same check applies to M15 and H1. Side effect: in thin minutes the live system may HOLD a setup that training would have included. During killzones this should be rare; please watch the log for `Stale … history`.

### 6.2 Remaining, deferred (outside Stage 1 scope)
- **Broker clock rule vs real offset (audit H10).** If the EA's real `gmt_offset` differs from `config.broker_clock` (e.g. a DST-transition week), live and training sessions differ. The server already prints `BROKER CLOCK MISMATCH`. The test shows that only session and time fields and the killzone gate can differ.
- **Decision cadence (audit M2).** Parity is proven for the same decision moment. Live still evaluates every 20 s; once a new 1m bar closes mid-15m-bar, live sees a moment that training never sampled (training samples only at 15m closes). Not a feature-computation mismatch, but a sampling-distribution difference.
- **Hold-reason text for killzone-blocked times.** The collector skips them by name; live reports the engine's first failing check (often `No structure/liquidity trigger`). The outcome (not eligible) is identical; only the text differs.

---

## 7. Test results

**Final run:** `115 passed, 4 skipped, 0 failed` in 156 s (`stage1_test_results.txt`). Baseline before Stage 1: 72 passed, 4 skipped.
The 4 skips are pre-existing: they need real `.pkl` model packs, which are not in the repo. They test loading, versions and ping, not decisions, so Stage 1 should not affect them on your machine. Please run them there.

**Failures encountered during implementation (all resolved, none hidden):**

| When | Failure | Cause | Resolution |
|---|---|---|---|
| First run of existing suite | `test_stride_reduces_overlapping_samples`: 0 samples | 5-day fixture leaves ~21 h after the 100 × H1 warm-up | 40-day fixture for that test; assertion unchanged |
| First run of existing suite | `test_guardrails_veto_live_signal...` turned into a **silent skip** | It fed whole 5-day frames to the engine (the non-canonical input Stage 1 removes); with 100-bar windows its final moment had no setup; its stub pack was also unvalidated | Searches for an eligible decision time; stub pack marked VALIDATED; skip replaced by an assertion |
| First parity run | `test_every_decision_matches[20-*]`: 389 and similar mismatches | Session end-boundary flip (§6.0.2) plus the raw timestamp field | Decision timestamp = last 1m close |
| First parity run | `test_collector_killzone_shortcut…` | My assertion expected the text `Outside killzone`; engine reports its first failing check | Assert the outcome (not eligible), not the text |

**Environment notes:**
- `pytz` is not installed in this sandbox and package installs are blocked. Tests were run with an existing pytz 2025.2 copy from the gcloud SDK on `PYTHONPATH`, with no repo change.
- `xgboost` and `zmq` are not installed. The XGBoost path and the live TCP socket integration test were not exercised. Prediction was tested through `_predict` with stub models.
- Two **pre-existing** tests (`test_trainer_threshold_from_validation_and_server_uses_it`, `test_model_status._tiny_pack` users) fit toy sklearn models on random numbers in a temp folder. They were not added by me, write nothing to `models/`, and are not trading models. I'm flagging them because of the "do not train" instruction.
- The MQL5 change could not be compiled here.

---

## 8. Questions for review

1. **Decision timestamp (§6.0.2).** Approve using the close of the newest closed 1m bar as the live decision moment? The alternative is keeping `TimeCurrent()` and accepting boundary flips.
2. **`use_model_threshold: true`.** The server is the authority, but with this flag it uses the pack's threshold, which the current trainer picks from ~80 validation samples (audit H4). Keep it, or set it to false until the walk-forward stage?
3. **Validation marker.** Format is `pack["validation"]["status"] == "VALIDATED"`. The validation stage should write it together with the evidence (windows, metrics, data hash). OK?
4. **No fall-through.** An unvalidated symbol model blocks that symbol even if a validated fallback exists and is allowed. Confirm this is the intended policy.
5. **Stale-window HOLD (§6.1).** Accept as is, or prefer a different policy for thin minutes?

---

## 9. Not started (awaiting approval)

Every other audit finding, including cost modelling (C1), dataset provenance (C2), the trainer split, purge and walk-forward work (H1–H5), timeout labels (H3), entry/fill convention (H7), history-dump fixes (H8–H10), and the cadence alignment (M2).
