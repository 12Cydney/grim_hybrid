# GRIM HYBRID: Stage 1 Correction Pass

**Base:** `12Cydney/grim_hybrid` @ `37535db` + `grim_stage1.patch`
**Status:** Corrections done. **Not merged, not pushed. Phase 2 not started. Stopped for review.**

## Deliverables
| File | What it is |
|---|---|
| `grim_stage1_corrections.patch` | **Only the corrections**, to apply on top of `grim_stage1.patch` (verified with `git apply --check`). |
| `grim_stage1_cumulative.patch` | Stage 1 + corrections in one patch against `37535db` (verified). For convenience only; review the corrections patch. |
| `stage1_correction_test_results.txt` | Full verbose pytest log of the final run. |
| this report | |

---

## 1. Changed files (corrections patch only)

| File | Change |
|---|---|
| `grim_hybrid/config.yaml` | `use_model_threshold: true → false`. Comment on `min_confidence` corrected (value unchanged at **0.65**). |
| `grim_hybrid/server/silver_bullet_server.py` | `decision_threshold`: a missing `use_model_threshold` key now also means false, and only a literal `true` enables pack thresholds. New `_validated_spread(req)`; `prepare_setup` HOLDs on a bad spread before running the engine; removed `float(req.get("spread", 0.0) or 0.0)`. |
| `grim_hybrid/tests/test_stage1_fail_closed.py` | Threshold tests rewritten for config authority; new spread tests (§3). |
| `grim_hybrid/tests/test_review_fixes.py` | Threshold test now asserts the config value wins (with explicit opt-in and missing-key cases). Two requests now carry `"spread": 20` so they still reach the engine instead of stopping at the new spread HOLD. |
| `grim_hybrid/tests/test_end_to_end.py` | The TCP integration request carries `"spread": 20` (same reason). |
| `grim_hybrid/tests/test_stage1_parity.py` | Docstring: "Scope of evidence" section (§4). No logic change. |

No other file changed in this pass.

---

## 2. Blocker 1: model-threshold authority

- `config.yaml`: `use_model_threshold: false`. `models.min_confidence` (0.65) is the live threshold.
- `decision_threshold()` previously defaulted to `True` when the key was absent. Now absent means false, and only a literal `true` lets a pack threshold apply. With the shipped config, pack thresholds are never used.
- The trainer still stores `threshold` in packs (unchanged; trainer is out of scope). It is simply ignored.
- Tests proving it:
  - pack threshold 0.80 (stricter), confidence 0.75 → **trades** (server 0.65 applies);
  - pack threshold 0.50 (looser), confidence 0.60 → **HOLD** `below 65%`;
  - confidence exactly 0.65 with pack threshold 0.99 → trades;
  - pack with no threshold → `decision_threshold` 0.65;
  - `decision_threshold(config, real_trained_pack)` = 0.65; explicit opt-in returns the pack value; missing key returns 0.65;
  - an unvalidated pack with threshold 0.01 and confidence 0.99 → still **HOLD** `not validated`.
- Every response carries `decision_threshold`, so the applied value is visible in the log.

## 3. Blocker 2: spread handling

`_validated_spread(req)` runs in `prepare_setup` after the window checks and before the engine. It never substitutes a value.

| Input `spread` | Result (all verified in tests, including the decision-log row) |
|---|---|
| key absent / `null` | HOLD `Missing spread` (engine not run) |
| `-1`, `-0.5`, JSON `-3` | HOLD `Negative spread: …` |
| `NaN`, `inf`, `-inf`, JSON tokens `NaN` / `Infinity` | HOLD `Non-finite spread: …` |
| `"20"` (string), `true` (bool), `[20]` | HOLD `Invalid spread: …` |
| `0` or `0.0` | **Accepted as reported**, passed through unchanged (spy confirms the engine receives 0.0) |
| `37` | Accepted, passed through as 37.0 |

**On zero:** your HOLD list was missing, invalid, negative and non-finite, so a reported 0 is accepted. The EA sends `SymbolInfoInteger(SYMBOL_SPREAD)`, and 0 can be a genuine reading on raw-spread accounts. The test also proves the same request **without** the key HOLDs, so 0 is never a default. If you want 0 to HOLD as well, it is a one-line change; tell me.

**Preserved:** the EA's `InpMaxSpread = 300` input and its `if(spread > InpMaxSpread)` skip are unchanged (asserted in a test). The engine does not read `MarketData.spread` at all (it only stores it), so no trading rule depends on the value. This pass only validates it.

## 4. Blocker 3: parity-test evidence wording

The parity module now opens with a **Scope of evidence** section. The correct description is:

> The 1,728 decision comparisons (plus the 30-day eligible-setup sweep) demonstrate **code-path parity on synthetic data only**. Given identical bars, the collector and the live server produce the same gate outcome and the same 73-feature vector. The data is a seeded random walk, and the "EA" is a Python emulator of the MQL5 request code, not the compiled EA in MT5.

They do **not** show real-market correctness, behaviour on real broker feeds (gaps, tick timing, DST offsets), profitability, or model quality. My previous report's phrase "parity proven with exact equality" should be read with this qualification. No strategy logic was changed to make these tests pass.

## 5. Blocker 4: environment and EA verification

### 5.1 Python tests
**Final run: 130 passed, 0 failed, 4 skipped** (156 s). Stage 1 before corrections: 115 passed, 4 skipped.

| Skipped test | Why |
|---|---|
| `test_model_status.py::test_shipped_models_reached_and_match_pinned_versions` | needs real `models/*.pkl` (not in repo) |
| `test_model_status.py::test_missing_and_failed_reported` | same |
| `test_model_status.py::test_ping_backwards_compatible_and_extended` | same |
| `test_model_status.py::test_check_models_script_exit_code` | same |

These skips are pre-existing and are not hidden failures. They need your local `.pkl` files and will run on your machine.

### 5.2 Dependencies: could not be satisfied here
This sandbox has **no network access for package installs** (`pip download xgboost==3.2.0` → "No matching distribution found"), and no copies exist on disk.

| Requirement | Status here | Consequence |
|---|---|---|
| `xgboost==3.2.0` | **not installed** | The XGBoost model path is untested. The trainer falls back to sklearn `GradientBoostingClassifier`, so the trainer and version-stamp tests ran on that path only. Loading and predicting real XGBoost packs is untested. |
| `scikit-learn==1.9.0` | **1.9.1** installed | Close but not the pinned version; pickled-pack compatibility under 1.9.0 not tested. |
| `pytz>=2023.3` | not installed; used **pytz 2025.2** from the gcloud SDK copy on `PYTHONPATH` (no repo change) | Equivalent library, not installed normally. |
| ZMQ | Not needed: despite the `_ZMQ` name, `silver_bullet_server.py` uses Python's `socketserver` (plain TCP), and `requirements.txt` has no pyzmq. | — |

**Integration tests that genuinely ran:**
- `test_end_to_end.py::test_tcp_server_ping_and_analyze`: starts the real server as a subprocess on TCP port 15555, then exchanges PING, PRICE_DATA_MTF and POSITION_STATE over a real socket. **PASSED.**

**Remain untested:**
- the real EA ↔ server connection (needs MT5);
- XGBoost pack loading and prediction (needs xgboost);
- the 4 `.pkl`-dependent tests above.

The live request shape is covered only by the Python EA emulator.

### 5.3 MetaEditor compilation: **OUTSTANDING (not done)**
This sandbox is Linux with no MetaTrader/MetaEditor or Wine, and no computer of yours is linked to this chat. I checked, and the list of reachable computers is empty. **`GrimHybridEA_ZMQ.mq5` has not been compiled.** I'm not claiming it compiles.

The Stage 1 EA change is small: one `input` line replaced by comments, and one `if` condition shortened. To compile it, either:
- press F7 in MetaEditor on your Windows machine and send me any errors; or
- open this chat in the Claude desktop app on that machine, choose **Add folder** from the + menu, select the `MQL5` folder, and ask again. I could then attempt it, if MetaEditor can be run from there.

No EA changes were made in this correction pass.

---

## 6. Confirmation: no strategy or risk rules changed

- Untouched since `37535db` (verified with `git diff --quiet`): `strategy_engine/engine.py`, `sessions.py`, `stoploss.py`, `takeprofit.py`, all other detection modules, `risk/`, `trainer/`, `mt5/history_dump.mq5`, `data/`, `models/`.
- Config keys changed across all of Stage 1: added `history` (3 keys) and `allow_fallback_trading: false`; removed `auto_fallback_to_global` and `low_confidence_threshold`; `use_model_threshold` true → false. **`min_confidence` stays 0.65.** `thresholds`, `sessions`, `entry_filters`, `direction`, `weights`, `min_setup_score` and `risk` are unchanged.
- Fallback trading remains disabled. No model trained, no data collected or exported, no trade placed, nothing pushed or merged.

## 7. Remaining blockers

1. **EA compilation** in MetaEditor (§5.3).
2. **XGBoost path untested**, and the pinned sklearn version differs here (§5.2). Run `pytest grim_hybrid/tests` on your machine with `requirements.txt` installed and your `.pkl` files present. The 4 skipped tests and the XGBoost path will run there.
3. **Your decision on zero spread** (§3): accepted now; HOLD if you prefer.
4. Open questions from the Stage 1 report still standing: Q1 (decision timestamp = last 1m close), Q3 (validation marker format), Q4 (no fall-through), Q5 (stale-window HOLD). Q2 is resolved by this pass.
