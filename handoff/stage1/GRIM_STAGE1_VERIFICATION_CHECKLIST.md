# GRIM HYBRID: Stage 1 Final Verification Checklist

Run these on **your Windows machine** (MT5 + MetaEditor + your local `.pkl` packs).
None of the four items can be done in my sandbox: no MetaTrader, no xgboost, no packs, no linked computer.

**Ground rules for every step:** no training, no data export, no HistoryDump, no trades (live or demo), no merge, no push. If a step fails, **stop and send me the output**. Don't fix it by retraining or by changing config.

Files used: branch `stage1-handoff` (or `patches/grim_stage1_cumulative.patch`), `handoff/stage1/verify_stage1_local.py` (read-only helper, not imported by the app).

---

## Step 0: Prepare a local review branch (once)

> **If you restored branch `stage1-handoff`** (see `GRIM_HYBRID_MASTER_HANDOFF.md` §8), the Stage 1 code is already committed. Just run `git checkout stage1-handoff`, skip the `git apply` lines below, and continue with the Python environment. The helper script is at `handoff\stage1\verify_stage1_local.py`.

```bat
cd C:\path\to\grim_hybrid_repo
git status                                  :: must be clean
git rev-parse --short HEAD                  :: expect 37535db
git checkout -b stage1-review
git apply --check grim_stage1_cumulative.patch
git apply grim_stage1_cumulative.patch
git status --short                          :: expect 9 modified + 3 new files (list in §5)
```
Do **not** commit to `main`, merge or push.

Python environment, using the same Python you run the server with:
```bat
python -m venv .venv-stage1
.venv-stage1\Scripts\activate
pip install -r grim_hybrid\requirements.txt
pip install pytest
python -c "import sklearn, xgboost, pytz; print(sklearn.__version__, xgboost.__version__)"
```
- [ ] **0.1** Prints `1.9.0 3.2.0` (the pinned versions). If pip can't install a pin, record the error and stop.

---

## 1. EA compilation (MetaEditor)

1. Copy `grim_hybrid\mt5\GrimHybridEA_ZMQ.mq5` to `<MT5 data folder>\MQL5\Experts\` (File → Open Data Folder in MT5). Keep a copy of the previous `.mq5`/`.ex5` first.
2. Open it in MetaEditor and press **F7 (Compile)**.
3. Read the **Errors** tab at the bottom.

| Check | Pass criterion |
|---|---|
| - [ ] **1.1** Compile result | **`0 errors`** |
| - [ ] **1.2** Warnings | Record the count and text. Warnings are acceptable only if the same ones appear when compiling the **original** `37535db` EA (compile that too for comparison). |
| - [ ] **1.3** `.ex5` timestamp | `GrimHybridEA_ZMQ.ex5` in `MQL5\Experts` has a fresh modified time |
| - [ ] **1.4** Inputs dialog | Drag the EA onto a chart (Algo Trading **off**, see §4.1). The Inputs tab shows **no `InpMinConfidence`**. `InpMaxSpread = 300`, `InpEntryCooldownMin = 15`, `InpUpdateInterval = 20`, `InpUseServerSLTP = true` and `InpUseServerRisk = true` are unchanged. Then press Cancel. |

**If there are compile errors:** send the full Errors tab text (line numbers included). I'll fix only syntax around the two Stage 1 edits (the removed input line, the shortened `if`), with no change to entry conditions, SL/TP or risk.

**Send me:** a screenshot or text of the Errors tab (both compiles, for 1.2).

---

## 2. Real XGBoost model loading and prediction

The live server will **not** call your packs, because none is marked VALIDATED, so it HOLDs first. This step therefore calls the server's own loader and `_predict()` directly on each real pack, read-only.

```bat
python grim_hybrid\scripts\check_models.py
python handoff\stage1\verify_stage1_local.py models --repo .
```

| Check | Pass criterion |
|---|---|
| - [ ] **2.1** `check_models.py` | Table shows all 8 rows (7 symbols + FALLBACK) `REACHED`, ends with `RESULT: ALL MODELS REACHED, VERSIONS MATCH` |
| - [ ] **2.2** Environment block | `scikit-learn==1.9.0: ... OK`, `xgboost==3.2.0: ... OK` |
| - [ ] **2.3** Config block | `min_confidence=0.65 use_model_threshold=False allow_fallback_trading=False` |
| - [ ] **2.4** Every pack line | model type is `xgboost.XGBClassifier`; `schema=OK`; `validated=False`; `applied_thr=0.65` (whatever `pack_thr` says); ends `-> pred=… p(TP)=… OK` |
| - [ ] **2.5** Final line | `RESULT: PASS` |

How to read a failure:
- `VERSION MISMATCH` / `MISMATCH`: the packs were pickled under other library versions. **Do not retrain.** Report the versions shown; we decide in review.
- `schema=DIFFERS`: that pack was trained on a different feature list. Live would HOLD it (`FEATURE_ERROR`). Report it; it's a fact about the pack, not a Stage 1 bug.
- `validated=True` on any pack: stop and report. Nothing should carry that marker yet.

The probabilities come from one **synthetic** feature vector. They prove the XGBoost code path works on your real packs, **not** prediction quality.

**Send me:** the full output of both commands.

---

## 3. The four skipped local-model tests

```bat
cd grim_hybrid
python -m pytest tests -rs -v -p no:cacheprovider > stage1_local_pytest.txt 2>&1
type stage1_local_pytest.txt | findstr /C:"passed" /C:"failed" /C:"SKIPPED" /C:"FAILED"
```
(Run from inside `grim_hybrid`. `backend\pytest.ini` belongs to the web app and needs `pytest-xdist`; don't run from `backend\`.)

| Check | Pass criterion |
|---|---|
| - [ ] **3.1** Totals | **`134 passed, 0 skipped, 0 failed`** (130 that passed here + the 4 below) |
| - [ ] **3.2** `test_model_status.py::test_shipped_models_reached_and_match_pinned_versions` | PASSED. Needs **all 8** packs and pinned versions. |
| - [ ] **3.3** `test_model_status.py::test_missing_and_failed_reported` | PASSED |
| - [ ] **3.4** `test_model_status.py::test_ping_backwards_compatible_and_extended` | PASSED |
| - [ ] **3.5** `test_model_status.py::test_check_models_script_exit_code` | PASSED |
| - [ ] **3.6** XGBoost now used by the trainer tests | `test_trainer_has_no_deprecated_label_encoder_flag` PASSED with xgboost installed |

Notes:
- The skip condition only checks for `xauusd_model.pkl`. If you have that file but not all 8, 3.2 **fails** (it doesn't skip). That is a correct, reportable result.
- Two pre-existing tests fit toy sklearn models on random numbers in a temp folder. They don't touch `models\` and are not trading models.
- Running the suite writes nothing to `models\` or `data\`. Tests use temp folders. The TCP test briefly starts the server on port **15555**, so keep that port free.

**Send me:** `stage1_local_pytest.txt`.

---

## 4. Real EA-to-server integration (no trades possible)

### 4.1 Safety preconditions, all required before starting
- [ ] Step 2 shows **`validated=False` for every pack** → the server can only answer HOLD.
- [ ] Use a **demo** account login (never live).
- [ ] MT5 toolbar **Algo Trading button OFF** (red). The EA still runs and talks to the server, but `OrderSend` cannot execute.
- [ ] EA properties: **Common** tab → "Allow Algo Trading" **unticked**; **Allow DLL imports ticked** (the EA's socket uses `ws2_32.dll`).
- [ ] `config.yaml` unchanged from the patch (`allow_fallback_trading: false`).

### 4.2 Run
1. Start the server: `python grim_hybrid\server\silver_bullet_server.py`. Note the startup table and `TCP listening on: 0.0.0.0:5555`.
2. Attach the newly compiled EA to an **XAUUSD** chart (any timeframe; the EA requests its own H1/M15/M1). Inputs: `InpServerIP=127.0.0.1`, `InpServerPort=5555`.
3. Leave it running **through at least one full killzone** so the model gate is exercised. Times in **SAST while the US is on standard time (until 14 Mar 2027)**, weekdays:
   - London KZ **09:00–12:00**
   - NY AM Silver Bullet **17:00–18:00**
   - NY PM Silver Bullet **21:00–22:00**
4. Stop the EA, then stop the server (Ctrl+C).
5. Audit the decision logs (read-only):
```bat
python handoff\stage1\verify_stage1_local.py decisions --repo . --since 2026-12-04
```
(use the date you ran it)

### 4.3 Pass criteria
| Check | Pass criterion |
|---|---|
| - [ ] **4.1** EA Experts tab | `Grim Hybrid EA v4.0 | Symbol=...`; **no** `ERROR: WSAStartup failed` / invalid IP; `RAW RESPONSE: {"status":"success",...` roughly every 20 s |
| - [ ] **4.2** EA dashboard | Server RUNNING; Signal HOLD; Reason populated |
| - [ ] **4.3** Server console | One line per request, always `HOLD`, with a reason. **No** `BROKER CLOCK MISMATCH` line. If it appears, **stop**: that is audit item H10 and the session times would be off. |
| - [ ] **4.4** Audit `actions` | `{'HOLD': N}` only: **zero** BUY/SELL |
| - [ ] **4.5** Audit `methods` | Only `ENGINE` and `NO_MODEL`; **no** `ML`, `FEATURE_ERROR`, `PREDICTION_ERROR` |
| - [ ] **4.6** Model gate exercised | At least one `NO_MODEL` row (`Model not validated ...`) during the killzone. If none, the run had no eligible setup; extend through another killzone. Not a failure, but item 4 isn't complete until one appears. |
| - [ ] **4.7** Data/parity faults | **None** of: `Missing/Invalid/Negative/Non-finite spread`, `Incomplete H1/M15/M1 history`, `bar times not strictly increasing`, `last bar not closed`, `Bad market data`, `Engine error` |
| - [ ] **4.8** Stale-window HOLDs | ≤ 5% of rows (thin minutes only) |
| - [ ] **4.9** MT5 Trade tab / Journal | **No** orders, no positions, no `Trade:` or `Trade failed` lines (with Algo Trading off, none should even be attempted, since the server never says BUY/SELL) |
| - [ ] **4.10** Audit result | `RESULT: PASS` |

**Send me:**
- the audit output;
- the server console log (copy/paste or redirect);
- the first ~20 Experts-tab lines;
- the `logs\decisions_*.csv` file(s).

---

## 5. Expected changed files (from Step 0)
Modified (9): `GUIDE.md`, `collector/collect_training_data.py`, `config.yaml`, `mt5/GrimHybridEA_ZMQ.mq5`, `server/silver_bullet_server.py`, `strategy_engine/feature_builder.py`, `tests/conftest.py`, `tests/test_end_to_end.py`, `tests/test_review_fixes.py`.
New (3): `strategy_engine/parity.py`, `tests/test_stage1_fail_closed.py`, `tests/test_stage1_parity.py` (all under `grim_hybrid/`).

## 6. What I need back to issue the final sign-off
1. Compile results (1.1–1.4), including the comparison compile of the original EA.
2. `check_models.py` + `verify_stage1_local.py models` output (2.x).
3. `stage1_local_pytest.txt` (3.x).
4. Audit output + server log + Experts lines + decision CSVs (4.x).

When all boxes pass, I'll convert `GRIM_STAGE1_SIGNOFF_DRAFT.md` into the final sign-off. Any failure becomes a listed blocker with the exact output.
