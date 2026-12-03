# GRIM HYBRID: Phase 1 Audit (Data Engineering and Model Validation)

Repository: `12Cydney/grim_hybrid` (shallow clone at `/home/claude/12cydney/grim_hybrid`, HEAD `37535db`)
Scope: read-only audit. No repo files were modified, no models trained, no datasets exported or overwritten, no ICT rules, filters or thresholds changed, no trades placed.
Status: **Waiting for ChatGPT review before any implementation.**

---

## 0. Summary

The pipeline is structurally sound in several places (closed-bar slicing, label future window, shared feature engine, chronological split inside each symbol). However, four problems together mean **no current model output can be trusted as an edge estimate**:

1. **The only committed dataset is synthetic.** Its price ranges are physically impossible for real markets over its ~4-week span, and its entry prices cluster around the synthetic generator's base prices.
2. **Labels are cost-free by default.** The MT5 CSV path never receives spread, so half-spread is always 0.
3. **Train and live features are computed over different window lengths.** Training uses 60/60/30 bars, the live EA sends 100/100/100. Two features (`atr_ratio_15m`, `atr_ratio_1h`) and the 1m MSS entry gate depend on window length, so they will not match between training and live.
4. **Validation is not leak-free.** The global fallback split is not time-ordered, labels overlap almost completely with their neighbours, and timeout trades are silently dropped.

Live-side fallbacks (silent zero-fill, silent drop to score-only trading, hard-coded 0.65 thresholds) also mean the live system can trade on logic that was never validated.

---

## 1. Findings

Severity: **CRITICAL** = invalidates current model evidence or train/live parity. **HIGH** = materially biases results or risk. **MEDIUM** = correctness or maintainability risk with bounded impact. **LOW** = hygiene.

### CRITICAL

#### C1. Training labels contain no spread (costs default to zero on the CSV path)
- **Files:** `grim_hybrid/mt5/history_dump.mq5` L128-138; `grim_hybrid/collector/collect_training_data.py` L122-125, L142, L209, L369-370
- **Evidence:**
  - `history_dump.mq5` L128 writes `time, open, high, low, close, tick_volume`. `MqlRates.spread` is never written.
  - `collect_training_data.py` L122: `if point > 0 and "spread" in df_1m.columns:`. The CSV branch (L369-370) calls `collect_for_symbol(...)` without `point`, so `point` stays at its default 0.0 (L142). Even if a spread column existed, the spread path would not run.
  - Result: half-spread = 0 unless the user passes `--spread-pips` (L321). Default CSV runs produce cost-free labels.
- **Why it matters:** Every TP label is optimistic. At a ~7% TP base rate, a few pips of missing spread can flip expectancy from positive to negative. The model learns a cost-free world, then trades a world with costs.
- **Recommended correction:** Export `spread` (points) and a broker-offset header from the dump. Have the CSV branch pass `point` from a stored symbol-info value. Make spread and commission explicit required inputs, with no silent 0 default. Add commission and slippage parameters to `_simulate_outcome`. Log the cost model used in every run's metadata.

#### C2. The only committed training dataset is synthetic, not market data
- **File:** `grim_hybrid/data/training/training_data.csv` (tracked in git; `.gitignore` says it should not be); generator at `collect_training_data.py` L245-263
- **Evidence (read-only profile of the file):**
  - 4,730 rows, 7 symbols, TP rate 6.89% (326 wins).
  - Time span 2026-06-20 to 2026-07-18 (about 4 weeks).
  - Entry price ranges within that window: GBPUSD 0.681 to 1.303, USDJPY 118.4 to 174.5, AUDUSD 0.530 to 0.662, XAUUSD 1755 to 2357. A 50-90% move in one month for FX pairs is not plausible for real market data.
  - Entry ranges bracket the generator's `base_price` values (L340-341: XAUUSD 2000, NAS100 17000, US30 38000, EURUSD 1.08, GBPUSD 1.27, USDJPY 150, AUDUSD 0.65), which is what a random walk anchored there would produce.
  - Generator is `np.random` normal steps with impulses (L249-258), seeded per symbol.
  - The committed model JSONs were trained on 2026-07-19 (`trained_at`), one day after the CSV's last timestamp (2026-07-18). This is consistent with a synthetic run made on that date. It is an inference, not proof, so confirm with the owner.
  - `GUIDE.md` L509 says "Your synthetic run had ~94% SL labels", and L572 says "On synthetic data the AI is useless." The data's 93% SL rate matches this.
- **Why it matters:** Any metric from this file measures how well a model fits the random-walk generator, not market behaviour. The file's presence in git makes it easy to mistake for real evidence.
- **Recommended correction:** Mark the file as synthetic and exclude it from all validation. Do not delete it (the instructions say do not overwrite datasets). Establish provenance for the `.pkl` packs that live on the user's machine, since they are not in the repo. Document the real dataset's origin (dump date, broker, symbols) in its metadata once generated.

#### C3. Train and live features use different window lengths (train/serve skew)
- **Files:** `grim_hybrid/strategy_engine/volatility.py` L41-45, L74-75; `grim_hybrid/strategy_engine/engine.py` L159-186 (`_ltf_mss`), L355-356; `grim_hybrid/collector/collect_training_data.py` L63, L66-77, L178; `grim_hybrid/mt5/GrimHybridEA_ZMQ.mq5` L509-511, L522
- **Evidence:**
  - Training slices: `closed_slices(..., n_1h=60, n_15m=60, n_1m=30)` (collector L66-67, L74-76).
  - Live EA: `GetOHLCArray(PERIOD_H1, 100)`, `PERIOD_M15 100`, `PERIOD_M1 100` (EA L509-511).
  - `volatility.atr()` L44: `avg = rolling.mean()` averages over the **entire** series. `atr_ratio = cur / avg` (L75). With 60 bars the average covers 46 ATR values; with 100 it covers 86. `atr_ratio_15m` and `atr_ratio_1h` are model features (`feature_builder.py` L104, L106), so they shift systematically between training and live.
  - `engine._ltf_mss` L166-172 builds swings over the whole 1m frame and L173 uses `swings[-3:]`. The 1m window is 30 bars in training and 100 live, so the set of "newest three swings" can differ. This is a hard entry gate (`entry_filters.require_ltf_confirmation: true`, config L137), so live can accept or reject setups the training data never saw.
  - Not affected (verified): `premium_discount` uses `lookback: 50` (config L105) which is below both window lengths, so its window is identical. `displacement`, `liquidity` (`_sweep_at` uses prior bars only), `fvg`, `order_blocks`, `market_structure` age fields are measured relative to the last bar.
- **Why it matters:** The shared-engine design guarantees identical *code*, not identical *inputs*. A model that learned `atr_ratio` on 60-bar windows will receive a differently-distributed feature live. The 1m MSS gate may be a different rule in production.
- **Recommended correction:** Pick one canonical history length per timeframe (decision needed, see section 4). Feed exactly that length to both paths. Make `atr()` average over a fixed trailing number of ATR values rather than the whole series, and make `_ltf_mss` depend only on its last `window + 2*strength + n` bars. Add a parity test: take one historical timestamp, build the live JSON payload and the collector slice, and assert identical feature vectors. This changes feature values, so it requires retraining (an implementation decision for later, not now).

### HIGH

#### H1. The global fallback model is validated on an invalid split
- **File:** `grim_hybrid/trainer/train_model.py` L108-109 (split), L200-205 (fallback); `collect_training_data.py` L349, L371, L404 (rows appended per symbol)
- **Evidence:** Rows are appended per symbol, so the CSV is grouped by symbol, not sorted by time (verified: `sorted globally by time? False`; `sorted within symbol? True` for all seven). `shuffle=False` then splits by row position:
  - Fallback train: US30, XAUUSD, EURUSD, NAS100, part of GBPUSD.
  - Fallback **test: AUDUSD (721 rows) and USDJPY (225 rows) only.**
  - The reported fallback accuracy (0.941) and any fallback threshold are measured on two symbols, not on a future time period. AUDUSD has the lowest TP rate (4.9%), so the test base rate also differs from train.
- **Why it matters:** The fallback is the model used when the per-symbol model is low-confidence, and it is the model with the largest sample size. Its validation tells us nothing about out-of-time generalisation.
- **Recommended correction:** Sort the global frame by `timestamp` before splitting, and use time-based holdout (or walk-forward; see H2). Report per-symbol and pooled results separately.

#### H2. Overlapping labels, no purge or embargo at split boundaries
- **File:** `collect_training_data.py` L149-150 (stride comment), L171 (loop), L205 (horizon); `train_model.py` L108-109
- **Evidence:** Horizon is `future_bars_1m` = 480 (MT5) or 240 (synthetic) one-minute bars, i.e. 4-8 hours. Samples are taken every `stride=2` fifteen-minute bars (30 min). In the committed CSV, **99.7% of XAUUSD samples have a forward window that overlaps the next sample's window.** Effective sample size is far below the row count, and the train/test boundary has samples whose future windows lie inside the test period.
- **Why it matters:** Train and test labels share price paths, so test accuracy is inflated and the chronological split is not a true out-of-sample test. The decorrelating effect of `stride` is minimal for an 8-hour horizon.
- **Recommended correction:** Add a purge gap of at least the label horizon between train, validation and test. Use a single labelling scheme for each symbol with stride equal to (or larger than) the horizon, or use non-overlapping events. Report effective sample size.

#### H3. Trades that do not resolve are dropped, biasing the label distribution
- **File:** `collect_training_data.py` L214-215 (`if outcome == -1: continue`), L201-207 (future window too short)
- **Evidence:** A setup whose SL and TP are not hit within the horizon (outcome -1) is discarded. The reported TP rate (6.9%) is therefore conditional on resolving within 4-8 hours. Setups that drift slowly are silently removed, so the model is trained only on fast-resolving situations. Also, the horizon is counted in bars (`head(480)`), not time, so a future window can span weekends or data gaps (L205).
- **Why it matters:** The model's threshold and expectancy will not reflect the real distribution of trades, which includes timeouts. Timeouts usually exit at market, so they may carry real P&L.
- **Recommended correction:** Keep timeouts as an explicit label class (or a time-exit outcome with a realised R at horizon close). Define the horizon in time and skip windows that cross a data gap. Report timeout counts per symbol.

#### H4. Class imbalance, accuracy-based reporting and no trade-level metrics
- **File:** `train_model.py` L62-68 (model), L121-131 (threshold, metrics); L128 headline accuracy
- **Evidence:**
  - TP rate 6.9% overall (XAUUSD 8.5%, AUDUSD 4.9%). No `scale_pos_weight` or `class_weight` anywhere.
  - Committed per-symbol JSONs show `accuracy` 0.90-0.96 with `precision = 0` and `recall = 0` on five of seven symbols (AUDUSD, EURUSD, GBPUSD, US30, XAUUSD). NAS100 and USDJPY reach precision 0.33 with recall 0.14-0.17. The zero-precision models predict SL for everything, so their accuracy is simply the base rate.
  - `pick_threshold` maximises F1 on the validation split (L83-98). Validation is about 16% of ~500 rows, roughly 80 samples and 5-6 positives, so the threshold is very noisy.
- **Why it matters:** The metrics shown would make a do-nothing model look good. The live threshold (`models.use_model_threshold`) is therefore picked from a few positives.
- **Recommended correction:** Report precision at the chosen threshold, number of trades taken, expectancy in R, profit factor, PR-AUC, and calibration (Brier score or reliability curve). Use class weighting or a calibrated decision rule. Pick the threshold from out-of-fold walk-forward predictions, with a minimum-trades constraint.

#### H5. The test window is too small to support any conclusion
- **File:** `train_model.py` L103 (minimum 40 rows), L108-109 (64/16/20 split)
- **Evidence:** Per-symbol test sets are 120-145 rows containing roughly 8-12 positives. Validation is about 80 rows. Single-split estimates at this size have confidence intervals wider than any plausible edge. `cross_val_score` and `TimeSeriesSplit` are imported (L25) but never used.
- **Why it matters:** A single split cannot separate a real edge from noise at ~7% base rate.
- **Recommended correction:** Walk-forward validation with expanding or rolling windows, purged per H2. Only per-symbol models with a minimum count of positives should be deployed.

#### H6. Live server falls back silently in ways training never validated
- **File:** `grim_hybrid/server/silver_bullet_server.py` L217-231 (`_predict`), L222 (zero-fill), L336-340 (score-only path), L338 (hard-coded 0.65), L345-356 (auto-fallback), L357-361 (exception path), L364 (threshold)
- **Evidence:**
  - L222: `vec = [features.get(f, 0.0) for f in schema]`. A missing live feature becomes 0.0 with no warning.
  - L336-340: if no model is loaded, the server trades on `setup.score.overall >= 0.65`. The 0.65 is hard-coded, not in config, and this path has no training counterpart.
  - L357-361: any exception in prediction is caught and the server reverts to score-only (`pred = 1 if overall >= 0.65`), silently.
  - L345-356: if per-symbol confidence is below `low_confidence_threshold`, the server computes fallback confidence and keeps whichever model has the higher raw probability. Raw probabilities from two differently-trained models are not comparable, and the threshold then applied (L364) belongs to the winner.
- **Why it matters:** Any schema mismatch, missing feature or model load error quietly changes the decision rule. Trades can be placed by logic that is not the validated model.
- **Recommended correction:** Fail closed. Raise (and HOLD) on missing features, on exception, and on missing model. Move 0.65 into config. Remove the max-confidence cross-model selection, or calibrate both models on a shared validation split before comparing. Log model id, threshold, feature hash and method on every decision.

#### H7. Live entry price and costs differ from the labelled world
- **Files:** `grim_hybrid/strategy_engine/engine.py` L291-292 (`entry = last 1m close`); `grim_hybrid/mt5/GrimHybridEA_ZMQ.mq5` L46 (`InpMinConfidence = 0.65`), L458 (second confidence gate), L614-616 (executes at ASK/BID); `collect_training_data.py` L216
- **Evidence:**
  - The engine's entry is the last closed 1m close, which is a mid-style price. The SL/TP prices sent to the EA are computed from it.
  - The EA executes at ASK for buys and BID for sells, so live fills are offset by the spread, and SL/TP distances shift accordingly.
  - Training applies half-spread only after simulation (L216), and stores an adjusted `entry` while `sl_price`/`tp_price` remain mid-based. R-multiples derived from the CSV are therefore inconsistent.
  - The EA has its own `InpMinConfidence = 0.65` gate (L458) in addition to the server threshold. The live decision is the intersection of two thresholds, and only the server one is in the training pipeline.
- **Why it matters:** Live expectancy will be lower than backtested and the two thresholds may interact unpredictably.
- **Recommended correction:** Define one entry price convention (mid plus spread-aware fill) used by engine, collector and EA. Store `entry`, `sl`, `tp` consistently. Remove or align the EA's second threshold with the server's, and document which one is authoritative.

#### H8. The history dump includes the still-forming bar
- **File:** `grim_hybrid/mt5/history_dump.mq5` L37 (`endTime = TimeCurrent()`), L107 (`CopyRates(symbol, tf, startTime, endTime, rates)`), L130-139
- **Evidence:** `CopyRates` over a date range includes the bar currently forming. Its close is the live price, so the last row of each file is an incomplete candle. The file is also not reproducible: rerunning the dump at a different time changes the final rows.
- **Why it matters:** The partial bar sits at the end of each series and enters the future window of the last training samples. It also means that the same export cannot be regenerated. Impact on training is limited to the tail, but it is a data-integrity defect.
- **Recommended correction:** Set `endTime` to the close of the last completed bar of the largest timeframe (or drop the final row of each file after export). Record the export time in a header.

#### H9. The history dump has no completeness, gap or duplicate checks
- **File:** `history_dump.mq5` L107-112 (count checked only for zero), L130-139 (writes whatever was copied)
- **Evidence:**
  - Only `copied <= 0` is checked. A request for three years of 1m bars (~1.5M bars) can be silently truncated by the terminal's maximum-bars setting or by broker history depth. There is no comparison with the expected count.
  - No check for gaps, duplicate timestamps or monotonic order. The collector does not check either (it assumes sorted input in `df_1m[...] >= cur_time`, L205).
- **Why it matters:** A truncated or gapped export silently changes labels and windows, and the collector cannot detect it.
- **Recommended correction:** Compare `copied` with an expected bar count per timeframe. Report and fail on gaps above a threshold, on duplicates, and on non-monotonic time. Make the collector assert ordering and uniqueness on load.

#### H10. Timezone mapping is a fixed rule, not a recorded fact
- **Files:** `grim_hybrid/mt5/history_dump.mq5` L128-138 (raw server time written, no offset recorded); `grim_hybrid/strategy_engine/sessions.py` L25-45 (`ny_plus_7` mode)
- **Evidence:** The dump writes broker server time with no offset. The collector converts it with the `ny_plus_7` rule (sessions.py L41-45), which assumes broker time equals New York wall time plus 7 hours in all seasons. That only holds if the broker's DST switch dates match US DST. The live EA sends the exact `gmt_offset` (EA L340, L507) and the server warns on mismatch (server L302-310), but the training data never records it.
- **Why it matters:** If the rule is wrong for part of the year, every killzone and session flag in training is shifted by an hour for those months, and killzone is a hard filter (config L133-135).
- **Recommended correction:** Record `TimeGMT()` offset per bar or per month in the dump. Compare it with the `ny_plus_7` rule across the full history, and fail the export if they disagree. Use the recorded offset rather than the rule when present.

### MEDIUM

#### M1. MT5 collector date range uses local machine time
- **File:** `collect_training_data.py` L384-385 (`end = datetime.now()`), L393-395, L396
- **Evidence:** `datetime.now()` is the local machine clock, not broker time, and the dump uses `TimeCurrent()` (broker). Also, `copy_rates_range` can return `None`, and L396 calls `len()` on it without a guard, which raises `TypeError` instead of logging.
- **Recommended correction:** Use broker time for the range (or UTC consistently), and guard `None` results.

#### M2. Training evaluates only at 15m closes; live evaluates every 20 seconds
- **Files:** `collect_training_data.py` L171-174 (sampling); `GrimHybridEA_ZMQ.mq5` L40 (cooldown 15 min), L45 (`InpUpdateInterval = 20`), L172 (`EventSetTimer`), L457 (cooldown check)
- **Evidence:** Training samples are taken once per 15-minute bar close. Live calls the server on a 20-second timer, subject only to the 15-minute entry cooldown. The live set of evaluated situations is therefore a different distribution (mid-bar 1m states are overrepresented, and the same 15m structure is evaluated many times).
- **Recommended correction:** Either evaluate live only at 15m closes (or on the first new 1m bar after a 15m close), or sample training at the same cadence as live and test equivalence.

#### M3. Training pipeline does not fail on missing features
- **File:** `train_model.py` L74-79 (`_prepare`): missing features emit a warning, then `fillna(0.0)`
- **Evidence:** L78 `X = df[available].copy().fillna(0.0)`, and missing columns are only logged (L75-77). A model could be trained with a silently shrunk feature set, and the live server would then zero-fill the rest (H6).
- **Recommended correction:** Assert that all `FEATURE_ORDER` columns exist and contain no NaN. Fail otherwise.

#### M4. Committed model metrics do not match current trainer output
- **Files:** `grim_hybrid/models/*.json`; `train_model.py` L125 (`threshold`), L148 and L154 (`versions`)
- **Evidence:** The committed JSON keys are `accuracy, algorithm, f1_score, features, label, precision, recall, test_samples, train_samples, trained_at`. They lack `threshold` and `versions`, which the current `_save` writes. The JSON was produced by an older trainer. The `.pkl` packs that the server loads are not in the repo, so the deployed models cannot be reproduced from source.
- **Recommended correction:** Treat committed JSONs as historical. Make the pipeline write a run manifest (data hash, code commit, config hash, versions, metrics) alongside every pack.

#### M5. Order-block implementation differs from its documented rule
- **File:** `grim_hybrid/strategy_engine/order_blocks.py` L4-6 (docstring: "the last opposite-color candle before a displacement move"), L53-90 (code)
- **Evidence:** The code scans 50 bars, scores every opposite candle that precedes a displacement, and returns the **highest-quality** one (L72-75, L90), with quality weighting body size, age and mitigation. It does not return the last opposite candle.
- **Why it matters:** The POI used for entry (`_find_poi`, engine L188-217) is therefore not the documented ICT block. This is a rule question for the strategy owner. Not changed here, per instructions.
- **Recommended correction:** Owner decision: confirm which definition is intended, then align either the code or the docstring. Do not change silently.

#### M6. Stop-loss "safest" wording does not match the selection rule
- **File:** `grim_hybrid/strategy_engine/stoploss.py` L10-11 (docstring "safest logical"), L133-135 (`min(valid, key=distance)`)
- **Evidence:** The code chooses the **tightest** candidate inside the ATR bounds, which maximises stop-out probability rather than safety. The docstring and the code disagree.
- **Recommended correction:** Owner decision on intent. Document the chosen rule. Not changed here.

#### M7. "PDH/PDL" in take-profit is the last 24 H1 bars, not the previous session day
- **File:** `grim_hybrid/strategy_engine/takeprofit.py` L92-98 (`df_1h["high"].tail(24).max()`), docstring L6 ("PDH/PDL (last 24 H1 bars = previous day)")
- **Evidence:** The "previous day" is a rolling 24-bar window, which ends at the decision bar. It is not calendar- or session-aligned, so PDH/PDL shift with time of day.
- **Recommended correction:** Owner decision on whether to use true prior-day levels (session-aware, using the sessions module).

#### M8. Entry stored post-spread while SL/TP are mid-based
- **File:** `collect_training_data.py` L199, L216, L222-224
- **Evidence:** `entry` is adjusted by half-spread after simulation, but `sl_price` and `tp_price` are not. Any R-based analysis from the CSV uses inconsistent distances. Consistent with H7.
- **Recommended correction:** Store the raw mid entry, the fill entry, and the costs separately. Compute R from the same convention.

#### M9. Hard-coded 0.65 thresholds in code, against the config principle
- **Files:** `train_model.py` L83, L101 (`default=0.65`); `silver_bullet_server.py` L338, L360; EA L46 (`InpMinConfidence = 0.65`)
- **Evidence:** The config header says "NO hardcoded values anywhere else" (config L4-5). These values duplicate the config's `min_confidence: 0.65` and are not linked to it.
- **Recommended correction:** Read from config in every place, or document each as intentionally independent.

#### M10. Horizon is counted in bars and can cross market closures
- **File:** `collect_training_data.py` L140, L205 (`head(future_bars_1m)`), L171 (`n_15m - future_bars_1m // 15`)
- **Evidence:** A 480-bar window on 1m is 8 hours of bars only if there are no gaps. Weekend and holiday closures make the window span days.
- **Recommended correction:** Define the horizon in minutes and exclude windows that cross a closure. (Also see H3.)

#### M11. Synthetic generator is non-reproducible
- **File:** `collect_training_data.py` L247 (`datetime.now()` anchors the series)
- **Evidence:** Output depends on the wall-clock time of the run, so the committed CSV cannot be regenerated bit-for-bit.
- **Recommended correction:** Anchor to a fixed epoch if the synthetic path is kept for smoke tests only.

### LOW

- **L1.** `feature_builder.py` L179-180: `direction` and `potential_direction` are identical. Redundant feature.
- **L2.** `feature_builder.py` L27, L91-97: `silver_bullet` duplicates session flags; several session one-hots are redundant.
- **L3.** `stoploss.py` L86-91 and L108-111: the two liquidity branches are identical (`if` and `elif` do the same thing).
- **L4.** `train_model.py` L25: `cross_val_score` and `TimeSeriesSplit` imported and unused (evidence of an unfinished walk-forward plan, see H5).
- **L5.** `collect_training_data.py` L205, L123: boolean scans over the full frame for every sample (O(N²) runtime). Performance only.
- **L6.** `history_dump.mq5` L84-86: `ok = ok && ...` short-circuits. If H1 fails, M15 and M1 are skipped for that symbol but partial files from earlier runs remain on disk.
- **L7.** `collect_training_data.py` L319 (`--stride` default 2) and L140 (`future_bars_1m` 480) are not in config, so runs are not reproducible from config alone.

---

## 2. Verified correct (do not change)

| Area | Location | Why it is correct |
|---|---|---|
| Closed-bar slicing | `collect_training_data.py` L66-77 | Bars counted as closed when `open + tf <= decision`, matching the EA's `CopyRates(start=1)` (EA L520-522). |
| Decision time | collector L174 | Decision is the close of the 15m bar; 1m entry is the last closed 1m bar at that time. |
| Future window starts at decision | collector L205 | `df_1m["time"] >= cur_time` begins strictly after the last visible bar. No label lookahead. |
| Spread helper uses past bars only | collector L123 | `df_1m["time"] < t`. |
| Ambiguous SL+TP bar | collector L86-111, L211-213 | A bar touching both is dropped, not counted as a loss. Correct intent (see H3 for the related bias). |
| Live EA closed-bar requests | EA L520-522 | `start=1` excludes the forming bar. |
| Live EA execution price | EA L614-616 | ASK for buy, BID for sell. |
| Broker clock validation | server L290-312 | Live uses the exact `gmt_offset` and warns on mismatch. |
| Chronological split within each symbol | `train_model.py` L108-109 | `shuffle=False`, and split order is correct per symbol. |
| Scaler fit on train only | `train_model.py` (`_train_and_eval`) | `fit_transform` on train, `transform` on val and test. |
| Threshold chosen on validation, not test | `train_model.py` L121 | Test metrics use the validation-chosen threshold. |
| Feature schema shared | `feature_builder.py` L25-63, L192-196 | Single canonical order; pack stores `features`; server reads schema from pack (server L221). |
| Shared engine code path | `engine.py` L438-439 | Training and live both call `build_features`. The problem is inputs (C3), not code. |
| Order block lookahead | `order_blocks.py` L53 | Loop bound `n-2` ensures `i+2` is available. |
| Swing confirmation | `market_structure.py` L47 | Swings require `right` bars after them. |
| Liquidity sweep | `liquidity.py` L56-66 | Uses prior `lookback` bars only; reclaim uses closes since the sweep. |
| FVG detection | `fvg.py` L32-58 | Three completed candles; fill measured from later bars only. |
| Premium/discount window | `premium_discount.py` L38-39 | `lookback 50` is below both training (60) and live (100), so the window is identical. |
| Displacement | `displacement.py` L38-45 | Uses `tail(period)` and the last bar. |
| BOS age | `market_structure.py` L63-71 | Age measured from the end of the frame, so it is window-invariant. |
| Dump schema | `history_dump.mq5` L128-138 | Column names match what the collector reads. Prices written at 8 decimals. |
| Dump ordering | `CopyRates` date-range | Returns ascending bars (expected; confirm on a real export). |
| Features are not raw timestamps | collector L415 | Trainer selects only `FEATURE_ORDER` columns, so `symbol`, `timestamp`, `entry`, `sl_price`, `tp_price` do not enter the model. |
| Model pack versions | `train_model.py` L148-154 | Versions recorded; server checks them. |

---

## 3. Prioritised correction plan

Principle for every step: **no ICT rule, filter or threshold changes.** Where a step changes feature values, it requires a retrain, which will be scheduled only after review.

### P0. Stop using current evidence (immediate, no code change)
1. Treat `data/training/training_data.csv` and all committed JSON metrics as synthetic and non-evidential. Add a README note (no deletion).
2. Do not deploy any model whose provenance cannot be stated (C2, M4).

### P1. Restore train/serve parity (before any new training)
3. Decide the canonical history length per timeframe (section 4, Q1). Apply it to collector and EA.
4. Make `volatility.atr()` average over a fixed trailing number of ATR values (C3).
5. Bound `_ltf_mss` to its recent window (C3).
6. Add a parity test: one historical timestamp, collector slice versus live JSON payload, assert identical feature vectors and identical gate outcomes.
7. Fail closed in the server: missing feature, missing model or exception should HOLD, not zero-fill or score-only (H6). Move 0.65 to config (M9).

### P2. Make the dataset trustworthy (dump and collector)
8. Dump: exclude the forming bar; record time offset; export spread; check counts, gaps, duplicates and ordering (H8, H9, H10, C1).
9. Collector: pass spread and commission explicitly; refuse to run with spread 0 unless `--allow-zero-cost` is given (C1).
10. Collector: keep timeouts as a labelled class; use time-based horizons and skip windows crossing gaps (H3, M10).
11. Collector: use broker time for the MT5 range and guard `None` (M1).
12. Align live entry convention and remove or align the EA's second threshold (H7, M8).

### P3. Make validation honest (trainer)
13. Sort the global frame by time before any split (H1).
14. Add purge gaps equal to the label horizon at all split boundaries (H2).
15. Replace the single split with walk-forward validation, with threshold chosen from out-of-fold predictions (H5, H4).
16. Add class weighting or calibrated decisions; report precision, trade count, expectancy in R, profit factor, PR-AUC and Brier score (H4).
17. Assert full feature presence and no NaN (M3).
18. Write a run manifest per model: data hash, code commit, config hash, package versions, metrics (M4).

### P4. Live cadence and reconciliation
19. Align live evaluation cadence with training, or prove equivalence (M2).
20. Log model id, threshold, feature hash and decision path for every trade (H6).

### P5. Owner decisions on strategy text (no change without sign-off)
21. Order-block definition (M5), stop-loss selection rule (M6), PDH/PDL definition (M7).

### P6. Hygiene
22. Remove unused imports, duplicate branches and redundant features after retrain planning (L1-L4, L7).

---

## 4. Decisions needed from the review (ChatGPT / owner)

- **Q1. Canonical history length.** Options: 60/60/30 (current training) or 100/100/100 (current EA). The EA is the more likely production path, but both affect `atr_ratio` and the 1m MSS gate. Retraining is required either way.
- **Q2. Treatment of timeouts.** Keep as a class with realised R at horizon close, or exclude and report separately?
- **Q3. Cost model defaults.** Required fixed spread per symbol, or measured per-bar spread only? Commission and slippage values.
- **Q4. Authoritative confidence threshold.** Server threshold, EA threshold, or both? If both, state the intersection explicitly.
- **Q5. Auto-fallback.** Keep the max-raw-confidence cross-model selection (after calibration), or remove it?
- **Q6. Order block, stop-loss, PDH/PDL definitions** (M5, M6, M7). These are strategy rules and are out of scope for this phase unless the owner says otherwise.

---

## 5. Scope and limits of this audit

- **Read:** `history_dump.mq5` (full), `collect_training_data.py` (full), `train_model.py` (full), `engine.py` (full), `feature_builder.py` (full), `market_structure.py`, `fvg.py`, `liquidity.py`, `order_blocks.py`, `stoploss.py`, `takeprofit.py`, `premium_discount.py`, `displacement.py`, `volatility.py`, `sessions.py` (to L120), `silver_bullet_server.py` (prediction and decision path), `GrimHybridEA_ZMQ.mq5` (request, execution and cadence sections), `config.yaml` (relevant sections).
- **Not audited in depth:** `trade_score.py`, `risk_engine.py`, `decision_log.py`, `server/*` outside the prediction path, the remainder of the EA (panel, trade management), frontend and backend folders (out of scope for Phase 1).
- **Measured:** the committed CSV (row counts, price ranges, TP rate, sort order, duplicates, NaN, split composition, label overlap).
- **Analytic, not measured:** the effect of window length on `atr_ratio` and the 1m MSS gate (C3). These follow from the code and should be confirmed with the parity test in step 6.
- **Not run:** no tests, no training, no export, no MT5 connection. No file in the repository was modified.

---

*End of report. Awaiting ChatGPT review before implementation.*
