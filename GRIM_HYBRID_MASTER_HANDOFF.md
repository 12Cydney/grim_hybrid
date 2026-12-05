# GRIM HYBRID — Master Handoff

**Owner:** Cydney (CYDNEYTRADES) · **Repo:** `12Cydney/grim_hybrid`
**Handoff branch:** `stage1-handoff` · **Base:** `main` @ `37535db`
**Written:** 2026-12-03, at the end of Phase 1 / Stage 1 (code complete, local verification pending).

This is the single document a new person or a fresh Claude Code session should read first. For exactly what Stage 1 changed, read `STAGE1_RECOVERY_REPORT.md`. For session rules, read `CLAUDE.md`.

---

## 1. What GRIM HYBRID is

An algorithmic trading system for MetaTrader 5 that combines:
- a **rule-based ICT / Silver Bullet strategy engine** (Python) that finds and grades setups, and computes entry, SL and TP;
- a **machine-learning filter** (XGBoost, one model per symbol plus a global fallback) that estimates whether a setup reaches TP before SL;
- a **risk engine** that sizes the trade and enforces daily and exposure limits;
- a **thin MQL5 Expert Advisor** that only sends market data and executes the server's decision.

Symbols: XAUUSD, NAS100, US30, EURUSD, GBPUSD, USDJPY, AUDUSD (broker aliases in `config.yaml`).

**Trading status: NOT trading.** No model is validated. Since Stage 1 the server answers HOLD for every decision until a model pack carries an evidence-backed `VALIDATED` marker, and nothing produces that marker yet. This is intentional.

---

## 2. Project history

| When | What |
|---|---|
| Before 2026-07 | Monolithic "Silver Bullet" ML server (`silver_bullet_zmq.py`) and EA for XAUUSD. Fixes recorded then: EA receive buffer 4 KB → 64 KB, signal latch, `ChartRedraw()`. |
| 2026-07-19 | **Grim Hybrid v1** refactor (`memory/PRD.md`): one `strategy_engine` shared by server, collector and trainer; 73-feature builder; per-symbol models + fallback; risk engine; EA v4.x as a dumb executor. Models were **smoke-trained on synthetic data** (4,730 rows). |
| 2026 (later) | Web dashboard (`frontend/`, `backend/`) added in commit `37535db` ("advanced web dashboard"). Not part of the trading path. |
| 2026-12-03 | **Phase 1 audit** (`handoff/stage1/GRIM_PHASE1_AUDIT.md`): 40 findings. Key: committed dataset is synthetic; labels cost-free by default; train/live window mismatch (60/60/30 vs 100/100/100); invalid fallback validation; overlapping labels; silent live fallbacks. |
| 2026-12-03 | **Stage 1** implemented: train/live parity + fail-closed model decisions (commit `8532336`). |
| 2026-12-03 | **Stage 1 corrections** after owner review: config threshold authority, fail-closed spread (commit `7cb83e5`). Provisionally accepted; final sign-off waits on 4 local checks. |

Process: ChatGPT leads architecture, planning and review; Claude implements. The owner approves every stage. No stage starts without approval.

---

## 3. Architecture

```
 MT5 terminal (Windows)                          Python (same box or VPS)
 ┌──────────────────────────┐   TCP JSON :5555  ┌──────────────────────────────────────┐
 │ GrimHybridEA_ZMQ.mq5     │ ───────────────▶  │ server/silver_bullet_server.py       │
 │  every 20 s (timer):     │  PRICE_DATA_MTF   │  prepare_setup():                    │
 │  CopyRates(start=1,100)  │  PING             │    parity.check_windows (100 closed  │
 │  H1/M15/M1 closed bars,  │  POSITION_STATE   │     bars, sorted, not stale)         │
 │  spread, TimeCurrent,    │                   │    spread validation                 │
 │  gmt_offset              │ ◀───────────────  │    strategy_engine.analyze()         │
 │  executes BUY/SELL with  │  action, SL, TP,  │    parity.eligibility_reason         │
 │  server SL/TP + risk_pct │  risk_pct, reason │    feature_builder (73 features)     │
 │  own checks: spread,     │                   │  ModelRegistry.select() (VALIDATED)  │
 │  cooldown, 1 position    │                   │  _predict() (strict schema)          │
 └──────────────────────────┘                   │  threshold = config min_confidence   │
                                                │  risk_engine guardrails + sizing     │
 history_dump.mq5 (script) ─▶ CSV ─┐            │  decision_log -> logs/decisions_*.csv│
                                   ▼            └──────────────────────────────────────┘
 collector/collect_training_data.py  (same engine + same parity rules as live)
        ▼ data/training/training_data.csv
 trainer/train_model.py ─▶ models/<symbol>_model.pkl + fallback_model.pkl
```

Despite the `_ZMQ` name, transport is **plain TCP** (`socketserver` in Python, `ws2_32.dll` in the EA). There is no ZMQ dependency.

### Code map (`grim_hybrid/`)
| Path | Role |
|---|---|
| `config.yaml` | Single source of symbols, sessions, thresholds, entry filters, score weights, risk, model policy, history windows |
| `strategy_engine/engine.py` | `StrategyEngine.analyze(MarketData) -> SetupResult`: the brain |
| `strategy_engine/{market_structure,liquidity,fvg,order_blocks,displacement,premium_discount,volatility,sessions,stoploss,takeprofit,trade_score}.py` | ICT detectors, scoring, SL/TP |
| `strategy_engine/feature_builder.py` | `FEATURE_ORDER` (73) + `build_features()`; raises on any uncomputed feature |
| `strategy_engine/parity.py` | **Stage 1**: canonical windows, window checks, eligibility rule shared by collector and server |
| `server/silver_bullet_server.py` | TCP orchestrator, model registry and selection, prediction, decision |
| `server/decision_log.py` | Per-NY-day decision CSVs |
| `risk/risk_engine.py` | Sizing, guardrails, position book (persisted) |
| `collector/collect_training_data.py` | Historical replay → labelled samples (MT5, `--from-csv`, or `--synthetic`). Stage 2: `--out` required, `training_data.csv` always refused, `--overwrite` needed to replace a file, inputs validated on load (`collector/validation.py`), `<out>.stats.json` counts timeout/ambiguous |
| `trainer/train_model.py` | Per-symbol + fallback XGBoost. Stage 2: CSV validated, no `fillna`, one time-sorted global split (64/16/20) with 8h embargo shared by all models |
| `scripts/check_models.py` | Pre-flight: packs load, library versions match |
| `mt5/GrimHybridEA_ZMQ.mq5` | Execution-only EA |
| `mt5/history_dump.mq5` | MT5 script exporting H1/M15/M1 CSVs (**do not modify** without approval) |
| `models/` | Only metric JSONs are tracked; `.pkl` packs live on the owner's machine (untracked) |
| `data/training/training_data.csv` | **Synthetic** smoke dataset, tracked by mistake; keep, never treat as evidence |
| `tests/` | pytest suite (134 tests) |
| `GUIDE.md` | Operator guide |

`frontend/` and `backend/` (web dashboard) and the root `tests/` package are outside the trading path and were not audited.

---

## 4. Trading strategy (as implemented; do not change without approval)

All values come from `config.yaml`. Times are New York time, DST-safe.

**Inputs:** 100 closed bars each of H1, M15, M1 (Stage 1 canonical windows).

**Direction**
- *Sweep trigger:* a 15m bar takes the prior 20-bar high/low by ≥ 0.15 × ATR(15m) (the sweep may be on any of the last 4 closed 15m bars, `recent_bars: 4`). It counts only if price **reclaimed** the level (`require_sweep_reclaim: true`). Sell-side sweep → long; buy-side → short.
- *Structure trigger:* a 15m break of the 10-bar high/low is **faded**, unless the 1h BOS direction is against the fade (`block_counter_htf_bias: true`). Structure-only setups are **penalized** by 0.10 score.

**Entry filters (all required)**
1. Killzone: London KZ 02:00–05:00, NY AM Silver Bullet 10:00–11:00, NY PM Silver Bullet 14:00–15:00.
2. 1m market-structure shift: a 1m swing (2 bars each side) broken by a 1m close within the last 10 bars, off the low/high.
3. Point of interest: an aligned 15m FVG (≥ 0.10 × ATR, ≤ 40 bars old) or order block, not closed through.
4. 1m retrace into the POI within 15 bars (tolerance 0.10 × ATR).
5. Setup score ≥ `min_setup_score` 0.55. Weighted components: bias .15, liquidity .20, displacement .10, FVG .10, OB .10, session .15, volatility .05, premium/discount .10, LTF confirmation .05.

**Stop-loss:** candidates behind swept liquidity, last swing, OB edge, signal-bar extreme (each + 0.1 ATR buffer), ATR × 1.5. Picks the **tightest** within 0.5–4.0 × ATR, else the widest clamped.
**Take-profit:** opposite liquidity, range high/low, "PDH/PDL" (last 24 H1 bars), 0.5 × ADR. Picks the **closest** with R:R ≥ 2.0, else an R:R-2.0 floor.
**ML filter:** model `p(TP)` ≥ `min_confidence` **0.65** (config, sole authority) **and** predicted class TP.
**Risk:** base 1% (0.25–2%), max 3 concurrent, 10 trades/day, 4% daily loss, breakeven at 1R, trail from 1.5R by 0.5 ATR.

Audit notes on definitions (owner decisions pending, not changed): OB = highest-quality block rather than "last opposite candle" (M5); "safest" SL is actually tightest (M6); PDH/PDL is a rolling 24-bar window (M7).

---

## 5. Data and ML pipeline

1. **Export:** `history_dump.mq5` → `MQL5/Files/grim_hybrid_history/<SYM>_{H1,M15,M1}.csv` (`time` = broker server time). Audit issues: includes the forming bar, no spread column, no gap/count checks, no recorded GMT offset (H8–H10, C1).
2. **Collect:** `collect_training_data.py` (`--from-csv DIR`, MT5 bindings, or `--synthetic`). Walks 15m closes, skips non-killzone times, evaluates via `evaluate_at()` (same windows and eligibility as live), labels by replaying up to 480 1m bars: TP first = 1, SL first = 0, both in one bar = dropped, neither = dropped (H3); dropped outcomes are counted in `<out>.stats.json`. Requires `--out` (Stage 2).
3. **Train:** `train_model.py` → per-symbol + fallback XGBoost, one global time-sorted 64/16/20 split with an 8h embargo (Stage 2; walk-forward and the other Stage 3 checks are still open), F1-picked threshold (now ignored live).
4. **Serve:** server loads packs; only `VALIDATED` packs may score; threshold = config 0.65.

**Current data/model status:** the only dataset is synthetic. The committed metric JSONs show precision/recall 0 on 5 of 7 symbols (models predicting SL for everything). Local `.pkl` packs were trained on 60/60/30 windows (pre-Stage-1) and on synthetic data. They are **not valid** for the current 100-bar features and must never be marked VALIDATED.

---

## 6. Current development status

| Area | Status |
|---|---|
| Phase 1 audit | Done (`handoff/stage1/GRIM_PHASE1_AUDIT.md`) |
| Stage 1 code | Done; branch `stage1-handoff`, commits `8532336` + `7cb83e5` |
| Stage 1 sandbox tests | 130 passed, 0 failed, 4 skipped (skips need local `.pkl`) |
| Stage 2 data-pipeline fixes | Code done; branch `stage2-data-pipeline-fixes`, commit `a41cba9` (pushed, not merged, PR not opened). Collector `--out`/`--overwrite`/protected file, load-time validation, no `fillna`, global split + 8h embargo |
| Stage 2 tests | 197 passed, 0 failed, 4 skipped (same `.pkl` skips) |
| Stage 1 owner decisions | All 8 confirmed (see `STAGE1_RECOVERY_REPORT.md` §2) |
| **Stage 1 sign-off** | **Pending V1–V4** on the owner's Windows machine: EA compile, real XGBoost load/predict, 4 local tests, EA↔server HOLD-only integration (`handoff/stage1/GRIM_STAGE1_VERIFICATION_CHECKLIST.md`) |
| Merge to main | **Not done, not approved** |
| Live/demo trading | None; system HOLDs by design |

---

## 7. Roadmap

Order and scope are proposals from the audit's correction plan. Each stage needs owner approval before it starts.

1. **Stage 1 sign-off:** run V1–V4, fix only what they expose, then the owner approves the merge.
2. **Data trustworthiness** (audit P2: C1, C2, H3, H7–H10, M1, M8, M10): history dump fixes (no forming bar, spread + GMT offset export, count/gap/duplicate checks), explicit spread/commission/slippage in labels, timeout labels, consistent entry/fill convention, dataset provenance.
3. **Honest validation** (audit P3: H1, H2, H4, H5, M3, M4): time-sorted global split, purge/embargo, walk-forward, expectancy/profit-factor/PR-AUC/calibration, run manifests. **This stage defines and writes the evidence-backed `VALIDATED` marker** (D6).
4. **Real-data training** on MT5 history under the new pipeline; mark packs VALIDATED only with the evidence.
5. **Cadence alignment** (M2) and broker-clock verification (H10).
6. **Owner strategy decisions** (M5–M7) — strategy text vs code; no silent changes.
7. Later (PRD backlog): backtester on the same engine, walk-forward optimizer, read-only dashboard integration.

---

## 8. Recovery guide for a fresh Claude Code session (laptop)

### 8.1 Get the branch
**If `stage1-handoff` is already on GitHub:**
```bash
git clone https://github.com/12Cydney/grim_hybrid.git && cd grim_hybrid
git checkout stage1-handoff
```
**If it is not (it could not be pushed from the cloud session), restore it from the bundle in the handoff zip:**
```bash
cd grim_hybrid                       # your existing clone, main at 37535db
git status                           # must be clean; commit or stash your own work first
git bundle verify /path/to/stage1-handoff.bundle
git fetch /path/to/stage1-handoff.bundle stage1-handoff:stage1-handoff
git checkout stage1-handoff
git log --oneline -4                 # expect the handoff commit, 7cb83e5, 8532336, 37535db
git push -u origin stage1-handoff    # optional: publish the branch (do NOT merge to main)
```
**Fallback without the bundle** (patches are in the handoff zip under `handoff/stage1/patches/`):
```bash
git checkout -b stage1-handoff 37535db
git apply grim_stage1.patch             && git add -A grim_hybrid && git commit -m "Stage 1: train/live parity and fail-closed model decisions"
git apply grim_stage1_corrections.patch && git add -A grim_hybrid && git commit -m "Stage 1 corrections: config threshold authority, fail-closed spread"
# then copy the handoff docs (GRIM_HYBRID_MASTER_HANDOFF.md, STAGE1_RECOVERY_REPORT.md, CLAUDE.md, handoff/) from the zip and commit them
```
Commit hashes will differ from `8532336`/`7cb83e5`, but the content is identical (verify with `git diff 37535db HEAD -- grim_hybrid` against `grim_stage1_cumulative.patch`).

### 8.2 Environment
```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r grim_hybrid/requirements.txt pytest  # pins scikit-learn 1.9.0, xgboost 3.2.0
cd grim_hybrid && python -m pytest tests -rs -q     # Stage 2 branch: expect 197 passed + 4 skipped, or 201 passed with your .pkl packs
```
Run pytest from `grim_hybrid/`, not `backend/` (that `pytest.ini` needs pytest-xdist).

### 8.3 First prompt for the new session (copy/paste)
> Read CLAUDE.md, GRIM_HYBRID_MASTER_HANDOFF.md and STAGE1_RECOVERY_REPORT.md. We are on branch stage1-handoff. Stage 1 is code-complete and provisionally accepted; final sign-off needs checklist items V1–V4 in handoff/stage1/GRIM_STAGE1_VERIFICATION_CHECKLIST.md. Do not start Phase 2, do not change strategy or risk rules, do not train, do not merge or push to main. Start by running the test suite and reporting the result.

### 8.4 Integrity check
`handoff/stage1/MANIFEST.sha256` lists checksums of every handoff file. From the repo root: `sha256sum -c handoff/stage1/MANIFEST.sha256` (Git Bash/WSL on Windows).
