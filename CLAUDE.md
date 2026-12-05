# CLAUDE.md — GRIM HYBRID (read at the start of every session)

Read these first, in order:
1. `GRIM_HYBRID_MASTER_HANDOFF.md`: project, architecture, strategy, pipeline, status, roadmap
2. `STAGE1_RECOVERY_REPORT.md`: exactly what Stage 1 changed and what is still unverified
3. `handoff/stage1/GRIM_STAGE1_VERIFICATION_CHECKLIST.md`: the 4 pending sign-off checks (V1–V4)

## Roles and process
- Owner: Cydney. ChatGPT leads architecture, planning and review; Claude is the implementation engineer.
- Work only inside the stage the owner has approved. Deliver a patch + report, then **stop and wait for review**.
- Current state: Phase 1 / Stage 1 is code-complete and provisionally accepted; final sign-off waits on V1–V4. **Phase 2 is not approved.**

## Hard rules (unless the owner explicitly says otherwise for a task)
- Do not change ICT strategy rules, entry filters, session definitions, thresholds, SL/TP logic, score weights or risk parameters.
- Do not train or retrain models. Do not collect or export historical data. Do not modify `grim_hybrid/mt5/history_dump.mq5`.
- Do not place live or demo trades. Do not enable `models.allow_fallback_trading`.
- Never mark a model pack `validation.status = "VALIDATED"` without the evidence-backed validation stage.
- Do not merge into `main`, do not push to `main`, do not rewrite or reset existing history.
- Do not delete or overwrite `grim_hybrid/data/training/training_data.csv` (synthetic; never use it as evidence).
- Fail closed: missing or invalid inputs → HOLD with a logged reason. No silent zero-fill or defaults.
- Never skip or hide a failing test; report failures exactly.
- Never claim something is verified (compile, XGBoost, integration) unless it was actually run.

## Confirmed Stage 1 decisions (keep)
Zero spread accepted; missing/invalid spread HOLDs · `min_confidence: 0.65` is the only threshold · pack thresholds never override config · decision time = close of newest closed M1 bar · unvalidated symbol model HOLDs (no fallback) · stale/incomplete history HOLDs · canonical windows 100/100/100.

## Running tests
```bash
pip install -r grim_hybrid/requirements.txt pytest
cd grim_hybrid && python -m pytest tests -rs -q
```
Expected on the Stage 2 branch: 197 passed + 4 skipped (no local `.pkl` packs) or 201 passed (with packs and pinned versions). Stage 1 alone was 130 + 4 skipped. The full suite takes about 28 minutes. Run from `grim_hybrid/`; `backend/pytest.ini` is for the web app and needs pytest-xdist.

## Facts worth knowing
- Transport is plain TCP on port 5555 (the `_ZMQ` name is historical).
- The engine never reads `MarketData.spread`; spread is validated, not used.
- Parity tests prove code-path parity on **synthetic** data only.
