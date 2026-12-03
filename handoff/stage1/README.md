# handoff/stage1 — index

| File | What it is | Status |
|---|---|---|
| `GRIM_PHASE1_AUDIT.md` | Phase 1 audit: 40 findings + prioritised correction plan | Reference (Stage 1 resolved C3, part of H6; the rest are open) |
| `GRIM_STAGE1_REPORT.md` | Stage 1 implementation report | Historical. Its Q1–Q5 are now **decided** (see `STAGE1_RECOVERY_REPORT.md` §2); its `use_model_threshold: true` text is **superseded** by the corrections |
| `GRIM_STAGE1_CORRECTIONS_REPORT.md` | Correction pass (threshold authority, spread, evidence scope, environment) | Current |
| `GRIM_STAGE1_VERIFICATION_CHECKLIST.md` | V1–V4 local verification steps and pass criteria | **Open — do these next** |
| `GRIM_STAGE1_SIGNOFF_DRAFT.md` | Sign-off draft with V1–V4 pending | Draft, not signed off |
| `verify_stage1_local.py` | Read-only helper for V2 (`models`) and V4 (`decisions`) | Tool; not imported by the app |
| `patches/grim_stage1.patch` | Stage 1 code (== commit `8532336`) | |
| `patches/grim_stage1_corrections.patch` | Corrections (== commit `7cb83e5`), applies on top of the above | |
| `patches/grim_stage1_cumulative.patch` | Both, against `37535db` | |
| `test_results/stage1_test_results.txt` | Stage 1 run: 115 passed, 4 skipped | Historical |
| `test_results/stage1_correction_test_results.txt` | After corrections: 130 passed, 4 skipped | |
| `test_results/stage1_branch_test_results.txt` | On committed branch @ `7cb83e5`: 130 passed, 4 skipped | Latest |
| `MANIFEST.sha256` | Checksums of every handoff file and every Stage 1 code file (run `sha256sum -c` from repo root) | |

Paths such as `/home/claude/...` in the reports and logs refer to the cloud sandbox where the work was done.
