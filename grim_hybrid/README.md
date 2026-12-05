# Grim Hybrid v1

Modular AI trading framework — one Strategy Engine, zero drift between
training and live.  Python 3.11+, MT5 EA client, TCP JSON transport.

## Layout
```
grim_hybrid/
├── config.yaml                       # single source of thresholds/risk/sessions
├── strategy_engine/                  # THE brain (imported by every component)
│   ├── engine.py                     # public entrypoint: analyze() -> SetupResult
│   ├── market_structure.py           # BOS / MSS / CHOCH / swings
│   ├── liquidity.py                  # BSL/SSL + volatility-driven sweeps
│   ├── displacement.py               # impulse / body-ratio / range-ATR
│   ├── fvg.py                        # FVG detect + size/age/fill %
│   ├── order_blocks.py               # OB detect + quality + mitigation
│   ├── premium_discount.py           # premium/discount/OTE
│   ├── sessions.py                   # London KZ, NY AM/PM SB, DST-safe
│   ├── volatility.py                 # ATR, avg candle, speed, regime
│   ├── stoploss.py                   # multi-location SL evaluator
│   ├── takeprofit.py                 # liquidity / PDH-PDL / ADR TP
│   ├── trade_score.py                # weighted per-component scoring
│   ├── feature_builder.py            # SetupResult -> ML feature vector
│   └── utils.py
├── server/silver_bullet_server.py    # thin TCP orchestrator (no logic)
├── collector/collect_training_data.py
├── trainer/train_model.py
├── risk/risk_engine.py
├── models/                           # xauusd_model.pkl, ..., fallback_model.pkl
├── mt5/GrimHybridEA_ZMQ.mq5          # execution-only EA
├── data/training/*.csv
└── tests/
```

## Install

```bash
pip install -r grim_hybrid/requirements.txt
```

`scikit-learn` and `xgboost` are **pinned** to the versions the models were
trained with. A model loaded under a different version can silently
mis-predict. Check any time (no server needed):

```bash
python grim_hybrid/scripts/check_models.py   # exit 0 = all models reached + versions match
```

For MT5 data collection (Windows only):
```bash
pip install MetaTrader5
```

## Quick start (dev / no MT5)

```bash
# 1. Generate synthetic training data + a smoke-trained fallback model
python grim_hybrid/collector/collect_training_data.py --synthetic --out grim_hybrid/data/training/synthetic_smoke.csv
python grim_hybrid/trainer/train_model.py grim_hybrid/data/training/synthetic_smoke.csv

# 2. Run the server
python grim_hybrid/server/silver_bullet_server.py

# 3. Run tests
python -m pytest grim_hybrid/tests -q
```

## Production (with MT5)

```bash
# Open MT5 -> log into your broker -> then:
python grim_hybrid/collector/collect_training_data.py --years 5 --out grim_hybrid/data/training/real_<date>.csv
python grim_hybrid/trainer/train_model.py grim_hybrid/data/training/real_<date>.csv
python grim_hybrid/scripts/check_models.py
python grim_hybrid/server/silver_bullet_server.py
```

Model `.pkl` files are **local artifacts** (git-ignored); only the metrics
`.json` files are tracked. Don't change `config.yaml` thresholds or engine
code between collecting and training - if you do, re-collect.

The collector requires `--out`, refuses to replace an existing file without
`--overwrite`, and always refuses `data/training/training_data.csv` (a
synthetic smoke file, not evidence). History CSVs and the training CSV are
validated on load and the run fails closed on any problem. The trainer
uses one time-sorted split across all symbols (64/16/20) with an 8-hour
embargo between periods.

Attach `mt5/GrimHybridEA_ZMQ.mq5` to any chart and set `InpServerIP` to
the machine running the Python server.

Runtime artifacts in `grim_hybrid/logs/` (git-ignored):
- `model_status.json` - "Models Reached" result from the last start
- `decisions_YYYYMMDD.csv` - every decision (NY trading date)
- `account_state.json` - live exposure / daily caps (survives restarts)

## Core guarantees

- **One brain** — every downstream component calls
  `StrategyEngine.analyze(...)`. There is no other place where a trading
  decision is made.
- **No drift** — the collector and the live server both call
  `feature_builder.build_features(setup, config)`; feature columns are
  byte-identical.
- **No hardcoded pips** — sweep depth, FVG size, OB body etc. are all
  functions of ATR (see `config.yaml -> thresholds.*.atr_factor`).
- **Closed bars only** — the EA sends `CopyRates(..., start=1)` and the
  collector slices by bar close time, so training and live see the same bars.
- **Risk caps enforced live** — the EA reports `POSITION_STATE` each tick;
  the server applies `max_concurrent_trades` / `max_daily_trades` /
  `max_daily_loss_pct` before every entry and returns `risk_pct`.
- **Silver Bullet entry gate** (`config.yaml -> entry_filters`, each switchable):
  killzone only (London KZ 02-05, NY AM 10-11, NY PM 14-15 NY time) ->
  reclaimed 15m sweep within the last hour (structure-only fades lose one grade)
  -> 1m market-structure shift -> retrace into an aligned, intact 15m FVG/OB
  -> score >= 0.55. Every HOLD logs which filter blocked it (`filter_failed`).
- **Broker clock handled** — MT5 times are broker server time; the EA sends
  its GMT offset live and `broker_clock` (default `ny_plus_7`) converts
  history. The server prints `BROKER CLOCK MISMATCH` if the two disagree.
- **Rich `SetupResult`** — every score, SL/TP candidate, session,
  displacement and volume metric is exposed for logging, dashboarding
  and future backtesting.
