# Can Offline RL Learn to Trade an SPY Indicator under Realistic Option Costs?

ELEN E6885 (Reinforcement Learning) final project, Columbia University, Fall 2026.

An offline Double DQN and a pessimistic bootstrap-ensemble entry model trade SPY intraday through real
7-day in-the-money options, using the state of K51, a TradingView indicator ported to Python. Every trade
is executed against 1-minute NBBO quotes (buy at the ask, sell at the bid, $0.65/contract/side) with a
fixed $200 risk. Main finding: no learned policy beats staying flat on two disjoint, pre-registered
300-day test periods, but the agents learn to avoid the indicator's losing signals (+0.7 R/day vs.
following it). The report is in `report/`.

## Layout

| Path                                                                | What it is                                                                                                                                    |
| ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/engine.py`                                                     | SPY bracket simulator on 1-minute bars (entry, stop, target, time limit, forced close)                                                        |
| `src/options_leg.py`                                                | option leg: contract selection, ask/bid or mid fills, sizing, R                                                                               |
| `src/k51/`                                                          | K51 port: **private** (stubs only, see below)                                                                                                   |
| `src/tech/port.py`                                                  | TECH BLOQUE breadth port: **private** (stub with the 45 feature names, see below)                                                         |
| `src/env.py`, `src/transitions.py`, `src/dqn.py`, `src/train_ra.py` | short study: session environment and offline Double DQN (R-A)                                                                                 |
| `src/entry_model.py`                                                | short study: pessimistic ensemble entry model                                                                                                 |
| `src/long/build_grid.py`, `src/long/entry_long.py`                  | long study (2024-12 .. 2026-11), entry model, B1 baseline                                                                                     |
| `src/long/build_grid3.py`                                           | Study 3: untouched 2023-24 test folds on Alpaca bars, K51 vs K51 + breadth                                                                    |
| `src/long/extra.py`                                                 | Study 2b: implied-vol, VIX, time and macro features                                                                                           |
| `src/long/plant.py`                                                 | planted-signal check                                                                                                                          |
| `src/report/`                                                       | figures and tables for the report (`analysis.py`, `curves.py`, `horizon_ic.py`)                                                               |
| `src/news/news_test.py`                                             | news test: pre-registered, not run (the free Alpaca feed returned headlines only from 2026-04-29 on, not the pre-registered 2016–2026 window) |
| `tests/`                                                            | unit tests for the engine and option leg, B1 replay                                                                                           |
| `models/prereg*.json`, `models/*/choice.json`                       | pre-registrations and frozen choices                                                                                                          |
| `ledger.csv`                                                        | every configuration tried (for multiple-testing accounting)                                                                                   |
| `report/`                                                           | LaTeX source (ICML 2025 template) and figures                                                                                                 |

## Indicator ports are private

K51 and TECH BLOQUE are personal TradingView indicators, so their Python ports are not in this public
copy. `src/k51/` and `src/tech/port.py` are stubs: scripts that only need the feature names run, and
anything that recomputes an indicator from bars (`build_grid.py`, `build_grid3.py`) raises `PrivateModule`.

This repository is a single snapshot of the final code. The development history, including the git tags
`frozen-long` and `frozen-s3` that mark the commits made after tuning and before the single test run of
each study (and the commit recorded in `models/freeze.json`), is in the private repository, which has
been shared with the course staff.

## Data (not included)

Market data are licensed and are not redistributed here. To reproduce, obtain:

- SPY and stock 1-minute bars: Massive (Polygon) or Alpaca (SIP feed), into `data/raw/`
- SPY option 1-minute NBBO quotes: ThetaData Options Value, via `src/download_options.py`
- daily VIX / VIX9D / VIX1D: Cboe historical CSVs, into `data/raw/cboe/`

API keys go in a local `.env` file (git-ignored): `MASSIVE_API_KEY`, `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`.

## Reproducing the main results

```bash
python3 -m pytest tests                     # 18 unit tests
python3 -m src.long.build_grid               # long-study grid (needs the private K51 port)
python3 -m src.long.entry_long build && python3 -m src.long.entry_long train
python3 -m src.long.entry_long tune  && python3 -m src.long.entry_long test
python3 -m src.long.build_grid3              # Study 3 (needs the private K51 and TECH ports)
STUDY=3A python3 -m src.long.entry_long build   # then train / tune / test for STUDY=3A and 3B
VEHICLE=shares python3 -m src.long.entry_long train   # shares instead of options (tune / test likewise)
python3 -m src.report.analysis               # figures and numbers in the report
```
