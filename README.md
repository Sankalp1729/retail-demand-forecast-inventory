# Demand Forecasting and Inventory Optimisation

## Problem

Forecast daily units for 30 SKUs in one UK e-commerce channel. The pooled XGBoost model uses log-transformed targets, historical SKU demand, weekday and month. The seasonal-naive baseline repeats demand from the last occurrence of each weekday.

## Decision

Set the replenishment buffer under a 90% service target, with a seven-day supplier lead time. The retrospective comparison calculates the stock cost at a common service level by interpolating between two complete policies bracketing 90%.

## Results

The [UCI Online Retail dataset](https://doi.org/10.24432/C5BW33) covers an online giftware retailer. The pipeline uses positive UK purchases, excludes cancellations and selects the top SKUs before the inventory validation period. Six rolling 14-day origins cover 12 September to 4 December 2011. Training at each origin uses only completed earlier horizons. TSB estimates the chance of demand and the typical size of a nonzero order day. [TSB paper](https://pure.rug.nl/ws/portalfiles/portal/145394864/Intermittent_demand_Linking_forecasting_to_inventory_obsolescence.pdf)

| Forecast metric | Seasonal naive | XGBoost | TSB |
| --- | ---: | ---: | ---: |
| Holdout WAPE | 113.18% | 80.82% | 96.32% |
| Seasonal MASE | 0.974 | 0.688 | 0.825 |
| Empirical coverage of nominal 90% intervals | 90.44% | 90.63% | 89.68% |
| Mean interval width (units) | 250.7 | 160.1 | 186.9 |

WAPE divides total absolute error by units sold and can exceed 100% during spiky demand. Seasonal MASE scales each origin's absolute errors by past seven-day differences. Interval radii came from completed validation horizons and stayed fixed through holdout.

| Simulated inventory result | Seasonal naive | XGBoost | TSB |
| --- | ---: | ---: | ---: |
| Holdout fill with the validation-selected buffer | 90.92% | 84.06% | 87.14% |
| Mean daily on-hand units at 90% expected holdout fill | 33,545 | 32,145 | 28,023 |

The common-service result interpolates between two complete simulated policies per model. Each interpolation matches 90% fill in expectation on the same realised demand path. Its weights are retrospective. The first row reports the realised holdout service of each buffer selected on validation. The simulator assumes lost sales, a seven-day lead time and Monday order-up-to decisions. [Frozen protocol](PHASE3_PROTOCOL.md)

## What did not work

The validation-selected XGBoost buffer reached 84.06% holdout fill. TSB held the least stock in the retrospective comparison at 90% service.

## Limitations

Stock and service are simulated. The matched-service weights use realised holdout demand. Prediction intervals were evaluated separately from uncertainty in aggregate metrics.

## Reproduce in three commands

```powershell
python -m pip install --require-hashes -r requirements-lock.txt
python fetch_data.py
python phase3_forecast.py
```

## Evidence index

- [Phase 3 metrics, intervals and matched-service brackets](artifacts/phase3-forecast-2026-12-10.json)
- The dated Phase 3 run folder contains the validation receipt, simulated inventory frontier CSV and holdout intervals CSV.
- [Historical metrics](artifacts/metrics.json) and [historical charts](artifacts/results.png) record the earlier comparison at unequal fill rates.

## Standalone checkout

The data fetcher restores the pinned benchmark input. For an independent replay, use a clean checkout of the executable commit named in the Phase 3 report. The runner verifies the archive and creates a new evidence directory.

## Data licences

UCI labels Online Retail “Creative Commons Attribution 4.0 International”. Credit Daqing Chen and the UCI Machine Learning Repository. MIT applies to the project code. [UCI dataset and licence](https://archive.ics.uci.edu/dataset/352/online%2Bretail)

## Model artifact integrity

Joblib deserializes pickle. Use artifacts and manifests from a trusted local training run. For a known older artifact, `python -m model_artifact path/to/model.joblib` creates its adjacent SHA-256 manifest. The digest verifies the bytes read from disk before the API deserializes them.

## AI assistance

Codex assisted with code, documentation and local tests. Saved reports record the commands and measured results. Codex also assisted with the synthetic smoke checks and Stage A packaging.

[Stage A smoke protocol](docs/STAGE-A-SMOKE.md) · [Learning notes](docs/LEARN/stage-a.md).
