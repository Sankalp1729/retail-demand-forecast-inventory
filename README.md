# Demand Forecasting and Inventory Optimisation

## Stage B4 two-year replay

Online Retail II adds the prior-year seasonal signal. Weekly forecasts feed inventory with seven-day lead time. The validation rule selects the buffer closest to 90% service and freezes it before the holdout. Forecasts are evaluated on nonoverlapping 14-day windows. The second portfolio samples a separate 30 SKUs before validation.

| Simulated portfolio | Model | WAPE | MASE | Frozen-policy fill | Average daily stock | Nominal 90% interval coverage |
|---|---|---:|---:|---:|---:|---:|
| top 30 | seasonal naive | 120.08% | 0.880 | 97.33% | 107,548 | 88.73% |
| top 30 | last year | 170.98% | 1.215 | 97.90% | 106,317 | 88.37% |
| top 30 | tsb | 100.94% | 0.723 | 97.52% | 113,106 | 87.42% |
| top 30 | croston sba | 100.23% | 0.726 | 97.46% | 114,633 | 85.20% |
| top 30 | gradient boosting | 81.68% | 0.576 | 97.31% | 139,970 | 88.33% |
| random 30 | seasonal naive | 119.99% | 0.838 | 98.33% | 9,300 | 92.34% |
| random 30 | last year | 174.55% | 1.503 | 99.45% | 12,115 | 89.92% |
| random 30 | tsb | 100.45% | 0.743 | 98.00% | 8,578 | 89.48% |
| random 30 | croston sba | 103.48% | 1.110 | 98.02% | 9,193 | 89.92% |
| random 30 | gradient boosting | 84.85% | 0.635 | 97.97% | 8,860 | 87.30% |

Weekly bootstrap bounds, ADI/CV² class breakdowns, the 90%-fill retrospective mixtures where bracketed, and holding-versus-stockout sweeps are in the saved report. The older one-year evaluation stays in the historical section. [Stage B4 evidence](reports/stage-b4-2026-12-12.json) · [Frozen protocol](protocols/stage-b4-v3.json) · [Daqing Chen, UCI Online Retail II, CC BY 4.0](https://doi.org/10.24432/C5CG6D)

Reproduce with `python stage_b4.py --fetch --output runtime/stage-b4-reproduction` from a clean checkout with the locked environment. Sales by SKU-day omit lost demand and cannot measure it directly. Inventory and costs are simulated.

Gradient boosting had the lowest WAPE in both portfolios. For the top-volume SKUs it held 139,970 units at 97.31% fill, while the 52-week baseline held 106,317 at 97.90% fill. The 52-week baseline had the lowest simulated cost across the reported ratios for the top-volume portfolio. TSB had the lowest cost across the same ratios for the random portfolio. [Stage B4 learning notes](docs/LEARN/stage-b4.md)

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
