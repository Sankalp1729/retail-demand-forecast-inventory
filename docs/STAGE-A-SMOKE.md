# Stage A smoke protocol

This fixture covers 1200 generated SKU-days. Seed 42. Build lagged features from completed 14-day blocks. Fit the existing forecaster and exercise the inventory simulator on a later synthetic horizon using a fixed stock multiplier of 1.0.

The run checks the production-shaped entry points on fixture inputs. Historical benchmark JSON stays archived and available for comparison. This smoke command uses no external training dataset.

```sh
python smoke_train.py --output runtime/stage-a-smoke
```
