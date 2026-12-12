# Stage B4 learning notes

The two-year archive supplies prior-year history, and rolling validation freezes replenishment choices before the later replay. A disjoint random SKU sample checks whether the operating winner changes with the portfolio.

## Interview questions

1. Why can lower WAPE raise inventory cost? WAPE weights absolute error. Stock depends on buffer size, direction of error and timing.
2. What is the retrospective equal-fill result? It interpolates two policies in expectation on the observed holdout, while the primary policy uses the validation-selected multiplier.
3. Why block bootstrap by week? Daily demand and ordering share a weekly cycle, so whole weeks preserve within-week dependence.

## Break-it exercises

Remove the prior-year column and check forecast construction. Widen the buffer grid and inspect holdout stock only after freezing a protocol. Repeat the weekly bootstrap from the same seed.

## Whiteboard sketch

```text
UCI two-year sales → product-day panel → top and random cohorts
Prior-year and weekly lags → five forecasting methods
Validation weeks → buffer and residual radii → freeze receipt
Holdout weeks → realized fill, stock, WAPE and coverage
Paired weekly resamples → intervals and cost sweep
```
