"""Evaluate retail forecast accuracy, intervals and simulated equal-service stock."""

import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from math import ceil

import numpy as np
import pandas as pd

from train import FOLDS, HORIZON, LEAD_DAYS, OUT, ROOT, SKU_COUNT, TARGET_FILL, examples, read_sales, simulate, train_model

FROZEN = "e17080b058dfef576bc030c2e914c5e60fcfd73e"
MODELS = ("seasonal_naive", "gradient_boosting", "tsb")
BUFFER_GRID = np.arange(41) / 4
INTERVAL_COVERAGE = .90
TSB_SMOOTHING = .10


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def tsb(history):
    result = []
    for units in np.asarray(history, dtype=float).T:
        positive = np.flatnonzero(units > 0)
        if not positive.size:
            result.append(0.0)
            continue
        first = positive[0]
        probability, size = 1 / (first + 1), units[first]
        for observed in units[first + 1:]:
            probability += TSB_SMOOTHING * (float(observed > 0) - probability)
            if observed > 0:
                size += TSB_SMOOTHING * (observed - size)
        result.append(probability * size)
    return np.asarray(result)


def forecast_at(demand, origin, training_blocks):
    for day in range(28, origin - HORIZON + 1, LEAD_DAYS):
        if day not in training_blocks:
            training_blocks[day] = examples(demand, day)
    available = pd.concat(training_blocks.values())
    model = train_model(available)
    batch = examples(demand, origin, include_target=False)
    batch["gradient_boosting"] = np.expm1(model.predict(batch.drop(columns=["date", "sku"]))).clip(0)
    batch["tsb"] = np.tile(tsb(demand.iloc[:origin]), HORIZON)
    return batch


def evaluation_frame(demand, forecasts, start, stop):
    blocks = []
    for origin in range(start, stop, HORIZON):
        ahead = forecasts[origin][["date", "sku", "lead_day", *MODELS]].copy()
        history = demand.iloc[:origin].to_numpy()
        seasonal_scale = np.abs(history[7:] - history[:-7]).mean(axis=0)
        ahead["scale"] = np.tile(seasonal_scale, HORIZON)
        ahead["actual"] = demand.iloc[origin:origin + HORIZON].to_numpy().ravel()
        ahead["origin"] = demand.index[origin]
        blocks.append(ahead)
    return pd.concat(blocks, ignore_index=True)


def interval_radii(validation):
    radii = {}
    for name in MODELS:
        radii[name] = {}
        errors = validation.assign(error=(validation["actual"] - validation[name]).abs())
        for sku, rows in errors.groupby("sku", sort=True):
            rank = ceil((len(rows) + 1) * INTERVAL_COVERAGE)
            if rank > len(rows):
                raise ValueError(f"Insufficient completed calibration forecasts for SKU {sku}")
            radii[name][sku] = float(np.sort(rows["error"].to_numpy())[rank - 1])
    return radii


def forecast_metrics(holdout, radii):
    results = {}
    valid = holdout["scale"] > 0
    for name in MODELS:
        radius = holdout["sku"].map(radii[name])
        error = (holdout["actual"] - holdout[name]).abs()
        low, high = (holdout[name] - radius).clip(lower=0), holdout[name] + radius
        covered = holdout["actual"].between(low, high)
        holdout[f"{name}_lower"] = low
        holdout[f"{name}_upper"] = high
        results[name] = {"wape": float(error.sum() / holdout["actual"].sum()),
                         "seasonal_mase": float((error[valid] / holdout.loc[valid, "scale"]).mean()),
                         "interval_coverage": float(covered.mean()), "mean_interval_width_units": float((high - low).mean()),
                         "coverage_by_lead_week": {str(int(k)): float(v) for k, v in
                                                   covered.groupby((holdout["lead_day"] - 1) // 7 + 1).mean().items()}}
    return results, int((~valid).sum())


def inventory_grid(demand, forecasts, start, stop, name):
    return [{"multiplier": float(multiplier), **simulate(demand, forecasts, start, stop, name, multiplier)[0]}
            for multiplier in BUFFER_GRID]


def validation_choice(rows):
    return min(rows, key=lambda row: (abs(row["unit_fill_rate"] - TARGET_FILL), row["average_daily_on_hand"],
                                      row["multiplier"]))


def equal_service(rows, target=TARGET_FILL):
    below = [row for row in rows if row["unit_fill_rate"] <= target]
    above = [row for row in rows if row["unit_fill_rate"] >= target]
    if not below or not above:
        return {"status": "target_not_bracketed", "min_fill": min(r["unit_fill_rate"] for r in rows),
                "max_fill": max(r["unit_fill_rate"] for r in rows)}
    low = min(below, key=lambda row: (-row["unit_fill_rate"], row["multiplier"]))
    high = min(above, key=lambda row: (row["unit_fill_rate"], row["multiplier"]))
    if low["demand_units"] != high["demand_units"]:
        raise ValueError("The two policies need identical demand for the matched-service comparison.")
    gap = high["unit_fill_rate"] - low["unit_fill_rate"]
    weight = (target - low["unit_fill_rate"]) / gap if gap else 0.0
    fill = (1 - weight) * low["unit_fill_rate"] + weight * high["unit_fill_rate"]
    stock = (1 - weight) * low["average_daily_on_hand"] + weight * high["average_daily_on_hand"]
    if not np.isclose(fill, target, atol=1e-12, rtol=0):
        raise ValueError("Weighted service does not match the declared target.")
    return {"status": "matched_in_expectation", "lower": low, "upper": high, "upper_weight": weight,
            "expected_fill_rate": fill, "expected_average_daily_on_hand": stock}


def main():
    final = OUT / f"phase3-forecast-{datetime.now().astimezone().date()}.json"
    if final.exists():
        raise FileExistsError(final)
    frozen = git("show", f"{FROZEN}:PHASE3_PROTOCOL.md")
    if git("status", "--porcelain") or git("show", "HEAD:PHASE3_PROTOCOL.md") != frozen:
        raise ValueError("Run from a clean Git checkout with the frozen protocol.")
    archive = ROOT / "data" / "online-retail.zip"
    source = json.loads((ROOT / "data-sources.json").read_bytes())[archive.name]
    if sha256(archive) != source["sha256"]:
        raise ValueError("Retail archive does not match the input pin.")
    now = datetime.now(timezone.utc)
    run = OUT / now.strftime("phase3-forecast-run-%Y%m%dT%H%M%S.%fZ")
    run.mkdir()
    provenance = {"command": ["python.exe", *sys.orig_argv[1:]], "git_commit": git("rev-parse", "HEAD").decode().strip(),
                  "protocol_commit": FROZEN, "protocol_sha256": hashlib.sha256(frozen).hexdigest(),
                  "started_at_utc": now.isoformat(), "input": {"file": archive.name, **source}, "model_seed": 42,
                  "python": sys.version, "os": platform.platform(),
                  "packages": {name: metadata.version(name) for name in ("numpy", "pandas", "xgboost", "openpyxl", "joblib")},
                  "run_directory": run.relative_to(ROOT).as_posix(), "prior_result_sha256": sha256(OUT / "metrics.json")}
    save(run / "run-start.json", provenance)
    print(f"Run evidence {provenance['run_directory']}", flush=True)
    sales = read_sales(use_cache=False)
    first = sales.date.min() + pd.offsets.Week(weekday=0)
    last = sales.date.max() - pd.offsets.Week(weekday=6)
    dates = pd.date_range(first, last)
    holdout_start = len(dates) - HORIZON * FOLDS
    policy_start = holdout_start - 8 * LEAD_DAYS
    top = (sales.loc[sales.date.between(first, dates[policy_start - 1])].groupby("sku").units.sum()
           .nlargest(SKU_COUNT).index.sort_values())
    demand = sales.pivot(index="date", columns="sku", values="units").reindex(index=dates, columns=top).fillna(0.)
    training, forecasts = {}, {}
    for origin in range(policy_start, holdout_start, LEAD_DAYS):
        forecasts[origin] = forecast_at(demand, origin, training)
    validation = evaluation_frame(demand, forecasts, policy_start, holdout_start)
    radii = interval_radii(validation)
    pre = {name: inventory_grid(demand, forecasts, policy_start, holdout_start, name) for name in MODELS}
    chosen = {name: validation_choice(rows) for name, rows in pre.items()}
    save(run / "validation-freeze.json", {"provenance": provenance, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                                         "interval_radii": radii, "selected_policies": chosen,
                                         "calibration_forecast_rows": len(validation),
                                         "calibration_rows_per_sku": int(validation.groupby("sku").size().min())})
    print("Validation buffers and interval radii frozen.", flush=True)
    for origin in range(holdout_start, len(demand), LEAD_DAYS):
        forecasts[origin] = forecast_at(demand, origin, training)
    holdout = evaluation_frame(demand, forecasts, holdout_start, len(demand))
    metrics, missing_scales = forecast_metrics(holdout, radii)
    grid = {name: inventory_grid(demand, forecasts, holdout_start, len(demand), name) for name in MODELS}
    actual_policies = {name: next(row for row in grid[name] if row["multiplier"] == choice["multiplier"])
                       for name, choice in chosen.items()}
    matched = {name: equal_service(rows) for name, rows in grid.items()}
    frontiers = [{"period": period, "model": name, **row} for period, dataset in (("validation", pre), ("holdout", grid))
                 for name, rows in dataset.items() for row in rows]
    pd.DataFrame(frontiers).to_csv(run / "inventory-frontiers.csv", index=False, mode="x", lineterminator="\n")
    holdout.to_csv(run / "holdout-intervals.csv", index=False, mode="x", lineterminator="\n")
    result = {"provenance": provenance, "data_basis": "Historical UK purchases, simulated lost-sales inventory",
              "skus": len(top), "forecast_rows": len(holdout), "holdout_origins": FOLDS,
              "validation_start": str(dates[policy_start].date()), "holdout_start": str(dates[holdout_start].date()),
              "holdout_end_inclusive": str(dates[-1].date()), "holdout_zero_sales_share": float(holdout.actual.eq(0).mean()),
              "mase_unscaled_rows": missing_scales, "interval_nominal_coverage": INTERVAL_COVERAGE,
              "forecast_metrics": metrics, "validation_selected_policies": chosen, "frozen_policies_holdout": actual_policies,
              "simulated_holdout_service_matched": matched, "target_fill": TARGET_FILL,
              "evidence_sha256": {name: sha256(run / name) for name in
                                  ("validation-freeze.json", "inventory-frontiers.csv", "holdout-intervals.csv")}}
    save(final, result)
    save(run / "run.json", {**provenance, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                            "report_sha256": sha256(final), "report": final.relative_to(ROOT).as_posix()})
    print(f"Saved {final.relative_to(ROOT)}.", flush=True)


if __name__ == "__main__":
    main()
