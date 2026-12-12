"""Two-year retail demand and simulated inventory under validation-frozen rules."""

import argparse
import hashlib
import importlib.metadata as metadata
import io
import json
import platform
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from phase3_forecast import equal_service, save, sha256, tsb, validation_choice
from train import HORIZON, LEAD_DAYS, ROOT, examples, safety_stock, train_model

SPEC = "protocols/stage-b4-v3.json"


def source_data(pin, fetch):
    archive = ROOT / "data" / pin["file"]
    if fetch and not archive.exists():
        archive.parent.mkdir(exist_ok=True)
        partial = archive.with_suffix(".part")
        with urlopen(pin["url"], timeout=180) as stream, partial.open("xb") as output:
            while block := stream.read(1 << 20):
                output.write(block)
        if sha256(partial) != pin["sha256"]:
            raise ValueError("Downloaded Online Retail II archive differs from its pin.")
        partial.replace(archive)
    if sha256(archive) != pin["sha256"]:
        raise ValueError("Online Retail II archive differs from its frozen digest.")
    return archive


def read_sales(archive):
    counts = Counter()
    with zipfile.ZipFile(archive) as zipped:
        name = next(name for name in zipped.namelist() if name.endswith(".xlsx"))
        booked = load_workbook(io.BytesIO(zipped.read(name)), read_only=True, data_only=True)
        try:
            if len(booked.worksheets) != 2:
                raise ValueError("Expected both annual UCI worksheets.")
            for sheet in booked.worksheets:
                rows = iter(sheet.values)
                names = {str(name).lower().replace(" ", ""): i for i, name in enumerate(next(rows))}
                fields = ("invoice" if "invoice" in names else "invoiceno", "stockcode", "quantity", "invoicedate",
                          "price" if "price" in names else "unitprice", "country")
                indices = [names[field] for field in fields]
                for row in rows:
                    invoice, sku, qty, date, price, country = (row[i] for i in indices)
                    if (country == "United Kingdom" and hasattr(date, "date") and isinstance(qty, (int, float))
                            and qty > 0 and isinstance(price, (int, float)) and price > 0
                            and not str(invoice).upper().startswith("C") and str(sku)[:5].isdigit()
                            and len(str(sku)) >= 5):
                        counts[date.date(), str(sku)] += qty
                print(f"Read annual sheet {sheet.title}.", flush=True)
        finally:
            booked.close()
    table = pd.DataFrame([(day, sku, units) for (day, sku), units in counts.items()], columns=["date", "sku", "units"])
    table["date"] = pd.to_datetime(table.date)
    return table


def croston_sba(history, alpha):
    result = []
    for values in np.asarray(history).T:
        nz = np.flatnonzero(values > 0)
        if not len(nz):
            result.append(0.)
            continue
        size, gap = values[nz[0]], float(nz[0] + 1)
        for previous, current in zip(nz[:-1], nz[1:], strict=True):
            size += alpha * (values[current] - size)
            gap += alpha * (current - previous - gap)
        result.append((1 - alpha / 2) * size / gap)
    return np.array(result)


def add_year(demand, origin, targets):
    batch = examples(demand, origin, include_target=targets)
    if origin < 364:
        batch["last_year"] = np.nan
    else:
        batch["last_year"] = demand.iloc[origin - 364:origin - 364 + HORIZON].to_numpy().ravel()
    return batch


def forecasts(demand, start, end, config, destination):
    training = {}
    xgb = None
    for index, origin in enumerate(range(start, end, LEAD_DAYS)):
        if index % 4 == 0:
            for day in range(28, origin - HORIZON + 1, LEAD_DAYS):
                if day not in training:
                    training[day] = add_year(demand, day, targets=True)
            xgb = train_model(pd.concat(training.values(), ignore_index=True))
        batch = add_year(demand, origin, targets=False)
        batch["gradient_boosting"] = np.expm1(xgb.predict(batch.drop(columns=["date", "sku"]))).clip(0)
        history = demand.iloc[:origin]
        batch["tsb"] = np.tile(tsb(history), HORIZON)
        batch["croston_sba"] = np.tile(croston_sba(history, config["smoothing"]), HORIZON)
        destination[origin] = batch


def inventory(demand, predicted, start, end, name, multipliers):
    stock = np.repeat(demand.iloc[start - 14:start].sum().to_numpy(dtype=float)[None, :], len(multipliers), axis=0)
    inbound = np.zeros_like(stock)
    quantities, lost, levels = [], [], []
    for day in range(start, end):
        if day in predicted:
            stock += inbound
            target = predicted[day][name].to_numpy().reshape(HORIZON, -1).sum(axis=0)
            buffer = np.ceil(np.asarray(multipliers)[:, None] * safety_stock(demand, day))
            inbound = np.maximum(0, np.ceil(target + buffer) - stock)
        sales = demand.iloc[day].to_numpy()
        shipped = np.minimum(stock, sales)
        stock -= shipped
        quantities.append(float(sales.sum()))
        lost.append((sales - shipped).sum(axis=1))
        levels.append(stock.sum(axis=1))
    missed, inventory_levels = np.asarray(lost), np.asarray(levels)
    total = sum(quantities)
    rows = [{"multiplier": float(multiplier), "unit_fill_rate": float(1 - missed[:, i].sum() / total),
             "demand_units": int(total), "unfilled_units": int(missed[:, i].sum()),
             "average_daily_on_hand": float(inventory_levels[:, i].mean())}
            for i, multiplier in enumerate(multipliers)]
    return rows, inventory_levels


def evaluated(demand, predicted, start, end, models):
    frames = []
    for origin in range(start, end, HORIZON):
        batch = predicted[origin][["date", "sku", *models]].copy()
        history = demand.iloc[:origin].to_numpy()
        batch["scale"] = np.tile(np.abs(history[7:] - history[:-7]).mean(axis=0), HORIZON)
        batch["actual"] = demand.iloc[origin:origin + HORIZON].to_numpy().ravel()
        frames.append(batch)
    return pd.concat(frames, ignore_index=True)


def segment(history, config):
    groups = {}
    for sku, series in history.items():
        nonzero = series[series > 0]
        adi = len(series) / len(nonzero)
        cv = float((nonzero.std(ddof=0) / nonzero.mean()) ** 2)
        frequent, low_variance = adi <= config["adi_threshold"], cv <= config["cv_squared_threshold"]
        groups[sku] = {(True, True): "smooth", (True, False): "erratic",
                       (False, True): "intermittent", (False, False): "lumpy"}[frequent, low_variance]
    return groups


def score(rows, model):
    error = (rows.actual - rows[model]).abs()
    valid = rows.scale > 0
    return {"rows": len(rows), "wape": float(error.sum() / rows.actual.sum()) if rows.actual.sum() else None,
            "mase": float((error[valid] / rows.loc[valid, "scale"]).mean()) if valid.any() else None}


def intervals(holdout, validation, model, inventory_levels, config):
    errors = (validation.actual - validation[model]).abs()
    ranks = validation.assign(error=errors).groupby("sku").error.apply(
        lambda values: np.sort(values.to_numpy())[min(len(values), int(np.ceil((len(values) + 1) * config["coverage"]))) - 1])
    radius = holdout.sku.map(ranks)
    width = holdout[model] + radius - (holdout[model] - radius).clip(lower=0)
    coverage = ((holdout.actual - holdout[model]).abs() <= radius).mean()
    error = (holdout.actual - holdout[model]).abs()
    weekly = holdout.assign(week=(holdout.date - holdout.date.min()).dt.days // 7, error=error,
                            mase=error / holdout.scale.where(holdout.scale > 0)).groupby("week").agg(
        absolute=("error", "sum"), actual=("actual", "sum"), mase_sum=("mase", "sum"), scaled=("mase", "count"))
    weekly["stock"] = inventory_levels.reshape(-1, 7).mean(axis=1)
    raw = weekly.to_numpy()
    rng = np.random.default_rng(config["bootstrap_seed"])
    blocks = raw[rng.integers(len(raw), size=(config["bootstrap_draws"], len(raw)))].sum(axis=1)
    draws = {"wape": blocks[:, 0] / blocks[:, 1], "mase": blocks[:, 2] / blocks[:, 3],
             "average_daily_on_hand": blocks[:, 4] / len(raw)}
    return {"coverage": float(coverage), "mean_width": float(width.mean()),
            "bootstrap_ci95": {name: np.quantile(values, [.025, .975]).tolist() for name, values in draws.items()}}


def portfolio(demand, validation_start, test_start, config, output, cohort):
    models = config["baselines"]
    predicted = {}
    forecasts(demand, validation_start, test_start, config, predicted)
    multipliers = np.round(np.arange(0, config["policy"]["max_multiplier"] + .001, config["policy"]["buffer_step"]), 6)
    validation = evaluated(demand, predicted, validation_start, test_start, models)
    choices = {model: validation_choice(inventory(demand, predicted, validation_start, test_start, model, multipliers)[0])
               for model in models}
    groups = segment(demand.iloc[:validation_start], config)
    save(output / f"{cohort}-validation-freeze.json", {"selected_policies": choices, "demand_classes": groups})
    print(f"{cohort} validation policies frozen. Starting forward holdout replay.", flush=True)
    forecasts(demand, test_start, len(demand), config, predicted)
    holdout = evaluated(demand, predicted, test_start, len(demand), models)
    holdout["demand_class"] = holdout.sku.map(groups)
    holdout.to_csv(output / f"{cohort}-holdout-forecasts.csv", index=False)
    measured = {}
    for model in models:
        grid, levels = inventory(demand, predicted, test_start, len(demand), model, multipliers)
        chosen = next(i for i, row in enumerate(grid) if row["multiplier"] == choices[model]["multiplier"])
        measured[model] = {"forecast": score(holdout, model),
                           "classes": {name: score(rows, model) for name, rows in holdout.groupby("demand_class")},
                           "frozen_policy_holdout": grid[chosen], "matched_fill_retrospective": equal_service(grid),
                           "intervals": intervals(holdout, validation, model, levels[:, chosen], config)}
    costs = []
    for ratio in config["policy"]["stockout_to_holding_unit_day"]:
        totals = {model: len(holdout.date.unique()) * row["frozen_policy_holdout"]["average_daily_on_hand"]
                         + ratio * row["frozen_policy_holdout"]["unfilled_units"] for model, row in measured.items()}
        costs.append({"stockout_to_unit_day_holding": ratio, "cost": totals, "lowest_cost": min(totals, key=totals.get)})
    return {"n_skus": demand.shape[1], "class_counts": dict(Counter(groups.values())), "models": measured, "cost_sweep": costs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    raw = (ROOT / SPEC).read_bytes().replace(b"\r\n", b"\n")
    config = json.loads(raw)
    file = source_data(config["input"], args.fetch)
    if args.output is None and args.fetch:
        print(f"Verified {file.name}")
        return
    if args.output is None:
        parser.error("--output is required for evaluation")
    def git(*parts):
        return subprocess.check_output(["git", *parts], cwd=ROOT)
    freeze = git("log", "-1", "--format=%H", "--", SPEC).decode().strip()
    if git("status", "--porcelain") or raw != git("show", f"{freeze}:{SPEC}"):
        raise ValueError("Use a clean checkout with the committed protocol.")
    p = args.output.resolve()
    p.mkdir(parents=True, exist_ok=False)
    dates = config["dates"]
    index = pd.date_range(dates["start"], dates["end_exclusive"], inclusive="left")
    val, hold = (index.get_loc(dates[key]) for key in ("validation", "holdout"))
    sales = read_sales(file)
    earlier = sales.loc[sales.date.lt(dates["validation"]) & sales.date.ge(dates["start"])]
    volume = earlier.groupby("sku").units.agg(["sum", "size"]).sort_values("sum", ascending=False, kind="stable")
    top = volume.head(30).index
    candidates = volume.loc[volume["size"].ge(12)].index.difference(top).sort_values()
    random = np.random.default_rng(config["seed"]).choice(candidates.to_numpy(), size=30, replace=False)
    observed = sales.pivot(index="date", columns="sku", values="units")
    results = {}
    for name, skus in (("top_30", sorted(top)), ("random_30", sorted(random))):
        demand = observed.reindex(index=index, columns=skus).fillna(0.)
        results[name] = portfolio(demand, val, hold, config, p, name)
    provenance = {"command": [Path(sys.executable).name, *sys.orig_argv[1:]], "source_commit": git("rev-parse", "HEAD").decode().strip(),
                  "protocol_commit": freeze, "protocol_sha256": hashlib.sha256(raw).hexdigest(),
                  "python": sys.version, "os": platform.platform(), "seed": config["seed"], "bootstrap_seed": config["bootstrap_seed"],
                  "packages": {name: metadata.version(name) for name in ("numpy", "pandas", "xgboost", "openpyxl")}}
    save(p / "metrics.json", {"basis": "Historical UCI purchases and simulated inventory; first evaluation of frozen Online Retail II protocol",
                             "dates": dates, "input": config["input"], "cohorts": results, "provenance": provenance,
                             "evidence_sha256": {path.name: sha256(path) for path in sorted(p.iterdir())}})
    print(f"Finished both retail portfolios. Results saved to {p.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
