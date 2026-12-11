import json
import zipfile
from pathlib import Path

import joblib

from model_artifact import write_manifest
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
HORIZON = 14
LEAD_DAYS = 7
SKU_COUNT = 30
FOLDS = 6
TARGET_FILL = .90
BUFFER_MULTIPLIERS = (.5, 1., 1.5, 2., 2.5, 3., 4.)


def read_sales(*, use_cache=True):
    cached = ROOT / "data" / "uk_daily_units.csv.gz"
    if use_cache and cached.exists():
        return pd.read_csv(cached, dtype={"sku": str}, parse_dates=["date"])
    with zipfile.ZipFile(ROOT / "data" / "online-retail.zip") as archive:
        sheet = next(name for name in archive.namelist() if name.endswith(".xlsx"))
        from io import BytesIO

        workbook = load_workbook(BytesIO(archive.read(sheet)), read_only=True, data_only=True)
        records = {}
        try:
            rows = workbook.active.values
            columns = {name: index for index, name in enumerate(next(rows))}
            order = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "Country"]
            indexes = [columns[name] for name in order]
            for row in rows:
                invoice, sku, quantity, date, price, country = (row[i] for i in indexes)
                if (country != "United Kingdom" or not date or not quantity or quantity <= 0
                        or not price or price <= 0 or str(invoice).upper().startswith("C")):
                    continue
                sku = str(sku)
                if len(sku) < 5 or not sku[:5].isdigit():
                    continue
                key = (date.date(), sku)
                records[key] = records.get(key, 0) + quantity
        finally:
            workbook.close()
    sales = pd.DataFrame([(date, sku, quantity) for (date, sku), quantity in records.items()],
                         columns=["date", "sku", "units"])
    sales["date"] = pd.to_datetime(sales.date)
    if use_cache:
        sales.to_csv(cached, index=False)
    return sales


def examples(demand, origin, include_target=True):
    history = demand.iloc[:origin].to_numpy(dtype=float)
    weekly = history[-7:]
    series = demand.shape[1]
    dates = pd.date_range(demand.index[origin - 1] + pd.Timedelta(days=1), periods=HORIZON)
    result = pd.DataFrame({
        "date": np.repeat(dates, series),
        "sku": np.tile(demand.columns, HORIZON),
        "sku_id": np.tile(np.arange(series), HORIZON),
        "lead_day": np.repeat(np.arange(1, HORIZON + 1), series),
        "weekday": np.repeat(dates.weekday, series),
        "month": np.repeat(dates.month, series),
        "seasonal_naive": np.tile(weekly, (2, 1)).ravel(),
        "same_weekday_average": history[-28:].reshape(4, 7, series).mean(axis=0).flatten().tolist() * 2,
        "recent_7": np.tile(weekly.mean(axis=0), HORIZON),
        "recent_14": np.tile(history[-14:].mean(axis=0), HORIZON),
        "recent_28": np.tile(history[-28:].mean(axis=0), HORIZON),
        "nonzero_28": np.tile((history[-28:] > 0).mean(axis=0), HORIZON),
    })
    if include_target:
        result["actual"] = demand.iloc[origin:origin + HORIZON].to_numpy().ravel()
    return result


def safety_stock(demand, origin):
    recent = demand.iloc[origin - 56:origin].to_numpy()
    weekly_demand = recent.reshape(8, LEAD_DAYS, demand.shape[1]).sum(axis=1)
    return np.ceil(1.645 * np.diff(weekly_demand, axis=0).std(axis=0, ddof=1))


def simulate(demand, predictions, start, stop, model, multiplier):
    on_hand = demand.iloc[start - 14:start].sum().to_numpy(dtype=float)
    pipeline = {}
    filled = total = total_stock = 0.
    orders = []
    for day in range(start, stop):
        on_hand += pipeline.pop(day, 0)
        if day in predictions:
            forecast = predictions[day][model].to_numpy().reshape(HORIZON, demand.shape[1])
            buffer = np.ceil(multiplier * safety_stock(demand, day))
            reorder_point = np.ceil(forecast[:LEAD_DAYS].sum(axis=0) + buffer)
            target = np.ceil(forecast.sum(axis=0) + buffer)
            inbound = sum(pipeline.values())
            order = np.maximum(0, target - on_hand - inbound)
            pipeline[day + LEAD_DAYS] = order
            orders.extend(zip([demand.index[day]] * len(order), demand.columns, buffer, reorder_point,
                              on_hand + inbound, target, order))
        actual = demand.iloc[day].to_numpy()
        shipped = np.minimum(on_hand, actual)
        on_hand -= shipped
        filled += shipped.sum()
        total += actual.sum()
        total_stock += on_hand.sum()
    return ({"unit_fill_rate": float(filled / total), "demand_units": int(total),
             "unfilled_units": int(total - filled), "average_daily_on_hand": float(total_stock / (stop - start))},
            pd.DataFrame(orders, columns=["date", "sku", "safety_stock", "reorder_point",
                                         "inventory_position", "order_up_to", "ordered_units"]))


def train_model(data):
    model = XGBRegressor(objective="reg:squarederror", n_estimators=220, max_depth=4,
                         learning_rate=.045, min_child_weight=8, n_jobs=3, random_state=42)
    return model.fit(data.drop(columns=["date", "sku", "actual"]), np.log1p(data.actual))


def main():
    OUT.mkdir(exist_ok=True)
    sales = read_sales()
    # Keep complete Monday-Sunday weeks. Christmas closure and bulk orders remain in the data.
    first = sales.date.min() + pd.offsets.Week(weekday=0)
    last = sales.date.max() - pd.offsets.Week(weekday=6)
    dates = pd.date_range(first, last)
    start = len(dates) - HORIZON * FOLDS
    policy_start = start - 8 * 7
    top = (sales[sales.date.between(first, dates[policy_start - 1])]
           .groupby("sku").units.sum().nlargest(SKU_COUNT).index.sort_values())
    demand = (sales.pivot(index="date", columns="sku", values="units")
              .reindex(index=dates, columns=top).fillna(0.))
    training_origins = {origin: examples(demand, origin) for origin in range(28, len(demand) - 13, 7)}
    forecasts = {}
    folds = []
    for origin in range(policy_start, len(demand), 7):
        available = pd.concat([block for day, block in training_origins.items() if day + HORIZON <= origin])
        model = train_model(available)
        batch = examples(demand, origin, include_target=False)
        batch["gradient_boosting"] = np.expm1(model.predict(batch.drop(columns=["date", "sku"]))).clip(0)
        forecasts[origin] = batch
        if origin >= start and (origin - start) % HORIZON == 0:
            batch = batch.copy()
            batch["actual"] = demand.iloc[origin:origin + HORIZON].to_numpy().ravel()
            batch["origin"] = demand.index[origin]
            folds.append(batch)
    evaluation = pd.concat(folds, ignore_index=True)
    models = ("seasonal_naive", "gradient_boosting")
    errors = {}
    inventory = {}
    policy_frontier = []
    for name in models:
        evaluation[f"{name}_error"] = (evaluation.actual - evaluation[name]).abs()
        errors[name] = float(evaluation[f"{name}_error"].sum() / evaluation.actual.sum())
        candidates = []
        for multiplier in BUFFER_MULTIPLIERS:
            row, _ = simulate(demand, forecasts, policy_start, start, name, multiplier)
            candidates.append({"model": name, "safety_stock_multiplier": multiplier, **row})
        feasible = [row for row in candidates if row["unit_fill_rate"] >= TARGET_FILL]
        selected = (min(feasible, key=lambda row: row["average_daily_on_hand"]) if feasible else
                    max(candidates, key=lambda row: row["unit_fill_rate"]))
        for row in candidates:
            row["selected"] = row is selected
        policy_frontier.extend(candidates)
        multiplier = selected["safety_stock_multiplier"]
        inventory[name], orders = simulate(demand, forecasts, start, len(demand), name, multiplier)
        inventory[name]["selected_safety_stock_multiplier"] = multiplier
        inventory[name]["validation_unit_fill_rate"] = selected["unit_fill_rate"]
        orders.to_csv(OUT / f"{name}_weekly_orders.csv", index=False)
    pd.DataFrame(policy_frontier).to_csv(OUT / "validation_inventory_frontier.csv", index=False)
    evaluation[["origin", "date", "sku", "actual", *models]].to_csv(OUT / "holdout_forecasts.csv", index=False)
    fold_metrics = evaluation.groupby("origin")[["actual", *(f"{name}_error" for name in models)]].sum()
    for name in models:
        fold_metrics[f"{name}_wape"] = fold_metrics[f"{name}_error"] / fold_metrics.actual
    fold_metrics.to_csv(OUT / "rolling_origin_metrics.csv")
    final = train_model(pd.concat(list(training_origins.values())))
    future = examples(demand, len(demand), include_target=False)
    future["forecast_units"] = np.expm1(final.predict(future.drop(columns=["date", "sku"]))).clip(0)
    future[["date", "sku", "forecast_units"]].to_csv(OUT / "next_14_days.csv", index=False)
    joblib.dump(final, OUT / "forecast_model.joblib")
    write_manifest(OUT / "forecast_model.joblib")
    results = {"dataset": "UCI Online Retail", "skus": int(len(top)), "channels": 1,
               "forecast_start": str(demand.index[start].date()), "forecast_end": str(demand.index[-1].date()),
               "rolling_origins": len(folds), "horizon_days": HORIZON, "wape": errors,
               "simulation_lead_days": LEAD_DAYS, "simulation_review_days": 7,
               "simulation_validation_start": str(demand.index[policy_start].date()),
               "simulation_validation_target_fill_rate": TARGET_FILL,
               "simulation": inventory}
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
