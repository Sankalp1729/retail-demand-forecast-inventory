"""Fit the forecast and exercise stock policy on the Stage A synthetic fixture."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model_artifact import write_manifest
from train import HORIZON, examples, simulate, train_model

SEED = 42


def smoke(output):
    rng = np.random.default_rng(SEED)
    days = 150
    rates = 1 + np.arange(8)[None, :] / 3 + (np.arange(days)[:, None] % 7) / 7
    demand = pd.DataFrame(rng.poisson(rates), index=pd.date_range("2021-01-04", periods=days),
                          columns=[f"fixture-sku-{index}" for index in range(8)])
    origin = 126
    training = pd.concat([examples(demand, start) for start in range(56, origin, HORIZON)], ignore_index=True)
    model = train_model(training)
    scoring = examples(demand, origin, include_target=False)
    scoring["fixture_prediction"] = np.expm1(model.predict(scoring.drop(columns=["date", "sku"]))).clip(0)
    assert np.isfinite(scoring.fixture_prediction).all()
    result, _ = simulate(demand, {origin: scoring}, origin, origin + HORIZON, "fixture_prediction", 1.0)
    assert 0 <= result["unit_fill_rate"] <= 1
    output.mkdir(parents=True)
    path = output / "forecast_model.joblib"
    joblib.dump(model, path)
    print(json.dumps({"data_basis": "synthetic smoke fixture", "seed": SEED, "rows": demand.size,
                      "training_examples": len(training), "policy_check": "pass", "model_sha256": write_manifest(path)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    smoke(parser.parse_args().output)
