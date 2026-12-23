import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from fraud_mlops.configuration.db_connection import MongoDBClient
from fraud_mlops.constants import COLLECTION_NAME
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger


def generate_synthetic_fraud_data(n_rows: int = 25000, seed: int = 42) -> pd.DataFrame:
    """Generates realistic time-ordered financial transactions with ~2.5% fraud rate."""
    rng = np.random.default_rng(seed)

    start_time = datetime(2026, 1, 1, 0, 0, 0)
    offsets = np.sort(rng.integers(0, 180 * 24 * 3600, size=n_rows))
    timestamps = [(start_time + timedelta(seconds=int(s))).isoformat() for s in offsets]

    card_ids = [f"CARD_{rng.integers(1000, 3500)}" for _ in range(n_rows)]
    user_avg_amount = np.round(rng.lognormal(mean=7.2, sigma=0.7, size=n_rows), 2)
    amount = np.round(user_avg_amount * rng.lognormal(mean=0.0, sigma=0.5, size=n_rows), 2)
    amount = np.clip(amount, 10.0, 500000.0)

    txn_hour = np.array([datetime.fromisoformat(t).hour for t in timestamps])
    is_international = rng.binomial(1, 0.08, size=n_rows)
    is_new_device = rng.binomial(1, 0.10, size=n_rows)
    merchant_risk_score = np.round(rng.beta(2, 8, size=n_rows), 4)
    txn_count_10m = rng.poisson(lam=1.2, size=n_rows) + 1
    spend_10m = np.round(amount * np.clip(txn_count_10m * rng.uniform(0.7, 1.1, size=n_rows), 1.0, 10.0), 2)
    distance_from_home_km = np.round(rng.exponential(scale=18.0, size=n_rows), 2)

    merchant_category = rng.choice(
        ["grocery", "electronics", "travel", "crypto", "dining", "luxury"],
        size=n_rows,
        p=[0.30, 0.20, 0.15, 0.05, 0.22, 0.08],
    )
    device_type = rng.choice(["mobile_app", "web", "pos_terminal"], size=n_rows, p=[0.55, 0.25, 0.20])

    amount_to_avg_ratio = np.round(amount / np.maximum(user_avg_amount, 1.0), 4)

    # Realistic fraud signal (Velocity + High Ratio + New Device + Night/International + Crypto)
    logit = (
        -6.2
        + 0.75 * np.clip(amount_to_avg_ratio - 1.5, 0, 10)
        + 0.65 * np.clip(txn_count_10m - 2, 0, 10)
        + 1.40 * is_international
        + 1.35 * is_new_device
        + 2.80 * merchant_risk_score
        + 0.015 * np.clip(distance_from_home_km, 0, 200)
        + np.where((txn_hour >= 1) & (txn_hour <= 4), 0.9, 0.0)
        + np.where(merchant_category == "crypto", 1.2, 0.0)
    )
    fraud_prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = rng.binomial(1, fraud_prob)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "card_id": card_ids,
            "amount": amount,
            "user_avg_amount": user_avg_amount,
            "amount_to_avg_ratio": amount_to_avg_ratio,
            "txn_hour": txn_hour,
            "is_international": is_international,
            "is_new_device": is_new_device,
            "merchant_risk_score": merchant_risk_score,
            "txn_count_10m": txn_count_10m,
            "spend_10m": spend_10m,
            "distance_from_home_km": distance_from_home_km,
            "merchant_category": merchant_category,
            "device_type": device_type,
            "is_fraud": is_fraud,
        }
    )


def seed_mongodb() -> None:
    try:
        df = generate_synthetic_fraud_data(n_rows=25000)
        fraud_rate = df["is_fraud"].mean() * 100
        logger.info(f"Generated {len(df)} transactions | Fraud Rate: {fraud_rate:.2f}%")

        mongo_client = MongoDBClient()
        collection = mongo_client.database[COLLECTION_NAME]

        # Clear old seed data & insert fresh batch
        collection.delete_many({})
        records = df.to_dict(orient="records")
        collection.insert_many(records)
        logger.info(
            f"Successfully inserted {len(records)} records into "
            f"MongoDB Atlas -> {mongo_client.database_name}.{COLLECTION_NAME}"
        )
    except Exception as e:
        raise FraudMLOpsException(e, sys) from e


if __name__ == "__main__":
    seed_mongodb()