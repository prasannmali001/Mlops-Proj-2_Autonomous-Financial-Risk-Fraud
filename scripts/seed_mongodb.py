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

    # 1. Chronological timestamps across 180 days (Jan 2026 -> Jun 2026)
    start_time = datetime(2026, 1, 1, 0, 0, 0)
    offsets = np.sort(rng.integers(0, 180 * 24 * 3600, size=n_rows))
    timestamps = [(start_time + timedelta(seconds=int(s))).isoformat() for s in offsets]
    txn_hour = np.array([datetime.fromisoformat(t).hour for t in timestamps], dtype=np.int64)

    # 2. Baseline genuine customer behavior
    card_ids = [f"CARD_{rng.integers(1000, 3500)}" for _ in range(n_rows)]
    user_avg_amount = np.round(rng.lognormal(mean=7.2, sigma=0.7, size=n_rows), 2)
    amount = user_avg_amount * rng.lognormal(mean=0.0, sigma=0.45, size=n_rows)

    is_international = rng.binomial(1, 0.06, size=n_rows).astype(np.int64)
    is_new_device = rng.binomial(1, 0.08, size=n_rows).astype(np.int64)
    merchant_risk_score = rng.beta(2, 9, size=n_rows)
    txn_count_10m = (rng.poisson(lam=1.1, size=n_rows) + 1).astype(np.int64)
    distance_from_home_km = rng.exponential(scale=16.0, size=n_rows)

    merchant_category = rng.choice(
        ["grocery", "electronics", "travel", "crypto", "dining", "luxury"],
        size=n_rows,
        p=[0.30, 0.20, 0.15, 0.05, 0.22, 0.08],
    )
    device_type = rng.choice(
        ["mobile_app", "web", "pos_terminal"],
        size=n_rows,
        p=[0.55, 0.25, 0.20],
    )

    # 3. Assign ~2.5% fraud evenly across time so OOT train & test have similar fraud rates
    is_fraud = rng.binomial(1, 0.025, size=n_rows).astype(np.int64)

    # 4. Add ~1.5% realistic "hard genuine" cases (travelers / big shoppers) to prevent fake 1.0 AUC
    genuine_idx = np.where(is_fraud == 0)[0]
    hard_genuine_idx = rng.choice(
        genuine_idx, size=int(len(genuine_idx) * 0.015), replace=False
    )
    n_hard = len(hard_genuine_idx)
    amount[hard_genuine_idx] = user_avg_amount[hard_genuine_idx] * rng.uniform(2.5, 5.0, n_hard)
    is_international[hard_genuine_idx] = rng.binomial(1, 0.55, n_hard)
    distance_from_home_km[hard_genuine_idx] = rng.uniform(50.0, 220.0, n_hard)
    merchant_category[hard_genuine_idx] = rng.choice(
        ["travel", "electronics", "luxury"], size=n_hard, p=[0.50, 0.30, 0.20]
    )

    # 5. Inject 4 realistic fraud attack archetypes on fraud rows
    fraud_idx = np.where(is_fraud == 1)[0]
    attack_types = rng.choice([0, 1, 2, 3], size=len(fraud_idx), p=[0.35, 0.35, 0.20, 0.10])

    # Pattern 0: Card Testing / Velocity Burst
    vel_idx = fraud_idx[attack_types == 0]
    n_vel = len(vel_idx)
    txn_count_10m[vel_idx] = rng.integers(5, 13, size=n_vel)
    merchant_risk_score[vel_idx] = rng.beta(5, 2.5, size=n_vel)
    is_new_device[vel_idx] = rng.binomial(1, 0.75, size=n_vel)
    amount[vel_idx] = user_avg_amount[vel_idx] * rng.uniform(2.0, 5.0, size=n_vel)

    # Pattern 1: Account Takeover (High amount + New Device + International + Far from Home)
    ato_idx = fraud_idx[attack_types == 1]
    n_ato = len(ato_idx)
    amount[ato_idx] = user_avg_amount[ato_idx] * rng.uniform(3.5, 9.0, size=n_ato)
    is_new_device[ato_idx] = rng.binomial(1, 0.85, size=n_ato)
    is_international[ato_idx] = rng.binomial(1, 0.80, size=n_ato)
    distance_from_home_km[ato_idx] = rng.uniform(80.0, 340.0, size=n_ato)
    merchant_risk_score[ato_idx] = rng.beta(4.5, 2.5, size=n_ato)
    device_type[ato_idx] = rng.choice(["web", "mobile_app"], size=n_ato, p=[0.65, 0.35])

    # Pattern 2: High-Risk Crypto / Luxury Raid
    crypto_idx = fraud_idx[attack_types == 2]
    n_cry = len(crypto_idx)
    merchant_category[crypto_idx] = rng.choice(
        ["crypto", "luxury", "electronics"], size=n_cry, p=[0.60, 0.25, 0.15]
    )
    merchant_risk_score[crypto_idx] = rng.beta(6, 2, size=n_cry)
    amount[crypto_idx] = user_avg_amount[crypto_idx] * rng.uniform(2.8, 7.0, size=n_cry)
    txn_count_10m[crypto_idx] = rng.integers(3, 9, size=n_cry)
    is_new_device[crypto_idx] = rng.binomial(1, 0.70, size=n_cry)

    # Pattern 3: Stealth Fraud (subtle signal — keeps evaluation realistic, not 1.00)
    stealth_idx = fraud_idx[attack_types == 3]
    n_stl = len(stealth_idx)
    amount[stealth_idx] = user_avg_amount[stealth_idx] * rng.uniform(1.6, 3.0, size=n_stl)
    merchant_risk_score[stealth_idx] = rng.beta(3.2, 4.0, size=n_stl)

    # 6. Clip to schema.yaml contract bounds & compute derived features cleanly
    amount = np.round(np.clip(amount, 10.0, 500000.0), 2)
    merchant_risk_score = np.round(np.clip(merchant_risk_score, 0.0, 1.0), 4)
    txn_count_10m = np.clip(txn_count_10m, 1, 500).astype(np.int64)
    distance_from_home_km = np.round(np.clip(distance_from_home_km, 0.0, 5000.0), 2)
    amount_to_avg_ratio = np.round(amount / np.maximum(user_avg_amount, 1.0), 4)
    spend_10m = np.round(
        amount * np.clip(txn_count_10m * rng.uniform(0.7, 1.1, size=n_rows), 1.0, 10.0),
        2,
    )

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