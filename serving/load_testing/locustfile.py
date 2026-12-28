import random
from typing import Any

from locust import HttpUser, between, task


def _build_transaction_payload(high_risk: bool = False) -> dict[str, Any]:
    """Generates a realistic Pydantic-valid genuine or high-risk transaction payload."""
    card_id = f"CARD_{random.randint(1000, 1150)}"
    if high_risk:
        return {
            "card_id": card_id,
            "amount": round(random.uniform(30000.0, 120000.0), 2),
            "user_avg_amount": round(random.uniform(1500.0, 3500.0), 2),
            "txn_hour": random.choice([1, 2, 3, 4]),
            "is_international": 1,
            "is_new_device": 1,
            "merchant_risk_score": round(random.uniform(0.75, 0.98), 2),
            "distance_from_home_km": round(random.uniform(80.0, 400.0), 1),
            "merchant_category": random.choice(["crypto", "luxury", "electronics"]),
            "device_type": "web",
        }

    avg_amt = round(random.uniform(1200.0, 5000.0), 2)
    return {
        "card_id": card_id,
        "amount": round(avg_amt * random.uniform(0.5, 1.4), 2),
        "user_avg_amount": avg_amt,
        "txn_hour": random.randint(8, 22),
        "is_international": 0,
        "is_new_device": 0,
        "merchant_risk_score": round(random.uniform(0.02, 0.25), 2),
        "distance_from_home_km": round(random.uniform(0.5, 25.0), 1),
        "merchant_category": random.choice(["grocery", "dining", "travel"]),
        "device_type": random.choice(["mobile_app", "pos_terminal"]),
    }


class FraudAPILoadUser(HttpUser):
    """Simulates concurrent payment gateways hitting the Fraud Detection FastAPI service."""

    wait_time = between(0.2, 0.8)

    @task(8)
    def predict_fast_transaction(self) -> None:
        is_attack = random.random() < 0.12
        payload = _build_transaction_payload(high_risk=is_attack)
        with self.client.post(
            "/predict",
            json=payload,
            name="/predict",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"Unexpected status {resp.status_code}: {resp.text}")

    @task(2)
    def predict_with_shap_explanation(self) -> None:
        is_attack = random.random() < 0.30
        payload = _build_transaction_payload(high_risk=is_attack)
        with self.client.post(
            "/predict-explain",
            json=payload,
            name="/predict-explain",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"Unexpected status {resp.status_code}: {resp.text}")

    @task(1)
    def check_health(self) -> None:
        self.client.get("/health", name="/health")
