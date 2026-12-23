import os
import sys
from typing import Any

import redis
from dotenv import load_dotenv

from fraud_mlops.constants import (
    REDIS_DB_KEY,
    REDIS_HOST_KEY,
    REDIS_PORT_KEY,
    REDIS_VELOCITY_TTL_SECONDS,
)
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger

load_dotenv()


class RedisFeatureClient:
    """
    Lightweight Online Feature Store backed by Redis.
    Tracks real-time velocity features with automatic TTL expiry (no RAM bloat).
    """

    def __init__(self) -> None:
        self.host = os.getenv(REDIS_HOST_KEY, "localhost")
        self.port = int(os.getenv(REDIS_PORT_KEY, "6379"))
        self.db = int(os.getenv(REDIS_DB_KEY, "0"))
        self.client: redis.Redis | None = None
        self._connect()

    def _connect(self) -> None:
        try:
            client = redis.Redis(
                host=self.host,
                port=self.port,
                db=self.db,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            client.ping()
            self.client = client
            logger.info(f"Redis Online Feature Store connected at {self.host}:{self.port}")
        except Exception as e:
            logger.warning(
                f"Redis not reachable at {self.host}:{self.port} ({e}). "
                "Running in graceful fallback mode."
            )
            self.client = None

    def get_and_update_velocity(
        self,
        card_id: str,
        amount: float,
        ttl_seconds: int = REDIS_VELOCITY_TTL_SECONDS,
    ) -> dict[str, Any]:
        """
        Atomically updates and returns 10-minute velocity features for a card_id:
        - txn_count_10m: Number of transactions in the last 10 mins
        - spend_10m: Total spend amount in the last 10 mins
        """
        if self.client is None:
            return {"txn_count_10m": 1, "spend_10m": float(amount), "cache_hit": False}

        try:
            count_key = f"card:{card_id}:txn_count_10m"
            spend_key = f"card:{card_id}:spend_10m"

            pipe = self.client.pipeline()
            pipe.incr(count_key)
            pipe.expire(count_key, ttl_seconds)
            pipe.incrbyfloat(spend_key, float(amount))
            pipe.expire(spend_key, ttl_seconds)
            results = pipe.execute()

            return {
                "txn_count_10m": int(results[0]),
                "spend_10m": round(float(results[2]), 2),
                "cache_hit": True,
            }
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e
