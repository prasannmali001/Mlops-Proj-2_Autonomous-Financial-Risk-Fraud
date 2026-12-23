import os
import sys

import certifi
import pymongo
from dotenv import load_dotenv

from fraud_mlops.constants import DATABASE_NAME, MONGODB_URL_KEY
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger

load_dotenv()
CA = certifi.where()


class MongoDBClient:
    """Singleton MongoDB Atlas client for Offline Store & Prediction Audit Logs."""

    client: pymongo.MongoClient | None = None

    def __init__(self, database_name: str = DATABASE_NAME) -> None:
        try:
            if MongoDBClient.client is None:
                mongo_db_url = os.getenv(MONGODB_URL_KEY)
                if not mongo_db_url:
                    raise ValueError(
                        f"Environment variable '{MONGODB_URL_KEY}' is not set. "
                        "Add it to your .env file."
                    )
                MongoDBClient.client = pymongo.MongoClient(
                    mongo_db_url,
                    tlsCAFile=CA,
                    serverSelectionTimeoutMS=10000,
                )
                # Verify live connection immediately
                MongoDBClient.client.admin.command("ping")
                logger.info("MongoDB Atlas connection established and verified.")

            self.client = MongoDBClient.client
            self.database = self.client[database_name]
            self.database_name = database_name
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e
