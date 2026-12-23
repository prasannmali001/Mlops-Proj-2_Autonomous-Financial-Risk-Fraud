import logging
import os
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE_NAME = f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"
LOG_FILE_PATH = LOG_DIR / LOG_FILE_NAME

LOG_FORMAT = "[ %(asctime)s ] %(levelname)s | %(name)s:%(lineno)d | %(message)s"


def configure_logger() -> logging.Logger:
    """Configures a rotating file + console logger for the fraud_mlops package."""
    logger = logging.getLogger("fraud_mlops")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(LOG_FORMAT)

    # 1. File Handler (Max 5 MB per file, keeps last 3 backups)
    file_handler = RotatingFileHandler(
        filename=os.fspath(LOG_FILE_PATH),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    # 2. Console Handler (Terminal output)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


logger = configure_logger()
