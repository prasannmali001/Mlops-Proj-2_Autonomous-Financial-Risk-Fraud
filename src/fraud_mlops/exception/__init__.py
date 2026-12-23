import sys
from types import ModuleType

from fraud_mlops.logger import logger


def get_error_message_detail(error: Exception, error_detail: ModuleType = sys) -> str:
    """Extracts exact filename, line number, and error message from traceback."""
    _, _, exc_tb = error_detail.exc_info()
    if exc_tb is not None:
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno
        error_message = (
            f"Error occurred in script [{file_name}] "
            f"at line [{line_number}]: {str(error)}"
        )
    else:
        error_message = f"Error occurred: {str(error)}"

    logger.error(error_message)
    return error_message


class FraudMLOpsException(Exception):
    """Custom exception class for the Autonomous Fraud Detection MLOps system."""

    def __init__(self, error_message: Exception | str, error_detail: ModuleType = sys):
        super().__init__(str(error_message))
        if isinstance(error_message, Exception):
            self.error_message = get_error_message_detail(error_message, error_detail)
        else:
            self.error_message = get_error_message_detail(
                Exception(error_message), error_detail
            )

    def __str__(self) -> str:
        return self.error_message
