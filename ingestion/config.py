import os
from pathlib import Path

# Detect if running in AWS Lambda
IS_LAMBDA = os.environ.get("AWS_EXECUTION_ENV") is not None

# Define the central temporary directory
BASE_TEMP = Path("/tmp") if IS_LAMBDA else Path(os.environ.get("KB_TEMP_DIR", "./tmp"))

# Ensure the directory exists (Local mode only, Lambda guarantees /tmp exists)
if not IS_LAMBDA:
    BASE_TEMP.mkdir(parents=True, exist_ok=True)