import json
import logging
from ingest import run_all

logger = logging.getLogger()
logger.setLevel(logging.INFO)

def handler(event, context):
    logger.info("Triggering VirtueByte Ingestion Pipeline via Lambda...")
    try:
        run_all()
        return {
            "statusCode": 200,
            "body": json.dumps("Ingestion pipeline executed completely and successfully!")
        }
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        return {
            "statusCode": 500,
            "body": json.dumps(f"Pipeline failure: {str(e)}")
        }