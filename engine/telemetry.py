import logging
import time
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

# Try importing MongoDB driver
try:
    from pymongo import MongoClient
    HAS_MONGODB = True
except ImportError:
    HAS_MONGODB = False

# Try importing InfluxDB driver
try:
    from influxdb_client import InfluxDBClient, Point
    from influxdb_client.client.write_api import SYNCHRONOUS
    HAS_INFLUXDB = True
except ImportError:
    HAS_INFLUXDB = False

class MINGTelemetryLogger:
    """
    Telemetry & Persistence Logger connecting ATF Inspection pipeline
    to MongoDB (Document DB for part inspection logs) and InfluxDB (Time-series DB for metrics).
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.ming_cfg = config.get("ming_stack", {})

        # MongoDB Setup
        self.mongo_client = None
        self.mongo_db = None
        self.mongo_coll = None
        self._init_mongodb()

        # InfluxDB Setup
        self.influx_client = None
        self.influx_write_api = None
        self._init_influxdb()

    def _init_mongodb(self):
        mongo_cfg = self.ming_cfg.get("mongodb", {})
        if HAS_MONGODB:
            try:
                uri = mongo_cfg.get("uri", "mongodb://localhost:27017")
                db_name = mongo_cfg.get("database", "atf_inspection_db")
                coll_name = mongo_cfg.get("collection", "inspection_records")
                
                self.mongo_client = MongoClient(uri, serverSelectionTimeoutMS=1000)
                # Quick ping test
                self.mongo_client.admin.command('ping')
                self.mongo_db = self.mongo_client[db_name]
                self.mongo_coll = self.mongo_db[coll_name]
                logger.info(f"✅ Telemetry connected to MongoDB: {uri} [{db_name}.{coll_name}]")
            except Exception as e:
                logger.warning(f"MongoDB not available ({e}). Document logging running in mock mode.")
                self.mongo_client = None
        else:
            logger.info("`pymongo` driver not installed. Document logging running in mock mode.")

    def _init_influxdb(self):
        influx_cfg = self.ming_cfg.get("influxdb", {})
        if HAS_INFLUXDB:
            try:
                url = influx_cfg.get("url", "http://localhost:8086")
                token = influx_cfg.get("token", "atf-super-secret-influx-token")
                self.org = influx_cfg.get("org", "atf_org")
                self.bucket = influx_cfg.get("bucket", "atf_telemetry")
                
                self.influx_client = InfluxDBClient(url=url, token=token, org=self.org, timeout=1000)
                self.influx_write_api = self.influx_client.write_api(write_options=SYNCHRONOUS)
                logger.info(f"✅ Telemetry connected to InfluxDB: {url} [Bucket: {self.bucket}]")
            except Exception as e:
                logger.warning(f"InfluxDB not available ({e}). Time-series logging running in mock mode.")
                self.influx_client = None
        else:
            logger.info("`influxdb-client` not installed. Time-series logging running in mock mode.")

    async def log_inspection(self, record: Dict[str, Any]):
        """Logs inspection record to MongoDB & InfluxDB simultaneously."""
        timestamp = time.time()
        doc = {
            "serial_number": record.get("serial_number", "UNKNOWN"),
            "timestamp": timestamp,
            "result_code": record.get("result_code"),
            "label": record.get("label"),
            "confidence": record.get("confidence"),
            "latency_ms": record.get("latency_ms"),
            "total_cycle_ms": record.get("total_cycle_ms"),
            "defect_count": record.get("defect_count", 0),
            "conveyor_position": record.get("conveyor_position", 0.0)
        }

        # 1. MongoDB Document Insert
        if self.mongo_coll is not None:
            try:
                self.mongo_coll.insert_one(doc)
            except Exception as e:
                logger.error(f"Error inserting into MongoDB: {e}")

        # 2. InfluxDB Time-Series Metric
        if self.influx_write_api:
            try:
                point = Point("inspection_telemetry") \
                    .tag("label", record.get("label")) \
                    .tag("serial_number", record.get("serial_number")) \
                    .field("result_code", int(record.get("result_code", 1))) \
                    .field("confidence", float(record.get("confidence", 0.0))) \
                    .field("latency_ms", float(record.get("latency_ms", 0.0))) \
                    .field("total_cycle_ms", int(record.get("total_cycle_ms", 0)))
                self.influx_write_api.write(bucket=self.bucket, org=self.org, record=point)
            except Exception as e:
                logger.error(f"Error writing point to InfluxDB: {e}")

        logger.debug(f"Telemetry logged for serial {record.get('serial_number')}")
