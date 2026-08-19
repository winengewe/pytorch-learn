import argparse
import asyncio
import logging
import os
import sys
import uvicorn
import yaml

# Add parent directory to path for clean imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modeling.atf_vision import ATFInferenceEngine
from engine.ads_gateway import TwinCATADSGateway
from engine.telemetry import MINGTelemetryLogger
from web_ui.server import app, set_orchestrator, broadcast_inspection_event
from tools.simulate_twincat_ads import run_ads_simulator_loop

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("ATF_Orchestrator")

class ATFSystemOrchestrator:
    def __init__(self, config_path: str, simulate_ads: bool = False):
        self.config_path = config_path
        self.config = self._load_config()
        if simulate_ads:
            self.config["twincat_ads"]["simulation_mode"] = True

        self.total_inspections_count = 0

        # Initialize Subsystems
        logger.info("Initializing PyTorch Computer Vision Engine...")
        self.vision_engine = ATFInferenceEngine(self.config.get("vision_ai", {}))

        logger.info("Initializing MING Telemetry Logger (MongoDB + InfluxDB)...")
        self.telemetry_logger = MINGTelemetryLogger(self.config)

        logger.info("Initializing Beckhoff TwinCAT ADS Middleware Gateway...")
        self.ads_gateway = TwinCATADSGateway(
            self.config,
            inference_engine=self.vision_engine,
            telemetry_logger=self.telemetry_logger
        )

        set_orchestrator(self)

    def _load_config(self):
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    async def handle_inspection_callback(self, result_data: dict):
        self.total_inspections_count += 1
        await broadcast_inspection_event(result_data)

    async def start(self):
        # 1. Connect ADS Gateway
        self.ads_gateway.connect()

        # 2. Spawn ADS Async Event Polling Loop
        asyncio.create_task(self.ads_gateway.run_loop(self.handle_inspection_callback))

        # 3. Spawn TwinCAT Simulator if enabled
        if self.ads_gateway.simulation_mode:
            asyncio.create_task(run_ads_simulator_loop(self.ads_gateway, interval_seconds=3.0))

        # 4. Start FastAPI HMI Server
        hmi_cfg = self.config.get("web_hmi", {})
        host = hmi_cfg.get("host", "0.0.0.0")
        port = hmi_cfg.get("port", 8000)

        logger.info(f"🌐 Launching ATF Web HMI Control Center at http://{host}:{port}")
        config = uvicorn.Config(app=app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)
        await server.serve()

    def shutdown(self):
        logger.info("Shutting down ATF System...")
        self.ads_gateway.disconnect()

def main():
    parser = argparse.ArgumentParser(description="End-to-End ATF System Launcher")
    parser.add_argument("--config", default="configs/atf_config.yaml", help="Path to system YAML config")
    parser.add_argument("--simulate-ads", action="store_true", help="Force TwinCAT ADS simulation mode")
    args = parser.parse_args()

    orchestrator = ATFSystemOrchestrator(args.config, simulate_ads=args.simulate_ads)
    try:
        asyncio.run(orchestrator.start())
    except KeyboardInterrupt:
        orchestrator.shutdown()

if __name__ == "__main__":
    main()
