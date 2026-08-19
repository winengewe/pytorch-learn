import asyncio
import logging
import time
from typing import Dict, Any, Callable, Optional

logger = logging.getLogger(__name__)

# Try importing real pyads library, otherwise fallback to virtual simulation driver
try:
    import pyads
    HAS_PYADS = True
except (ImportError, OSError, Exception) as e:
    HAS_PYADS = False
    logger.warning(f"Native TwinCAT ADS DLL not loaded ({e}). Running in Simulated PyADS Gateway Mode.")

class SimulatedADSClient:
    """
    Virtual TwinCAT 3 ADS Router simulator providing in-memory AMS Symbol tables
    for local development and non-Windows platform execution.
    """
    def __init__(self, net_id: str, port: int):
        self.net_id = net_id
        self.port = port
        self.is_open = False
        self._symbols = {
            "GVL_ATF.bTriggerInspection": False,
            "GVL_ATF.sPartSerialNumber": "SN-ATF-2026-0001",
            "GVL_ATF.nPartTypeId": 1,
            "GVL_ATF.fConveyorPosition": 125.4,
            "GVL_ATF.nInspectionResult": 0,
            "GVL_ATF.fConfidenceScore": 0.0,
            "GVL_ATF.nDefectCount": 0,
            "GVL_ATF.nCycleTimeMs": 0,
            "GVL_ATF.nSystemState": 10,
            "GVL_ATF.bHeartbeat": False
        }

    def open(self):
        self.is_open = True
        logger.info(f"Connected to Simulated TwinCAT ADS Router (NetID: {self.net_id}:{self.port})")

    def close(self):
        self.is_open = False
        logger.info("Closed ADS Connection.")

    def read_by_name(self, name: str, plc_datatype: Any = None) -> Any:
        return self._symbols.get(name, 0)

    def write_by_name(self, name: str, value: Any, plc_datatype: Any = None):
        self._symbols[name] = value

class TwinCATADSGateway:
    """
    High-Performance Async ADS Middleware Gateway connecting Beckhoff IPC TwinCAT 3 PLC
    to PyTorch Inference Engine and Web HMI Telemetry.
    """
    def __init__(self, config: Dict[str, Any], inference_engine: Any, telemetry_logger: Optional[Any] = None):
        self.config = config
        self.ads_config = config.get("twincat_ads", {})
        self.symbols = self.ads_config.get("symbols", {})
        self.simulation_mode = self.ads_config.get("simulation_mode", True) or not HAS_PYADS
        
        self.net_id = self.ads_config.get("net_id", "127.0.0.1.1.1")
        self.port = self.ads_config.get("port", 851)
        self.polling_interval = self.ads_config.get("polling_interval_ms", 10) / 1000.0

        self.inference_engine = inference_engine
        self.telemetry_logger = telemetry_logger
        self.plc_client = None
        self.is_running = False
        self._heartbeat_state = False

    def connect(self):
        """Initializes connection to Beckhoff TwinCAT ADS Router."""
        if self.simulation_mode or not HAS_PYADS:
            self.plc_client = SimulatedADSClient(self.net_id, self.port)
        else:
            self.plc_client = pyads.Connection(self.net_id, self.port)
            
        self.plc_client.open()
        logger.info(f"✅ TwinCAT ADS Gateway connected (Simulation: {self.simulation_mode})")

    def disconnect(self):
        """Safely closes ADS connection."""
        if self.plc_client and self.plc_client.is_open:
            self.plc_client.close()
        logger.info("TwinCAT ADS Gateway disconnected.")

    async def run_loop(self, on_inspection_callback: Optional[Callable[[Dict[str, Any]], None]] = None):
        """
        Async event loop monitoring PLC inspection triggers, executing PyTorch AI inference,
        writing decisions back to TwinCAT registers, and streaming telemetry.
        """
        self.is_running = True
        logger.info("🚀 PyADS Gateway async polling loop activated.")
        
        last_heartbeat = time.perf_counter()

        while self.is_running:
            try:
                # 1. Heartbeat management (toggle every 500ms for PLC watchdog)
                if time.perf_counter() - last_heartbeat > 0.5:
                    self._heartbeat_state = not self._heartbeat_state
                    self.plc_client.write_by_name(self.symbols["heartbeat"], self._heartbeat_state)
                    last_heartbeat = time.perf_counter()

                # 2. Poll hardware trigger signal from TwinCAT GVL
                b_trigger = self.plc_client.read_by_name(self.symbols["trigger_inspection"])

                if b_trigger:
                    start_time = time.perf_counter()

                    # Read part metadata from PLC registers
                    serial_no = str(self.plc_client.read_by_name(self.symbols["part_serial_number"]))
                    part_type = self.plc_client.read_by_name(self.symbols["part_type_id"])
                    position = self.plc_client.read_by_name(self.symbols["conveyor_position"])

                    logger.info(f"⚡ PLC Trigger Received! Processing Part: {serial_no} (Type: {part_type}, Pos: {position}mm)")

                    # Generate/Acquire image frame & execute PyTorch inference
                    frame = self.inference_engine.generate_synthetic_frame(simulate_defect=(part_type % 2 == 0))
                    result = self.inference_engine.inspect_image(frame)

                    total_cycle_ms = int((time.perf_counter() - start_time) * 1000)
                    result["total_cycle_ms"] = total_cycle_ms
                    result["serial_number"] = serial_no
                    result["conveyor_position"] = position

                    # 3. Write inspection decision directly to TwinCAT PLC ADS registers
                    self.plc_client.write_by_name(self.symbols["inspection_result"], result["result_code"])
                    self.plc_client.write_by_name(self.symbols["confidence_score"], float(result["confidence"]))
                    self.plc_client.write_by_name(self.symbols["defect_count"], result["defect_count"])
                    self.plc_client.write_by_name(self.symbols["cycle_time_ms"], total_cycle_ms)

                    # Acknowledge trigger reset to PLC
                    self.plc_client.write_by_name(self.symbols["trigger_inspection"], False)

                    logger.info(
                        f"✅ Inspection complete: {result['label']} | "
                        f"Confidence: {result['confidence']:.2%} | "
                        f"PLC Result Code: {result['result_code']} | "
                        f"Latency: {total_cycle_ms}ms"
                    )

                    # 4. Log to MING telemetry stack (MongoDB + InfluxDB)
                    if self.telemetry_logger:
                        await self.telemetry_logger.log_inspection(result)

                    # 5. Broadcast to Web UI HMI WebSockets
                    if on_inspection_callback:
                        await on_inspection_callback(result)

            except Exception as e:
                logger.error(f"Error in ADS gateway polling loop: {e}", exc_info=True)

            await asyncio.sleep(self.polling_interval)
