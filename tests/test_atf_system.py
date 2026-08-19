import unittest
import asyncio
import os
import yaml
from PIL import Image

from modeling.atf_vision import ATFInferenceEngine, ATFVisionInspector
from engine.ads_gateway import SimulatedADSClient, TwinCATADSGateway

class TestATFSystem(unittest.TestCase):
    def setUp(self):
        self.config = {
            "twincat_ads": {
                "net_id": "127.0.0.1.1.1",
                "port": 851,
                "simulation_mode": True,
                "symbols": {
                    "trigger_inspection": "GVL_ATF.bTriggerInspection",
                    "part_serial_number": "GVL_ATF.sPartSerialNumber",
                    "part_type_id": "GVL_ATF.nPartTypeId",
                    "conveyor_position": "GVL_ATF.fConveyorPosition",
                    "inspection_result": "GVL_ATF.nInspectionResult",
                    "confidence_score": "GVL_ATF.fConfidenceScore",
                    "defect_count": "GVL_ATF.nDefectCount",
                    "cycle_time_ms": "GVL_ATF.nCycleTimeMs",
                    "system_state": "GVL_ATF.nSystemState",
                    "heartbeat": "GVL_ATF.bHeartbeat"
                }
            },
            "vision_ai": {
                "num_classes": 3,
                "confidence_threshold": 0.85,
                "device": "cpu"
            }
        }

    def test_vision_engine_inference(self):
        engine = ATFInferenceEngine(self.config["vision_ai"])
        frame = engine.generate_synthetic_frame(simulate_defect=False)
        result = engine.inspect_image(frame)
        
        self.assertIn("result_code", result)
        self.assertIn(result["result_code"], [1, 2])
        self.assertIn("confidence", result)
        self.assertIn("latency_ms", result)

    def test_simulated_ads_client(self):
        client = SimulatedADSClient("127.0.0.1.1.1", 851)
        client.open()
        
        client.write_by_name("GVL_ATF.sPartSerialNumber", "SN-TEST-999")
        read_val = client.read_by_name("GVL_ATF.sPartSerialNumber")
        self.assertEqual(read_val, "SN-TEST-999")
        
        client.close()

if __name__ == "__main__":
    unittest.main()
