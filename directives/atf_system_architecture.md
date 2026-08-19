# ATF (Automated Test Framework) System Directive

## Overview
This directive governs the design, deployment, and operation of the Industrial Automated Test Framework (ATF) for Vision & Defect Inspection. The system integrates Beckhoff TwinCAT 3 PLC hardware, a Python Async PyADS Middleware Gateway, PyTorch Computer Vision AI models, a MING (MongoDB, InfluxDB, Nginx, Grafana) infrastructure stack, and a Web-based HMI UI.

---

## Architecture Stack

1. **Beckhoff TwinCAT 3 PLC Layer (`twincat/`)**
   - Implements `FB_ATF_TestController` Structured Text (ST) state machine.
   - Exposes ADS Global Variable List (`GVL_ATF`) on Port 851.
   - Drives motion axes, sensor triggers, strobe lights, and pneumatic pass/reject actuators.

2. **Async PyADS & Inference Middleware (`engine/ads_gateway.py` & `modeling/atf_vision.py`)**
   - Connects to TwinCAT ADS via `pyads` (or simulated ADS memory router).
   - Listens for `bTriggerInspection` hardware signals.
   - Executes PyTorch `DefectInspectionModel` inference under `torch.inference_mode()` with dynamic batching.
   - Writes `nInspectionResult` (PASS=1, FAIL=2), `fConfidenceScore`, and `nCycleTimeMs` back to TwinCAT PLC in under 15ms.

3. **MING Stack Infrastructure (`docker/docker-compose.yml`)**
   - **MongoDB**: Stores part serial numbers, full inspection payloads, defect bounding boxes, and test execution histories.
   - **InfluxDB**: Captures real-time time-series telemetry (PLC cycle time, motor positions, GPU temperature, frame latency).
   - **Nginx**: Reverse proxies HTTP/WebSocket requests to Web UI and Grafana dashboards.
   - **Grafana**: Visualizes long-term quality trends, yield rates, and hardware diagnostics.

4. **Web UI / HMI Server (`web_ui/`)**
   - FastAPI server hosting static HMI assets and WebSocket streaming endpoint.
   - Real-time display of camera frames, pass/reject stats, live telemetry graphs, and manual ADS control overrides.

---

## Execution SOP

1. **Start Infrastructure Stack**:
   ```bash
   docker-compose -f docker/docker-compose.yml up -d
   ```

2. **Launch ATF System (with TwinCAT ADS Simulator or Live PLC)**:
   ```bash
   python tools/run_atf_system.py --config configs/atf_config.yaml --simulate-ads
   ```

3. **Verify HMI & Grafana**:
   - Web UI HMI: `http://localhost:8000`
   - Grafana Dashboard: `http://localhost:3000` (admin / admin)
