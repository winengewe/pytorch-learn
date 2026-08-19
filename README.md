# ⚡ End-to-End ATF (Automated Test Framework) System
### Industrial Defect Inspection & Telemetry Architecture

An end-to-end industrial Automated Test Framework (ATF) combining Beckhoff TwinCAT 3 PLC hardware control, a high-throughput Python PyADS Async Middleware Gateway, PyTorch Computer Vision Deep Learning inference models, a MING (MongoDB, InfluxDB, Nginx, Grafana) telemetry stack, and a Web-based HMI Control Center.

---

## 🏗️ System Architecture

```
                                    +-----------------------------+
                                    | Beckhoff TwinCAT 3 IPC      |
                                    | - ST State Machine          |
                                    | - GVL_ATF (Port 851)        |
                                    +--------------+--------------+
                                                   |
                                                   | ADS Protocol (pyads)
                                                   v
+------------------------+          +--------------+--------------+          +------------------------+
|   PyTorch AI Model     | <======> | Async PyADS Gateway         | <======> | Web UI / HMI Server    |
| - MobileNetV3 / ResNet |          | - Middleware Orchestrator   |          | - FastAPI + WebSockets |
| - AMP & InferenceMode  |          | - ADS Register Handshake    |          | - HTML5 Dashboard UI   |
+------------------------+          +--------------+--------------+          +------------------------+
                                                   |
                                                   | Log Records & Telemetry
                                                   v
                                    +--------------+--------------+
                                    |  MING Telemetry Stack       |
                                    | - MongoDB (Document DB)     |
                                    | - InfluxDB (Time-series)    |
                                    | - Nginx (Reverse Proxy)     |
                                    | - Grafana (Dashboards)      |
                                    +-----------------------------+
```

---

## 🚀 Key Subsystems & File Structure

* **`twincat/`**: Beckhoff TwinCAT 3 PLC Modules
  * `GVL_ATF.TCGVL`: Global Variable List declarations (Trigger, Serial No, Inspection Result, Cycle Time, Heartbeat).
  * `FB_ATF_TestController.TcPOU`: TwinCAT 3 Structured Text (ST) Function Block state machine.
* **`modeling/`**: PyTorch Computer Vision AI Pipeline
  * `atf_vision.py`: MobileNetV3 defect classifier running under `torch.inference_mode()`, dynamic device selection (`cuda`/`mps`/`cpu`), and AMP precision.
* **`engine/`**: Middleware & MING Persistence Layer
  * `ads_gateway.py`: Async PyADS Gateway bridging TwinCAT PLC memory registers with PyTorch inference and WebSockets.
  * `telemetry.py`: Dual-mode telemetry logger persisting part records to MongoDB and time-series metrics to InfluxDB.
* **`web_ui/`**: Industrial Web HMI & WebSockets Server
  * `server.py`: FastAPI server handling live WebSocket telemetry streams and manual ADS control overrides.
  * `static/`: Modern dark-theme industrial HMI UI (`index.html`, `styles.css`, `app.js`, Chart.js).
* **`docker/`**: MING Stack Infrastructure
  * `docker-compose.yml`: Containerized setup for MongoDB, InfluxDB v2, Nginx, and Grafana v10.
  * `grafana/`: Automated provisioning of datasources and dashboards.
* **`tools/`**: System Launchers & Hardware Simulators
  * `run_atf_system.py`: Master orchestrator & launcher script.
  * `simulate_twincat_ads.py`: TwinCAT hardware simulation tool for dry-running without a physical Beckhoff IPC.

---

## ⚙️ Quickstart Guide

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start MING Telemetry Stack (Docker)
```bash
docker-compose -f docker/docker-compose.yml up -d
```
* **Web UI HMI**: `http://localhost:8000`
* **Grafana Dashboards**: `http://localhost:3000` (User: `admin` / Password: `admin`)
* **InfluxDB API**: `http://localhost:8086`

### 3. Launch End-to-End ATF System (in Simulation Mode)
```bash
python tools/run_atf_system.py --config configs/atf_config.yaml --simulate-ads
```

---

## 🧪 Verification & Testing

Run unit & integration tests:
```bash
python -m unittest discover tests
```
