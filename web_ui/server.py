import asyncio
import logging
import os
from typing import Dict, Any, List
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logger = logging.getLogger(__name__)

app = FastAPI(title="ATF HMI & Web Control Gateway", version="1.0.0")

# Enable CORS for industrial HMI devices
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Active WebSocket Connections Pool
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"HMI Client Connected. Total connections: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info("HMI Client Disconnected.")

    async def broadcast(self, message: Dict[str, Any]):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                logger.error(f"Error broadcasting WebSocket message: {e}")

manager = ConnectionManager()

# Global state references (injected by system orchestrator)
SYSTEM_ORCHESTRATOR = None

def set_orchestrator(orchestrator):
    global SYSTEM_ORCHESTRATOR
    SYSTEM_ORCHESTRATOR = orchestrator

# Data Transfer Objects
class TriggerRequest(BaseModel):
    serial_number: str = "MANUAL-TRIGGER-001"
    part_type_id: int = 1
    force_defect: bool = False

@app.get("/api/status")
async def get_system_status():
    if not SYSTEM_ORCHESTRATOR:
        return {"status": "INITIALIZING", "twincat_connected": False}
    
    return {
        "status": "RUNNING",
        "system_name": SYSTEM_ORCHESTRATOR.config.get("system", {}).get("name"),
        "simulation_mode": SYSTEM_ORCHESTRATOR.ads_gateway.simulation_mode,
        "device": str(SYSTEM_ORCHESTRATOR.vision_engine.device),
        "total_inspections": SYSTEM_ORCHESTRATOR.total_inspections_count
    }

@app.post("/api/trigger")
async def manual_trigger(req: TriggerRequest):
    if not SYSTEM_ORCHESTRATOR:
        raise HTTPException(status_code=503, detail="System orchestrator not active.")
    
    logger.info(f"Manual HMI Trigger Request: {req.serial_number}")
    # Write trigger directly into TwinCAT ADS Gateway
    plc = SYSTEM_ORCHESTRATOR.ads_gateway.plc_client
    symbols = SYSTEM_ORCHESTRATOR.ads_gateway.symbols
    
    plc.write_by_name(symbols["part_serial_number"], req.serial_number)
    plc.write_by_name(symbols["part_type_id"], 2 if req.force_defect else 1)
    plc.write_by_name(symbols["trigger_inspection"], True)

    return {"status": "TRIGGERED", "serial_number": req.serial_number}

@app.websocket("/ws/telemetry")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Keepalive ping/pong
            data = await websocket.receive_text()
            await websocket.send_json({"type": "PONG", "payload": data})
    except WebSocketDisconnect:
        manager.disconnect(websocket)

async def broadcast_inspection_event(event_data: Dict[str, Any]):
    """Called by PyADS Gateway upon completing a PyTorch inspection pass."""
    await manager.broadcast({
        "type": "INSPECTION_EVENT",
        "data": event_data
    })

# Mount static files for HMI Frontend
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
