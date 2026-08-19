import asyncio
import logging
import random
import time

logger = logging.getLogger(__name__)

async def run_ads_simulator_loop(ads_gateway, interval_seconds: float = 3.0):
    """
    Background simulation worker that simulates part arrival, sensor triggers,
    and conveyor position movement on Beckhoff TwinCAT PLC.
    """
    logger.info("🤖 Beckhoff TwinCAT PLC Hardware Simulator started.")
    counter = 1

    while ads_gateway.is_running:
        try:
            # Simulate part conveyor arrival every N seconds
            await asyncio.sleep(interval_seconds)

            serial_no = f"SN-ATF-2026-{counter:04d}"
            part_type = random.choice([1, 1, 1, 2]) # 75% Pass, 25% Defect
            conveyor_pos = round(100.0 + counter * 5.5, 2)

            plc = ads_gateway.plc_client
            symbols = ads_gateway.symbols

            # Write sensor values to TwinCAT memory symbols
            plc.write_by_name(symbols["part_serial_number"], serial_no)
            plc.write_by_name(symbols["part_type_id"], part_type)
            plc.write_by_name(symbols["conveyor_position"], conveyor_pos)
            
            # Pulse hardware proximity sensor trigger flag
            plc.write_by_name(symbols["trigger_inspection"], True)

            logger.info(f"📍 [PLC SIMULATOR] Proximity Sensor Triggered -> Part: {serial_no} (Pos: {conveyor_pos}mm)")
            counter += 1

        except Exception as e:
            logger.error(f"Error in PLC simulator loop: {e}")
