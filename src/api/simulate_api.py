"""
API simulator for real-time data streaming.
"""

import asyncio
import json
import time
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import uvicorn
import argparse
from pathlib import Path

from ..config import config
from ..utils.logger import get_logger
from ..data.generator import SalesDataGenerator

logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Sales Data API Simulator", version="1.0.0")

# Global variables
generator = None
speed_multiplier = 1.0
is_running = False


class EventStreamer:
    """Handle real-time event streaming."""
    
    def __init__(self, speed_multiplier: float = 1.0):
        """Initialize the event streamer."""
        self.speed_multiplier = speed_multiplier
        self.generator = SalesDataGenerator()
        self.event_queue = asyncio.Queue()
        self.is_running = False
        
    async def generate_events(self, start_date: str = '2024-01-01', 
                            end_date: str = '2024-12-31',
                            n_products: int = 50,
                            n_regions: int = 5):
        """Generate events and add them to the queue."""
        logger.info("Starting event generation")
        
        # Generate base data
        base_data = self.generator.generate_sales_data(
            start_date=start_date,
            end_date=end_date,
            n_products=n_products,
            n_regions=n_regions,
            daily_agg=False  # Individual orders, not daily aggregates
        )
        
        # Convert to events
        events = []
        for _, row in base_data.iterrows():
            event = {
                'timestamp': row['timestamp'].isoformat(),
                'order_id': row['order_id'],
                'customer_id': row['customer_id'],
                'product_id': row['product_id'],
                'category': row['category'],
                'price': float(row['price']),
                'quantity': int(row['quantity']),
                'revenue': float(row['revenue']),
                'region': row['region'],
                'channel': row['channel'],
                'promo': int(row['promo']),
                'currency': row['currency']
            }
            events.append(event)
        
        # Stream events
        for event in events:
            if not self.is_running:
                break
                
            await self.event_queue.put(event)
            
            # Control speed
            await asyncio.sleep(1.0 / self.speed_multiplier)
        
        logger.info("Event generation completed")
    
    async def get_events(self) -> Dict[str, Any]:
        """Get events from the queue."""
        try:
            event = await asyncio.wait_for(self.event_queue.get(), timeout=1.0)
            return event
        except asyncio.TimeoutError:
            return None
    
    def start(self):
        """Start the event streamer."""
        self.is_running = True
    
    def stop(self):
        """Stop the event streamer."""
        self.is_running = False


# Global event streamer
event_streamer = EventStreamer()


@app.on_event("startup")
async def startup_event():
    """Initialize the API on startup."""
    global event_streamer
    event_streamer = EventStreamer(speed_multiplier=config.api.speed_multiplier)
    logger.info("API simulator started")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    event_streamer.stop()
    logger.info("API simulator stopped")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Sales Data API Simulator",
        "version": "1.0.0",
        "endpoints": {
            "events": "/api/events",
            "health": "/health",
            "config": "/config"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "speed_multiplier": event_streamer.speed_multiplier,
        "is_running": event_streamer.is_running
    }


@app.get("/config")
async def get_config():
    """Get current configuration."""
    return {
        "speed_multiplier": event_streamer.speed_multiplier,
        "is_running": event_streamer.is_running
    }


@app.post("/config")
async def update_config(config_data: Dict[str, Any]):
    """Update configuration."""
    if "speed_multiplier" in config_data:
        event_streamer.speed_multiplier = config_data["speed_multiplier"]
    
    if "start" in config_data:
        event_streamer.start()
    
    if "stop" in config_data:
        event_streamer.stop()
    
    return {"message": "Configuration updated"}


@app.get("/api/events")
async def get_events():
    """Get a single event."""
    event = await event_streamer.get_events()
    if event is None:
        raise HTTPException(status_code=404, detail="No events available")
    
    return event


@app.get("/api/events/stream")
async def stream_events():
    """Stream events in real-time."""
    async def event_generator():
        while event_streamer.is_running:
            event = await event_streamer.get_events()
            if event is not None:
                yield f"data: {json.dumps(event)}\n\n"
            else:
                await asyncio.sleep(0.1)
    
    return StreamingResponse(
        event_generator(),
        media_type="text/plain",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )


@app.post("/api/events/start")
async def start_event_generation(request: Dict[str, Any]):
    """Start event generation."""
    start_date = request.get("start_date", "2024-01-01")
    end_date = request.get("end_date", "2024-12-31")
    n_products = request.get("n_products", 50)
    n_regions = request.get("n_regions", 5)
    
    event_streamer.start()
    
    # Start event generation in background
    asyncio.create_task(event_streamer.generate_events(
        start_date=start_date,
        end_date=end_date,
        n_products=n_products,
        n_regions=n_regions
    ))
    
    return {"message": "Event generation started"}


@app.post("/api/events/stop")
async def stop_event_generation():
    """Stop event generation."""
    event_streamer.stop()
    return {"message": "Event generation stopped"}


@app.get("/api/events/batch")
async def get_batch_events(count: int = 10):
    """Get a batch of events."""
    events = []
    for _ in range(count):
        event = await event_streamer.get_events()
        if event is not None:
            events.append(event)
        else:
            break
    
    if not events:
        raise HTTPException(status_code=404, detail="No events available")
    
    return {"events": events, "count": len(events)}


@app.get("/api/events/stats")
async def get_event_stats():
    """Get event statistics."""
    return {
        "queue_size": event_streamer.event_queue.qsize(),
        "is_running": event_streamer.is_running,
        "speed_multiplier": event_streamer.speed_multiplier,
        "timestamp": datetime.now().isoformat()
    }


class APISimulator:
    """Main API simulator class."""
    
    def __init__(self, host: str = "0.0.0.0", port: int = 8000):
        """Initialize the API simulator."""
        self.host = host
        self.port = port
        self.app = app
    
    def run(self, speed_multiplier: float = 1.0):
        """Run the API simulator."""
        global event_streamer
        event_streamer.speed_multiplier = speed_multiplier
        
        logger.info(f"Starting API simulator on {self.host}:{self.port}")
        logger.info(f"Speed multiplier: {speed_multiplier}x")
        
        uvicorn.run(
            self.app,
            host=self.host,
            port=self.port,
            log_level="info"
        )


def main():
    """Main function for command line usage."""
    parser = argparse.ArgumentParser(description="Sales Data API Simulator")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--speed", type=float, default=1.0, help="Speed multiplier")
    
    args = parser.parse_args()
    
    simulator = APISimulator(host=args.host, port=args.port)
    simulator.run(speed_multiplier=args.speed)


if __name__ == "__main__":
    main()
