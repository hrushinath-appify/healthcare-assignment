#!/usr/bin/env python3
"""
Simple script to run the Healthcare Chat API server
"""

import sys
import os
import uvicorn

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the FastAPI app
from app.main import app

if __name__ == "__main__":
    print("🚀 Starting Healthcare Chat API...")
    print("📖 API Documentation will be available at: http://localhost:8001/docs")
    print("🔍 Health check at: http://localhost:8001/api/v1/health")
    print("Press CTRL+C to stop the server")
    print("-" * 60)
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )