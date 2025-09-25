#!/usr/bin/env python3
"""
Production Healthcare Chat API Server

This server runs the complete RAG application with all components.
"""

import sys
import os
from pathlib import Path

# Add project to Python path
sys.path.insert(0, str(Path(__file__).parent))

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    # Import application services
    from app.config import settings
    from app.services.chat_service import chat_service
    from app.services.vector_db_service import vector_db_service
    
    logger.info("✅ All services imported successfully")
    
except Exception as e:
    logger.error(f"❌ Error importing services: {e}")
    sys.exit(1)

# Create FastAPI app
app = FastAPI(
    title="Healthcare Chat API - Production",
    description="RAG-powered healthcare document chat assistant",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=settings.allowed_methods,
    allow_headers=settings.allowed_headers,
)

# Request models
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    document_ids: Optional[List[str]] = None
    include_medical_disclaimer: bool = True

class ChatResponse(BaseModel):
    response: str
    session_id: str
    confidence_score: float
    processing_time: float
    sources: List[dict]
    timestamp: datetime
    
@app.get("/health")
async def health_check():
    """Health check endpoint with system status"""
    try:
        # Get system status
        vector_stats = vector_db_service.get_collection_stats()
        
        return {
            "status": "healthy",
            "message": "Healthcare Chat API is running",
            "services": {
                "llm_backend": chat_service.llm_backend,
                "vector_db": vector_stats.get("backend", "unknown"),
                "total_documents": vector_stats.get("total_chunks", 0)
            },
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return {
            "status": "degraded", 
            "message": f"Some services may be unavailable: {e}",
            "timestamp": datetime.now().isoformat()
        }

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Chat endpoint with RAG pipeline
    
    Processes medical questions using RAG (Retrieval-Augmented Generation)
    """
    try:
        session_id = request.session_id or f"session-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        
        # Use RAG pipeline
        result = chat_service.rag_pipeline(
            query=request.message,
            document_ids=request.document_ids,
            top_k=settings.max_relevant_chunks
        )
        
        # Format response
        response = ChatResponse(
            response=result.get('response', 'Unable to process request'),
            session_id=session_id,
            confidence_score=result.get('confidence_score', 0.0),
            processing_time=result.get('processing_time', 0.0),
            sources=result.get('sources', []),
            timestamp=datetime.now()
        )
        
        logger.info(f"Chat request processed: {len(request.message)} chars -> {len(response.response)} chars")
        return response
        
    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"Chat processing failed: {str(e)}"
        )

@app.get("/documents")
async def list_documents():
    """List processed documents in the system"""
    try:
        stats = vector_db_service.get_collection_stats()
        
        return {
            "total_documents": stats.get("total_chunks", 0),
            "backend": stats.get("backend", "unknown"),
            "collection_name": stats.get("collection_name", "N/A"),
            "message": f"Found {stats.get('total_chunks', 0)} processed document chunks"
        }
        
    except Exception as e:
        logger.error(f"Documents endpoint error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve documents: {str(e)}"
        )

@app.get("/system/status")
async def system_status():
    """Detailed system status for monitoring"""
    try:
        return {
            "api": {
                "name": settings.api_name,
                "version": settings.api_version,
                "environment": settings.environment
            },
            "services": {
                "chat_service": {
                    "llm_backend": chat_service.llm_backend,
                    "status": "operational"
                },
                "vector_db": vector_db_service.get_collection_stats(),
                "embedding": {
                    "backend": "openai" if settings.openai_api_key else "mock",
                    "model": settings.openai_model
                }
            },
            "configuration": {
                "max_relevant_chunks": settings.max_relevant_chunks,
                "similarity_threshold": settings.similarity_threshold,
                "medical_disclaimer_enabled": bool(settings.medical_disclaimer)
            }
        }
    except Exception as e:
        logger.error(f"Status endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def main():
    """Run the production server"""
    print("🚀 Starting Healthcare Chat API - Production Server")
    print("=" * 60)
    print(f"📍 Environment: {settings.environment}")
    print(f"🤖 LLM Backend: {chat_service.llm_backend}")
    
    # Get vector DB stats
    try:
        stats = vector_db_service.get_collection_stats()
        print(f"🗄️  Vector DB: {stats.get('backend')} ({stats.get('total_chunks', 0)} chunks)")
    except Exception as e:
        print(f"⚠️  Vector DB: Error getting stats - {e}")
    
    print(f"🌐 Server will start on: http://0.0.0.0:{settings.port}")
    print(f"📖 API Documentation: http://localhost:{settings.port}/docs")
    print(f"🔍 Health Check: http://localhost:{settings.port}/health")
    print(f"💬 Chat API: http://localhost:{settings.port}/chat")
    print("-" * 60)
    
    # Start server
    uvicorn.run(
        app, 
        host=settings.host,
        port=settings.port,
        reload=False,  # Disable reload in production
        log_level="info"
    )

if __name__ == "__main__":
    main()