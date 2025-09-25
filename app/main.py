"""
Main FastAPI application for Healthcare Chat API

This module sets up the FastAPI application with proper configuration,
middleware, exception handling, and API documentation.
"""

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Dict, Any

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi

from .config import settings, get_cors_settings
from .models.schemas import ErrorResponse, HealthStatus, ApiStatus


# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format=settings.log_format
)
logger = logging.getLogger(__name__)

# Application startup time for uptime calculation
startup_time = datetime.now()

# Application statistics
app_stats = {
    "documents_processed": 0,
    "queries_handled": 0,
    "total_requests": 0,
    "errors": 0
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Healthcare Chat API starting up...")
    
    # Create necessary directories
    import os
    os.makedirs(settings.upload_directory, exist_ok=True)
    os.makedirs(settings.chroma_persist_directory, exist_ok=True)
    
    logger.info(f"Upload directory: {settings.upload_directory}")
    logger.info(f"ChromaDB directory: {settings.chroma_persist_directory}")
    
    # Initialize database
    try:
        from .database.database import create_tables, engine
        from .database.models import User
        from .auth.auth_service import auth_service
        
        # Create tables
        create_tables()
        logger.info("✅ Database tables created/verified")
        
        # Create default admin user if none exists
        from .database.database import SessionLocal
        db = SessionLocal()
        try:
            admin_user = db.query(User).filter(User.is_superuser == True).first()
            if not admin_user:
                admin_user = auth_service.create_user(
                    db=db,
                    username="admin",
                    email="admin@healthcarechat.com",
                    password="admin123",  # Change this in production!
                    full_name="System Administrator"
                )
                if admin_user:
                    admin_user.is_superuser = True
                    db.commit()
                    logger.info("✅ Default admin user created (username: admin, password: admin123)")
                    logger.warning("⚠️  Please change the default admin password in production!")
        except Exception as e:
            logger.error(f"Error creating admin user: {e}")
        finally:
            db.close()
        
    except Exception as e:
        logger.error(f"Database initialization error: {e}")
        logger.warning("Continuing without database initialization")
    
    yield
    
    # Shutdown
    logger.info("Healthcare Chat API shutting down...")
    
    try:
        from .database.database import close_db_connections
        await close_db_connections()
        logger.info("✅ Database connections closed")
    except Exception as e:
        logger.error(f"Error closing database connections: {e}")


# Create FastAPI application
app = FastAPI(
    title=settings.api_name,
    version=settings.api_version,
    description="""
    ## Healthcare Chat API
    
    A FastAPI-based backend service that processes healthcare documents and provides 
    intelligent chat capabilities using Retrieval-Augmented Generation (RAG).
    
    ### Features
    
    * **Document Processing**: Upload and process PDF, DOCX, and TXT healthcare documents
    * **Medical Entity Extraction**: Automatically extract medications, diagnoses, lab values, and other medical entities
    * **Intelligent Chat**: Ask questions about your healthcare documents using natural language
    * **Vector Similarity Search**: Find relevant document sections based on semantic similarity
    * **Medical Terminology Support**: Handles medical abbreviations and terminology
    * **Healthcare Document Types**: Supports lab reports, prescriptions, discharge summaries, and more
    
    ### Important Medical Disclaimer
    
    ⚠️ **This information is for educational purposes only and should not replace professional 
    medical advice. Always consult with qualified healthcare providers for medical decisions.**
    
    ### Security & Privacy
    
    * Documents are processed locally
    * No patient data is stored permanently (configure based on your needs)
    * API includes rate limiting and validation
    
    ### Usage
    
    1. Upload healthcare documents via `/api/v1/documents/upload`
    2. Documents are automatically processed and indexed
    3. Use `/api/v1/chat/message` to ask questions about your documents
    4. View chat history and manage sessions
    
    """,
    lifespan=lifespan,
    docs_url="/docs" if settings.environment == "development" else None,
    redoc_url="/redoc" if settings.environment == "development" else None,
)

# CORS middleware
cors_settings = get_cors_settings()
app.add_middleware(
    CORSMiddleware,
    **cors_settings
)

# Trusted host middleware for production
if settings.environment == "production":
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["localhost", "127.0.0.1", "*.yourdomain.com"]
    )


# Middleware for request logging and statistics
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log requests and track statistics"""
    start_time = time.time()
    
    # Track request
    app_stats["total_requests"] += 1
    
    # Log request
    logger.info(f"Request: {request.method} {request.url}")
    
    try:
        response = await call_next(request)
        
        # Calculate processing time
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = str(process_time)
        
        # Log response
        logger.info(f"Response: {response.status_code} ({process_time:.3f}s)")
        
        return response
        
    except Exception as e:
        # Track error
        app_stats["errors"] += 1
        logger.error(f"Request error: {str(e)}")
        raise


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions"""
    error_response = ErrorResponse(
        error=f"HTTP_{exc.status_code}",
        message=exc.detail,
        detail=f"Request: {request.method} {request.url}",
        request_id=None
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response.model_dump(mode='json')
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle value errors"""
    app_stats["errors"] += 1
    error_response = ErrorResponse(
        error="VALIDATION_ERROR",
        message="Invalid input provided",
        detail=str(exc),
        request_id=None
    )
    return JSONResponse(
        status_code=400,
        content=error_response.model_dump(mode='json')
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions"""
    app_stats["errors"] += 1
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    
    error_response = ErrorResponse(
        error="INTERNAL_SERVER_ERROR",
        message="An unexpected error occurred",
        detail=str(exc) if settings.debug else "Contact system administrator",
        request_id=None
    )
    return JSONResponse(
        status_code=500,
        content=error_response.model_dump(mode='json')
    )


# Health check endpoints
@app.get("/api/v1/health", response_model=HealthStatus, tags=["Health"])
async def health_check():
    """Check API health status"""
    components = {
        "database": "healthy",  # Would check actual database connection
        "embedding_service": "healthy",  # Would check embedding service
        "document_processor": "healthy",  # Would check document processor
        "vector_store": "healthy"  # Would check vector store
    }
    
    # Determine overall status
    overall_status = "healthy"
    if any(status != "healthy" for status in components.values()):
        overall_status = "degraded"
    
    uptime = (datetime.now() - startup_time).total_seconds()
    
    return HealthStatus(
        status=overall_status,
        version=settings.api_version,
        components=components,
        uptime_seconds=uptime
    )


@app.get("/api/v1/status", response_model=ApiStatus, tags=["Health"])
async def api_status():
    """Get detailed API status information"""
    uptime = (datetime.now() - startup_time).total_seconds()
    
    health = HealthStatus(
        status="healthy",
        version=settings.api_version,
        components={
            "database": "healthy",
            "embedding_service": "healthy",
            "document_processor": "healthy",
            "vector_store": "healthy"
        },
        uptime_seconds=uptime
    )
    
    return ApiStatus(
        service_name=settings.api_name,
        version=settings.api_version,
        environment=settings.environment,
        health=health,
        statistics=app_stats.copy(),
        configuration={
            "max_file_size": settings.max_file_size,
            "allowed_file_types": settings.allowed_file_types,
            "chunk_size": settings.chunk_size,
            "max_message_length": settings.max_message_length,
            "embedding_model": settings.embedding_model
        }
    )


# Root endpoint
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Healthcare Chat API",
        "version": settings.api_version,
        "docs": "/docs" if settings.environment == "development" else "Contact administrator",
        "health": "/api/v1/health",
        "status": "/api/v1/status"
    }


# Custom OpenAPI schema
def custom_openapi():
    """Generate custom OpenAPI schema"""
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title=settings.api_name,
        version=settings.api_version,
        description=app.description,
        routes=app.routes,
    )
    
    # Add security schemes
    openapi_schema["components"]["securitySchemes"] = {
        "ApiKeyAuth": {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-Key"
        }
    }
    
    # Add medical disclaimer to info
    openapi_schema["info"]["x-disclaimer"] = settings.medical_disclaimer
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi


# Include routers
from .api import documents, chat, auth
app.include_router(auth.router, prefix="/api/v1", tags=["Authentication"])
app.include_router(documents.router, prefix="/api/v1", tags=["Documents"])
app.include_router(chat.router, prefix="/api/v1", tags=["Chat"])


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        log_level=settings.log_level.lower()
    )