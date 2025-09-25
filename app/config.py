"""
Configuration management for Healthcare Chat API

This module handles environment variables, API keys, and configuration settings.
"""

import os
from typing import Optional, List
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings and configuration"""
    
    # API Configuration
    api_name: str = Field(default="Healthcare Chat API", description="API name")
    api_version: str = Field(default="1.0.0", description="API version")
    environment: str = Field(default="development", description="Environment (development/production)")
    debug: bool = Field(default=True, description="Debug mode")
    
    # Server Configuration
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port")
    reload: bool = Field(default=True, description="Auto-reload on changes")
    
    # Security Configuration
    secret_key: str = Field(
        default="your-secret-key-change-in-production",
        description="Secret key for encryption"
    )
    jwt_secret_key: str = Field(
        default="jwt-secret-key-change-in-production",
        description="JWT secret key for token signing"
    )
    jwt_algorithm: str = Field(
        default="HS256",
        description="JWT algorithm"
    )
    jwt_access_token_expire_minutes: int = Field(
        default=30,
        description="JWT access token expiration time in minutes"
    )
    jwt_refresh_token_expire_days: int = Field(
        default=7,
        description="JWT refresh token expiration time in days"
    )
    api_keys: List[str] = Field(
        default=[],
        description="Valid API keys for service authentication"
    )
    require_authentication: bool = Field(
        default=False,
        description="Whether authentication is required for API access"
    )
    allowed_origins: List[str] = Field(
        default=["*"], 
        description="CORS allowed origins"
    )
    allowed_methods: List[str] = Field(
        default=["*"], 
        description="CORS allowed methods"
    )
    allowed_headers: List[str] = Field(
        default=["*"], 
        description="CORS allowed headers"
    )
    
    # File Upload Configuration
    max_file_size: int = Field(
        default=50 * 1024 * 1024,  # 50MB
        description="Maximum file size in bytes"
    )
    allowed_file_types: List[str] = Field(
        default=["pdf", "docx", "txt"],
        description="Allowed file extensions"
    )
    upload_directory: str = Field(
        default="./uploaded_documents",
        description="Directory for uploaded files"
    )
    
    # Database Configuration
    database_url: str = Field(
        default="sqlite:///./healthcare_chat.db",
        description="Database URL for SQLAlchemy"
    )
    database_echo: bool = Field(
        default=False,
        description="Echo SQL queries for debugging"
    )
    
    # Vector Database Configuration (for ChromaDB)
    chroma_persist_directory: str = Field(
        default="./chroma_db",
        description="ChromaDB persistence directory"
    )
    chroma_collection_name: str = Field(
        default="healthcare_documents",
        description="ChromaDB collection name"
    )
    
    # AI/ML Configuration
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key"
    )
    openai_model: str = Field(
        default="gpt-3.5-turbo",
        description="OpenAI model to use"
    )
    openai_max_tokens: int = Field(
        default=1500,
        description="Maximum tokens for OpenAI responses"
    )
    openai_temperature: float = Field(
        default=0.1,
        description="Temperature for OpenAI responses"
    )
    
    # Embedding Configuration
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence transformer model for embeddings"
    )
    embedding_dimension: int = Field(
        default=384,
        description="Embedding vector dimension"
    )
    
    # Document Processing Configuration
    chunk_size: int = Field(
        default=1000,
        description="Default chunk size for document splitting"
    )
    chunk_overlap: int = Field(
        default=100,
        description="Overlap between chunks"
    )
    max_chunks_per_document: int = Field(
        default=500,
        description="Maximum chunks per document"
    )
    
    # Chat Configuration
    max_message_length: int = Field(
        default=2000,
        description="Maximum length for chat messages"
    )
    max_context_documents: int = Field(
        default=10,
        description="Maximum documents to use as context"
    )
    similarity_threshold: float = Field(
        default=0.3,
        description="Minimum similarity score for relevant chunks"
    )
    max_relevant_chunks: int = Field(
        default=5,
        description="Maximum relevant chunks to include in context"
    )
    
    # Medical Processing Configuration
    medical_disclaimer: str = Field(
        default=(
            "⚠️ **Medical Disclaimer**: This information is for educational purposes only "
            "and should not replace professional medical advice. Always consult with "
            "qualified healthcare providers for medical decisions."
        ),
        description="Medical disclaimer text"
    )
    enable_medical_entity_extraction: bool = Field(
        default=True,
        description="Enable medical entity extraction"
    )
    use_spacy_medical_models: bool = Field(
        default=True,
        description="Use spaCy medical models for enhanced NLP"
    )
    spacy_model: str = Field(
        default="en_core_web_sm",
        description="spaCy model to use for medical NLP"
    )
    
    # Logging Configuration
    log_level: str = Field(default="INFO", description="Logging level")
    log_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format"
    )
    
    # Performance Configuration
    enable_caching: bool = Field(default=True, description="Enable response caching")
    cache_ttl: int = Field(default=3600, description="Cache TTL in seconds")
    max_concurrent_requests: int = Field(
        default=10,
        description="Maximum concurrent requests"
    )
    request_timeout: float = Field(
        default=30.0,
        description="Request timeout in seconds"
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()


# Environment-specific configurations
def get_database_url() -> str:
    """Get database URL based on environment"""
    if settings.environment == "production":
        return os.getenv("DATABASE_URL", "sqlite:///./healthcare_chat_prod.db")
    else:
        return "sqlite:///./healthcare_chat_dev.db"


def get_log_level() -> str:
    """Get appropriate log level for environment"""
    if settings.environment == "production":
        return "WARNING"
    return settings.log_level


def is_development() -> bool:
    """Check if running in development mode"""
    return settings.environment == "development"


def is_production() -> bool:
    """Check if running in production mode"""
    return settings.environment == "production"


def get_cors_settings() -> dict:
    """Get CORS settings based on environment"""
    if is_production():
        return {
            "allow_origins": settings.allowed_origins,
            "allow_credentials": True,
            "allow_methods": ["GET", "POST", "PUT", "DELETE"],
            "allow_headers": ["*"],
        }
    else:
        return {
            "allow_origins": ["*"],
            "allow_credentials": True,
            "allow_methods": ["*"],
            "allow_headers": ["*"],
        }