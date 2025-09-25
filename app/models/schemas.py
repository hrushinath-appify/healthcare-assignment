"""
Pydantic models for the Healthcare Chat API

This module defines all the data models used for request/response validation,
including document management and chat functionality.
"""

from datetime import datetime
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, ConfigDict
from fastapi import UploadFile


class DocumentUpload(BaseModel):
    """Model for document upload request"""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    file: UploadFile = Field(..., description="The file to upload")
    description: Optional[str] = Field(None, description="Optional description of the document")
    document_type: Optional[str] = Field(
        None, 
        description="Type of healthcare document (lab_report, prescription, discharge_summary, etc.)"
    )
    patient_id: Optional[str] = Field(None, description="Optional patient identifier")


class DocumentResponse(BaseModel):
    """Model for document response"""
    id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    file_type: str = Field(..., description="File extension/type")
    file_size: int = Field(..., description="File size in bytes")
    upload_timestamp: datetime = Field(..., description="When the document was uploaded")
    processing_status: str = Field(..., description="Processing status (pending, completed, failed)")
    extracted_text_length: int = Field(..., description="Length of extracted text in characters")
    document_type: Optional[str] = Field(None, description="Type of healthcare document")
    patient_id: Optional[str] = Field(None, description="Patient identifier if provided")
    chunk_count: Optional[int] = Field(None, description="Number of chunks created from document")
    medical_entities: Optional[Dict[str, List[str]]] = Field(
        None, 
        description="Extracted medical entities (medications, diagnoses, etc.)"
    )


class ChatMessage(BaseModel):
    """Model for chat message request"""
    session_id: str = Field(..., description="Chat session identifier", min_length=1)
    message: str = Field(..., description="User's message/query", min_length=1, max_length=2000)
    context_documents: Optional[List[str]] = Field(
        None, 
        description="Optional list of document IDs to use as context"
    )
    include_medical_disclaimer: bool = Field(
        True, 
        description="Whether to include medical disclaimer in response"
    )
    response_language: str = Field("en", description="Language for response (default: en)")


class SourceDocument(BaseModel):
    """Model for source document information in chat responses"""
    document_id: str = Field(..., description="Document identifier")
    filename: str = Field(..., description="Document filename")
    relevance_score: float = Field(..., description="Relevance score (0-1)", ge=0.0, le=1.0)
    chunk_text: str = Field(..., description="Relevant text chunk", max_length=1000)
    page_number: Optional[int] = Field(None, description="Page number if applicable")
    document_type: Optional[str] = Field(None, description="Type of healthcare document")


class ChatResponse(BaseModel):
    """Model for chat response"""
    response: str = Field(..., description="AI-generated response")
    sources: List[SourceDocument] = Field(
        [], 
        description="Source documents used for generating response"
    )
    confidence_score: float = Field(
        ..., 
        description="Confidence score for the response (0-1)", 
        ge=0.0, 
        le=1.0
    )
    processing_time: float = Field(..., description="Processing time in seconds", ge=0.0)
    session_id: str = Field(..., description="Chat session identifier")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")
    medical_entities_found: Optional[Dict[str, List[str]]] = Field(
        None, 
        description="Medical entities found in the query or response"
    )
    has_medical_disclaimer: bool = Field(
        True, 
        description="Whether response includes medical disclaimer"
    )


class ChatHistoryItem(BaseModel):
    """Model for individual chat history item"""
    message_id: str = Field(..., description="Unique message identifier")
    timestamp: datetime = Field(..., description="Message timestamp")
    user_message: str = Field(..., description="User's original message")
    ai_response: str = Field(..., description="AI's response")
    sources_used: List[str] = Field([], description="Document IDs used as sources")
    confidence_score: float = Field(..., description="Response confidence score")


class ChatHistory(BaseModel):
    """Model for chat session history"""
    session_id: str = Field(..., description="Chat session identifier")
    created_at: datetime = Field(..., description="Session creation timestamp")
    last_activity: datetime = Field(..., description="Last activity timestamp")
    message_count: int = Field(..., description="Total number of messages in session")
    messages: List[ChatHistoryItem] = Field([], description="List of chat messages")


class MedicalEntity(BaseModel):
    """Model for extracted medical entities"""
    entity_type: str = Field(..., description="Type of medical entity")
    entity_value: str = Field(..., description="The extracted entity text")
    confidence: float = Field(..., description="Extraction confidence score", ge=0.0, le=1.0)
    start_position: Optional[int] = Field(None, description="Start character position in text")
    end_position: Optional[int] = Field(None, description="End character position in text")
    normalized_value: Optional[str] = Field(None, description="Normalized/standardized value")


class DocumentChunk(BaseModel):
    """Model for document text chunks"""
    chunk_id: str = Field(..., description="Unique chunk identifier")
    document_id: str = Field(..., description="Parent document identifier")
    chunk_index: int = Field(..., description="Index of chunk within document")
    text: str = Field(..., description="Chunk text content")
    start_char: int = Field(..., description="Start character position in original document")
    end_char: int = Field(..., description="End character position in original document")
    page_number: Optional[int] = Field(None, description="Page number if applicable")
    section_type: Optional[str] = Field(None, description="Section type (header, paragraph, etc.)")
    medical_entities: List[MedicalEntity] = Field([], description="Medical entities in this chunk")
    embedding_vector: Optional[List[float]] = Field(None, description="Vector embedding for similarity search")


class HealthStatus(BaseModel):
    """Model for API health check response"""
    status: Literal["healthy", "degraded", "unhealthy"] = Field(..., description="Overall health status")
    version: str = Field(..., description="API version")
    timestamp: datetime = Field(default_factory=datetime.now, description="Health check timestamp")
    components: Dict[str, str] = Field(
        ..., 
        description="Status of individual components (database, embedding_service, etc.)"
    )
    uptime_seconds: float = Field(..., description="API uptime in seconds")


class ApiStatus(BaseModel):
    """Model for detailed API status response"""
    service_name: str = Field(..., description="Service name")
    version: str = Field(..., description="API version")
    environment: str = Field(..., description="Environment (development, production)")
    health: HealthStatus = Field(..., description="Health status details")
    statistics: Dict[str, Any] = Field(
        {}, 
        description="Usage statistics (documents processed, queries handled, etc.)"
    )
    configuration: Dict[str, Any] = Field(
        {}, 
        description="Non-sensitive configuration information"
    )


class ErrorResponse(BaseModel):
    """Model for API error responses"""
    error: str = Field(..., description="Error type or code")
    message: str = Field(..., description="Human-readable error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: datetime = Field(default_factory=datetime.now, description="Error timestamp")
    request_id: Optional[str] = Field(None, description="Request identifier for tracking")


class DocumentProcessingResult(BaseModel):
    """Model for document processing results"""
    document_id: str = Field(..., description="Document identifier")
    processing_status: Literal["pending", "processing", "completed", "failed"] = Field(
        ..., 
        description="Current processing status"
    )
    extracted_text: Optional[str] = Field(None, description="Extracted text content")
    chunk_count: int = Field(0, description="Number of chunks created")
    medical_entities: Dict[str, List[MedicalEntity]] = Field(
        {}, 
        description="Extracted medical entities by category"
    )
    processing_time: Optional[float] = Field(None, description="Processing time in seconds")
    error_message: Optional[str] = Field(None, description="Error message if processing failed")
    metadata: Dict[str, Any] = Field({}, description="Additional processing metadata")


# Medical terminology constants
MEDICAL_ENTITY_TYPES = [
    "medication", "dosage", "diagnosis", "procedure", 
    "lab_test", "lab_value", "vital_sign", "body_part",
    "medical_condition", "symptom", "treatment", "healthcare_provider"
]

DOCUMENT_TYPES = [
    "lab_report", "prescription", "discharge_summary", 
    "clinical_note", "radiology_report", "pathology_report",
    "consultation_note", "progress_note", "surgical_report"
]

PROCESSING_STATUSES = ["pending", "processing", "completed", "failed"]