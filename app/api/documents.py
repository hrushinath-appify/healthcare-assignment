"""
Document management API endpoints

This module provides REST endpoints for document upload, retrieval, and management.
"""

import os
from datetime import datetime
from typing import List, Optional
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse

from ..models.schemas import (
    DocumentResponse, 
    DocumentProcessingResult,
    ErrorResponse,
    DOCUMENT_TYPES
)
from ..services.document_processor import document_processor
from ..config import settings
from ..auth.dependencies import AuthRequired
from ..database.database import get_db
from ..database.models import User as DBUser
from sqlalchemy.orm import Session


router = APIRouter()

# In-memory storage for demo (in production, use a proper database)
documents_store: dict = {}


@router.post("/documents/upload", response_model=DocumentResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Healthcare document to upload"),
    description: Optional[str] = Form(None, description="Optional document description"),
    document_type: Optional[str] = Form(None, description="Type of healthcare document"),
    patient_id: Optional[str] = Form(None, description="Optional patient identifier"),
    current_user: AuthRequired = None,
    db: Session = Depends(get_db)
):
    """
    Upload and process a healthcare document.
    
    Supported file types: PDF, DOCX, TXT
    
    The document will be processed to:
    - Extract text content
    - Create intelligent chunks
    - Extract medical entities
    - Generate embeddings (if embedding service is available)
    
    **Medical Disclaimer**: This service is for educational purposes only.
    """
    try:
        # Validate file
        is_valid, error_message = document_processor.validate_file(file)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_message)
        
        # Validate document type if provided
        if document_type and document_type not in DOCUMENT_TYPES:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid document type. Allowed types: {DOCUMENT_TYPES}"
            )
        
        # Validate filename
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="Filename is required"
            )
        
        # Process document
        processing_result = await document_processor.process_document(
            file, 
            file.filename, 
            description
        )
        
        if processing_result.processing_status == "failed":
            raise HTTPException(
                status_code=500, 
                detail=f"Document processing failed: {processing_result.error_message}"
            )
        
        # Get file size first (before reading file content)
        content = await file.read()
        file_size = len(content)
        
        # Create document response
        document_response = DocumentResponse(
            id=processing_result.document_id,
            filename=file.filename,
            file_type=Path(file.filename).suffix.lower().lstrip('.'),
            file_size=file_size,
            upload_timestamp=datetime.now(),
            processing_status=processing_result.processing_status,
            extracted_text_length=len(processing_result.extracted_text or ""),
            document_type=processing_result.metadata.get('document_type'),
            patient_id=patient_id,
            chunk_count=processing_result.chunk_count,
            medical_entities={
                entity_type: [entity.entity_value for entity in entities] 
                for entity_type, entities in processing_result.medical_entities.items()
            } if processing_result.medical_entities else None
        )
        
        # Store document metadata (in production, use proper database)
        documents_store[processing_result.document_id] = {
            **document_response.dict(),
            'processing_result': processing_result.dict()
        }
        
        # Update statistics
        from ..main import app_stats
        app_stats["documents_processed"] += 1
        
        return document_response
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.get("/documents/", response_model=List[DocumentResponse])
async def list_documents(
    skip: int = 0,
    limit: int = 100,
    document_type: Optional[str] = None,
    patient_id: Optional[str] = None
):
    """
    List uploaded documents with optional filtering.
    
    Filter by document type or patient ID to find specific documents.
    """
    try:
        documents = list(documents_store.values())
        
        # Filter by document type
        if document_type:
            documents = [doc for doc in documents if doc.get('document_type') == document_type]
        
        # Filter by patient ID
        if patient_id:
            documents = [doc for doc in documents if doc.get('patient_id') == patient_id]
        
        # Apply pagination
        documents = documents[skip:skip + limit]
        
        # Convert to DocumentResponse objects
        response_documents = []
        for doc in documents:
            response_documents.append(DocumentResponse(**doc))
        
        return response_documents
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {str(e)}")


@router.get("/documents/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: str):
    """
    Get detailed information about a specific document.
    
    Returns document metadata, processing status, and extracted medical entities.
    """
    if document_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        document_data = documents_store[document_id]
        return DocumentResponse(**document_data)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve document: {str(e)}")


@router.get("/documents/{document_id}/text")
async def get_document_text(document_id: str):
    """
    Get the extracted text content of a document.
    
    Returns the full processed text content that was extracted from the document.
    """
    if document_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        document_data = documents_store[document_id]
        processing_result = document_data['processing_result']
        
        return {
            "document_id": document_id,
            "filename": document_data['filename'],
            "extracted_text": processing_result.get('extracted_text', ''),
            "text_length": len(processing_result.get('extracted_text', '')),
            "chunk_count": processing_result.get('chunk_count', 0)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve document text: {str(e)}")


@router.get("/documents/{document_id}/chunks")
async def get_document_chunks(document_id: str):
    """
    Get the text chunks created from a document.
    
    Returns all chunks that were created during document processing,
    including their medical entities and metadata.
    """
    if document_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        document_data = documents_store[document_id]
        processing_result = document_data['processing_result']
        chunks = processing_result.get('metadata', {}).get('chunks', [])
        
        return {
            "document_id": document_id,
            "chunk_count": len(chunks),
            "chunks": chunks
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve document chunks: {str(e)}")


@router.get("/documents/{document_id}/entities")
async def get_document_entities(document_id: str):
    """
    Get medical entities extracted from a document.
    
    Returns all medical entities (medications, diagnoses, lab values, etc.)
    that were automatically extracted from the document.
    """
    if document_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        document_data = documents_store[document_id]
        
        return {
            "document_id": document_id,
            "filename": document_data['filename'],
            "medical_entities": document_data.get('medical_entities', {}),
            "entity_summary": {
                entity_type: len(entities) 
                for entity_type, entities in document_data.get('medical_entities', {}).items()
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve medical entities: {str(e)}")


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str, background_tasks: BackgroundTasks):
    """
    Delete a document and clean up associated files.
    
    This will remove the document from the system and delete any associated files.
    """
    if document_id not in documents_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        document_data = documents_store[document_id]
        
        # Get file path for cleanup
        processing_result = document_data['processing_result']
        file_path = processing_result.get('metadata', {}).get('file_path')
        
        # Remove from store
        del documents_store[document_id]
        
        # Schedule file cleanup in background
        if file_path:
            background_tasks.add_task(
                document_processor.cleanup_document, 
                document_id, 
                file_path
            )
        
        return {"message": "Document deleted successfully", "document_id": document_id}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")


@router.get("/documents/types/", response_model=List[str])
async def list_document_types():
    """
    Get list of supported healthcare document types.
    
    Returns all supported document types for classification.
    """
    return DOCUMENT_TYPES


@router.get("/documents/statistics/")
async def get_document_statistics():
    """
    Get statistics about processed documents.
    
    Returns counts and statistics about all documents in the system.
    """
    try:
        total_documents = len(documents_store)
        
        # Count by document type
        type_counts = {}
        total_chunks = 0
        total_entities = 0
        
        for doc_data in documents_store.values():
            doc_type = doc_data.get('document_type', 'unknown')
            type_counts[doc_type] = type_counts.get(doc_type, 0) + 1
            
            total_chunks += doc_data.get('chunk_count', 0)
            
            # Count entities
            entities = doc_data.get('medical_entities', {})
            for entity_list in entities.values():
                total_entities += len(entity_list)
        
        return {
            "total_documents": total_documents,
            "total_chunks": total_chunks,
            "total_medical_entities": total_entities,
            "documents_by_type": type_counts,
            "average_chunks_per_document": total_chunks / total_documents if total_documents > 0 else 0,
            "average_entities_per_document": total_entities / total_documents if total_documents > 0 else 0
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get statistics: {str(e)}")