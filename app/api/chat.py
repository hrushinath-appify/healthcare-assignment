"""
Chat API endpoints

This module provides REST endpoints for chat functionality with healthcare documents.
"""

import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional

from fastapi import APIRouter, HTTPException, BackgroundTasks

from ..models.schemas import (
    ChatMessage,
    ChatResponse,
    ChatHistory,
    ChatHistoryItem,
    SourceDocument,
    ErrorResponse
)
from ..config import settings
from ..services.chat_service import chat_service


router = APIRouter()

# In-memory storage for chat sessions (in production, use proper database)
chat_sessions: Dict[str, Dict] = {}
chat_history: Dict[str, List[Dict]] = {}


def generate_chat_response(message: str, session_id: str, context_documents: Optional[List[str]] = None, 
                          include_medical_disclaimer: bool = True) -> ChatResponse:
    """
    Generate chat response using the real RAG pipeline
    """
    try:
        # Use the chat service to generate response
        rag_result = chat_service.rag_pipeline(
            query=message,
            document_ids=context_documents,
            top_k=settings.max_relevant_chunks
        )
        
        # Format sources for response
        sources = []
        for source_data in rag_result.get('sources', []):
            source = SourceDocument(
                document_id=source_data.get('document_id', ''),
                filename=f"Document {source_data.get('document_id', '')[:8]}...",
                relevance_score=source_data.get('relevance_score', 0.0),
                chunk_text=source_data.get('text_preview', ''),
                document_type=source_data.get('document_type', 'unknown')
            )
            sources.append(source)
        
        # Extract medical entities from the query (simple keyword matching)
        medical_entities_found = {}
        message_lower = message.lower()
        
        if any(keyword in message_lower for keyword in ['medication', 'drug', 'prescription', 'pill', 'tablet']):
            medical_entities_found['medications'] = ['medication inquiry']
        
        if any(keyword in message_lower for keyword in ['diagnosis', 'condition', 'disease', 'syndrome']):
            medical_entities_found['diagnoses'] = ['diagnostic inquiry']
        
        if any(keyword in message_lower for keyword in ['lab', 'test', 'result', 'blood', 'urine']):
            medical_entities_found['lab_tests'] = ['laboratory inquiry']
        
        return ChatResponse(
            response=rag_result.get('response', ''),
            sources=sources,
            confidence_score=rag_result.get('confidence_score', 0.0),
            processing_time=rag_result.get('processing_time', 0.0),
            session_id=session_id,
            timestamp=datetime.now(),
            medical_entities_found=medical_entities_found,
            has_medical_disclaimer=include_medical_disclaimer and settings.medical_disclaimer in rag_result.get('response', '')
        )
        
    except Exception as e:
        # Fallback response on error
        return ChatResponse(
            response=f"I apologize, but I encountered an error processing your question. Please try again.\n\n{settings.medical_disclaimer}",
            sources=[],
            confidence_score=0.0,
            processing_time=0.0,
            session_id=session_id,
            timestamp=datetime.now(),
            medical_entities_found={},
            has_medical_disclaimer=True
        )


@router.post("/chat/message", response_model=ChatResponse)
async def send_message(message_data: ChatMessage):
    """
    Send a message to the healthcare chat assistant.
    
    The assistant will analyze your message and provide relevant information
    from your uploaded healthcare documents.
    
    **Medical Disclaimer**: This service is for educational purposes only
    and should not replace professional medical advice.
    """
    try:
        session_id = message_data.session_id
        
        # Initialize session if it doesn't exist
        if session_id not in chat_sessions:
            chat_sessions[session_id] = {
                "created_at": datetime.now(),
                "last_activity": datetime.now(),
                "message_count": 0
            }
            chat_history[session_id] = []
        
        # Update session
        chat_sessions[session_id]["last_activity"] = datetime.now()
        chat_sessions[session_id]["message_count"] += 1
        
        # Validate context documents if provided
        if message_data.context_documents:
            from .documents import documents_store
            
            invalid_docs = [
                doc_id for doc_id in message_data.context_documents 
                if doc_id not in documents_store
            ]
            
            if invalid_docs:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Invalid document IDs: {invalid_docs}"
                )
        
        # Generate response using real RAG pipeline
        response = generate_chat_response(
            message_data.message, 
            session_id, 
            message_data.context_documents,
            message_data.include_medical_disclaimer
        )
        
        # Store chat history
        message_id = str(uuid.uuid4())
        history_item = {
            "message_id": message_id,
            "timestamp": response.timestamp,
            "user_message": message_data.message,
            "ai_response": response.response,
            "sources_used": [source.document_id for source in response.sources],
            "confidence_score": response.confidence_score
        }
        
        chat_history[session_id].append(history_item)
        
        # Update statistics
        from ..main import app_stats
        app_stats["queries_handled"] += 1
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")


@router.get("/chat/history/{session_id}", response_model=ChatHistory)
async def get_chat_history(session_id: str):
    """
    Get the chat history for a specific session.
    
    Returns all messages and responses from the conversation session.
    """
    if session_id not in chat_sessions:
        raise HTTPException(status_code=404, detail="Chat session not found")
    
    try:
        session_data = chat_sessions[session_id]
        messages = chat_history.get(session_id, [])
        
        # Convert to ChatHistoryItem objects
        history_items = [
            ChatHistoryItem(**item) for item in messages
        ]
        
        return ChatHistory(
            session_id=session_id,
            created_at=session_data["created_at"],
            last_activity=session_data["last_activity"],
            message_count=session_data["message_count"],
            messages=history_items
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve chat history: {str(e)}")


@router.delete("/chat/history/{session_id}")
async def clear_chat_history(session_id: str):
    """
    Clear the chat history for a specific session.
    
    This will delete all messages and responses from the conversation session.
    """
    if session_id not in chat_sessions:
        raise HTTPException(status_code=404, detail="Chat session not found")
    
    try:
        # Clear history but keep session metadata
        chat_history[session_id] = []
        chat_sessions[session_id]["message_count"] = 0
        chat_sessions[session_id]["last_activity"] = datetime.now()
        
        return {
            "message": "Chat history cleared successfully",
            "session_id": session_id
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear chat history: {str(e)}")


@router.get("/chat/sessions/")
async def list_chat_sessions():
    """
    List all chat sessions.
    
    Returns metadata for all existing chat sessions.
    """
    try:
        sessions = []
        for session_id, session_data in chat_sessions.items():
            sessions.append({
                "session_id": session_id,
                "created_at": session_data["created_at"],
                "last_activity": session_data["last_activity"],
                "message_count": session_data["message_count"]
            })
        
        return {
            "total_sessions": len(sessions),
            "sessions": sessions
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list chat sessions: {str(e)}")


@router.post("/chat/sessions/new")
async def create_chat_session():
    """
    Create a new chat session.
    
    Returns a new session ID that can be used for sending messages.
    """
    try:
        session_id = str(uuid.uuid4())
        
        chat_sessions[session_id] = {
            "created_at": datetime.now(),
            "last_activity": datetime.now(),
            "message_count": 0
        }
        
        chat_history[session_id] = []
        
        return {
            "session_id": session_id,
            "message": "New chat session created successfully"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create chat session: {str(e)}")


@router.get("/chat/suggestions/{session_id}")
async def get_chat_suggestions(session_id: str):
    """
    Get suggested questions based on available documents.
    
    Returns a list of suggested questions that the user might want to ask
    based on the content of their uploaded documents.
    """
    try:
        # Get available documents
        from .documents import documents_store
        
        if not documents_store:
            return {
                "suggestions": [
                    "Please upload some healthcare documents first to get personalized suggestions.",
                    "What types of documents can I upload?",
                    "How does the medical entity extraction work?"
                ]
            }
        
        # Generate suggestions based on available documents
        suggestions = []
        
        # Check for different document types
        doc_types = set()
        has_lab_data = False
        has_medications = False
        
        for doc_data in documents_store.values():
            doc_type = doc_data.get('document_type')
            if doc_type:
                doc_types.add(doc_type)
            
            entities = doc_data.get('medical_entities', {})
            if 'lab_test' in entities or 'lab_value' in entities:
                has_lab_data = True
            if 'medication' in entities:
                has_medications = True
        
        # Generate contextual suggestions
        if has_medications:
            suggestions.append("What medications am I currently taking?")
            suggestions.append("Are there any drug interactions I should be aware of?")
        
        if has_lab_data:
            suggestions.append("What do my latest lab results show?")
            suggestions.append("Are my lab values within normal ranges?")
        
        if 'lab_report' in doc_types:
            suggestions.append("Explain my lab report in simple terms")
        
        if 'prescription' in doc_types:
            suggestions.append("What are the side effects of my medications?")
        
        if 'discharge_summary' in doc_types:
            suggestions.append("What are my discharge instructions?")
        
        # Add general suggestions
        suggestions.extend([
            "Summarize my medical condition",
            "What follow-up care do I need?",
            "What are the key points from my documents?"
        ])
        
        return {
            "session_id": session_id,
            "suggestions": suggestions[:8]  # Limit to 8 suggestions
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get suggestions: {str(e)}")