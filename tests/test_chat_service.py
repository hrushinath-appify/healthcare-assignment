"""
Unit tests for ChatService RAG pipeline
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from unittest.mock import patch
from app.services.chat_service import rag_pipeline

def test_rag_pipeline_mock():
    query = "What medications was the patient prescribed?"
    chunks = [
        {"text": "Patient was prescribed Lisinopril 10mg once daily."},
        {"text": "Patient was prescribed Metformin 500mg twice daily."},
        {"text": "Patient was prescribed Aspirin 81mg once daily."}
    ]
    with patch("app.services.embedding_service.EmbeddingService.embed_text", return_value=[[1,0,0],[0,1,0],[0,0,1]]):
        with patch("app.services.embedding_service.EmbeddingService.similarity_search", return_value=[0,1,2]):
            result = rag_pipeline(query, chunks)
    assert "Lisinopril" in result["response"] or "Metformin" in result["response"] or "Aspirin" in result["response"]
    assert result["confidence_score"] > 0.5
    assert isinstance(result["sources"], list)
