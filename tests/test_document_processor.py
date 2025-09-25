"""
Unit tests for DocumentProcessor
"""
import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.services.document_processor import document_processor

@pytest.mark.asyncio
async def test_txt_extraction_and_entities():
    # Use a sample TXT file
    file_path = "healthcare-chat-api/sample_documents/lab_report_john_doe.txt"
    text = document_processor.extract_text_from_txt(file_path)
    assert "Patient: John Doe" in text
    cleaned = document_processor.clean_text(text)
    assert "glucose" in cleaned.lower()
    entities = document_processor.extract_medical_entities(cleaned)
    assert "lab_test" in entities
    assert any("glucose" in e.entity_value.lower() for e in entities["lab_test"])

@pytest.mark.asyncio
async def test_document_chunking():
    file_path = "healthcare-chat-api/sample_documents/prescription_jane_smith.txt"
    text = document_processor.extract_text_from_txt(file_path)
    cleaned = document_processor.clean_text(text)
    chunks = document_processor.intelligent_chunk_text(cleaned, "test_doc_id")
    assert len(chunks) > 0
    assert all(hasattr(chunk, "text") for chunk in chunks)
