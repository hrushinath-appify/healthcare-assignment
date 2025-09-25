"""
Document processing service for Healthcare Chat API

This module handles document upload, text extraction, chunking, and medical terminology processing.
"""

import os
import uuid
import re
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import numpy as np

import PyPDF2
from docx import Document
import aiofiles

from ..config import settings
from ..models.schemas import (
    DocumentResponse, 
    DocumentProcessingResult, 
    DocumentChunk, 
    MedicalEntity,
    DOCUMENT_TYPES
)
from .embedding_service import embedding_service
from .vector_db_service import vector_db_service
from .enhanced_medical_nlp import enhanced_medical_nlp


logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles document processing operations"""
    
    def __init__(self):
        self.upload_dir = Path(settings.upload_directory)
        self.upload_dir.mkdir(exist_ok=True)
        
        # Medical terminology patterns for basic entity extraction
        self.medical_patterns = {
            'medication': [
                r'\b(?:aspirin|ibuprofen|acetaminophen|metformin|lisinopril|atorvastatin|omeprazole|amlodipine|metoprolol|losartan)\b',
                r'\b\w+(?:cillin|mycin|oxacin|olol|pril|sartan|statin|zole)\b',
                r'\b\d+\s?mg\b|\b\d+\s?mcg\b|\b\d+\s?units?\b'
            ],
            'vital_sign': [
                r'\bbp:?\s*\d{2,3}/\d{2,3}\b',
                r'\bblood pressure:?\s*\d{2,3}/\d{2,3}\b',
                r'\bpulse:?\s*\d{2,3}\b',
                r'\bheart rate:?\s*\d{2,3}\b',
                r'\btemperature:?\s*\d{2,3}\.?\d*°?[fc]?\b',
                r'\bweight:?\s*\d+\.?\d*\s?(?:lbs?|kg|pounds?)\b',
                r'\bheight:?\s*\d+\'\d+"?|\d+\s?(?:cm|inches?|ft)\b'
            ],
            'lab_test': [
                r'\b(?:glucose|cholesterol|hemoglobin|hematocrit|wbc|rbc|platelet|creatinine|bun|alt|ast)\b',
                r'\b(?:total cholesterol|ldl|hdl|triglycerides|a1c|hemoglobin a1c)\b',
                r'\b(?:sodium|potassium|chloride|co2|calcium|phosphorus)\b'
            ],
            'lab_value': [
                r'\b\d+\.?\d*\s*(?:mg/dl|mmol/l|g/dl|%|units?/l)\b',
                r'\b\d+\.?\d*\s*(?:normal|high|low|elevated|decreased)\b'
            ],
            'diagnosis': [
                r'\b(?:diabetes|hypertension|obesity|copd|asthma|depression|anxiety|arthritis)\b',
                r'\b(?:type 2? diabetes|essential hypertension|major depression)\b',
                r'\b(?:acute|chronic|severe|mild|moderate)\s+\w+\b'
            ],
            'procedure': [
                r'\b(?:colonoscopy|endoscopy|biopsy|surgery|x-ray|ct scan|mri|ultrasound)\b',
                r'\b(?:blood draw|injection|vaccination|immunization)\b'
            ]
        }
    
    async def save_uploaded_file(self, file, document_id: str) -> str:
        """Save uploaded file to disk"""
        try:
            file_extension = Path(file.filename).suffix.lower()
            safe_filename = f"{document_id}{file_extension}"
            file_path = self.upload_dir / safe_filename
            
            async with aiofiles.open(file_path, 'wb') as f:
                content = await file.read()
                await f.write(content)
            
            logger.info(f"File saved: {file_path}")
            return str(file_path)
            
        except Exception as e:
            logger.error(f"Error saving file: {str(e)}")
            raise RuntimeError(f"Failed to save file: {str(e)}")
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF {file_path}: {str(e)}")
            raise RuntimeError(f"Failed to extract text from PDF: {str(e)}")
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = Document(file_path)
            text = ""
            
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Error extracting text from DOCX {file_path}: {str(e)}")
            raise RuntimeError(f"Failed to extract text from DOCX: {str(e)}")
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
                
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin1') as file:
                    return file.read()
            except Exception as e:
                logger.error(f"Error reading TXT file {file_path}: {str(e)}")
                raise RuntimeError(f"Failed to read text file: {str(e)}")
        except Exception as e:
            logger.error(f"Error extracting text from TXT {file_path}: {str(e)}")
            raise RuntimeError(f"Failed to extract text from TXT: {str(e)}")
    
    def extract_text(self, file_path: str, file_type: str) -> str:
        """Extract text from various file types"""
        file_type = file_type.lower().lstrip('.')
        
        if file_type == 'pdf':
            return self.extract_text_from_pdf(file_path)
        elif file_type == 'docx':
            return self.extract_text_from_docx(file_path)
        elif file_type == 'txt':
            return self.extract_text_from_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep medical-relevant punctuation
        text = re.sub(r'[^\w\s\.\,\:\;\-\(\)\[\]\/\%\°]', ' ', text)
        
        # Normalize medical abbreviations
        medical_abbreviations = {
            r'\bbp\b': 'blood pressure',
            r'\bhr\b': 'heart rate',
            r'\btemp\b': 'temperature',
            r'\bwt\b': 'weight',
            r'\bht\b': 'height',
            r'\bdx\b': 'diagnosis',
            r'\btx\b': 'treatment',
            r'\bhx\b': 'history'
        }
        
        for abbrev, full_form in medical_abbreviations.items():
            text = re.sub(abbrev, full_form, text, flags=re.IGNORECASE)
        
        return text.strip()
    
    def extract_medical_entities(self, text: str, document_type: Optional[str] = None) -> Dict[str, List[MedicalEntity]]:
        """Extract medical entities using enhanced NLP service"""
        try:
            # Use enhanced medical NLP service
            return enhanced_medical_nlp.extract_medical_entities(text, document_type)
        except Exception as e:
            logger.error(f"Enhanced NLP extraction failed: {e}, falling back to regex")
            
            # Fallback to basic pattern matching
            entities = {}
            
            for entity_type, patterns in self.medical_patterns.items():
                entity_list = []
                
                for pattern in patterns:
                    matches = re.finditer(pattern, text, re.IGNORECASE)
                    
                    for match in matches:
                        entity = MedicalEntity(
                            entity_type=entity_type,
                            entity_value=match.group().strip(),
                            confidence=0.7,  # Basic pattern matching confidence
                            start_position=match.start(),
                            end_position=match.end(),
                            normalized_value=self.normalize_medical_entity(match.group().strip(), entity_type)
                        )
                        entity_list.append(entity)
                
                if entity_list:
                    entities[entity_type] = entity_list
            
            return entities
    
    def normalize_medical_entity(self, entity_value: str, entity_type: str) -> Optional[str]:
        """Normalize medical entity values"""
        if entity_type == 'medication':
            # Standardize medication names
            return entity_value.lower().strip()
        elif entity_type == 'vital_sign':
            # Standardize vital sign formats
            if 'bp' in entity_value.lower() or 'blood pressure' in entity_value.lower():
                # Extract BP values
                bp_match = re.search(r'(\d{2,3})/(\d{2,3})', entity_value)
                if bp_match:
                    return f"BP: {bp_match.group(1)}/{bp_match.group(2)} mmHg"
            return entity_value.lower().strip()
        elif entity_type == 'lab_value':
            # Standardize lab values with units
            return entity_value.lower().strip()
        
        return entity_value.lower().strip()
    
    def intelligent_chunk_text(self, text: str, document_id: str) -> List[DocumentChunk]:
        """Create intelligent chunks based on document structure"""
        chunks = []
        
        # Split by paragraphs first
        paragraphs = text.split('\n\n')
        
        current_chunk = ""
        current_start = 0
        chunk_index = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # Check if adding this paragraph exceeds chunk size
            if len(current_chunk) + len(paragraph) > settings.chunk_size:
                if current_chunk:
                    # Create chunk from accumulated text
                    chunk = self.create_chunk(
                        document_id, 
                        chunk_index, 
                        current_chunk, 
                        current_start, 
                        current_start + len(current_chunk)
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                
                # Start new chunk
                current_chunk = paragraph
                current_start = text.find(paragraph)
            else:
                # Add to current chunk
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
                    current_start = text.find(paragraph)
        
        # Add final chunk
        if current_chunk:
            chunk = self.create_chunk(
                document_id, 
                chunk_index, 
                current_chunk, 
                current_start, 
                current_start + len(current_chunk)
            )
            chunks.append(chunk)
        
        return chunks
    
    def create_chunk(self, document_id: str, chunk_index: int, text: str, start_char: int, end_char: int) -> DocumentChunk:
        """Create a DocumentChunk object"""
        chunk_id = f"{document_id}_chunk_{chunk_index}"
        
        # Extract medical entities from chunk
        medical_entities_dict = self.extract_medical_entities(text)
        medical_entities = []
        
        for entity_type, entities in medical_entities_dict.items():
            medical_entities.extend(entities)
        
        # Determine section type based on content
        section_type = self.determine_section_type(text)
        
        return DocumentChunk(
            chunk_id=chunk_id,
            document_id=document_id,
            chunk_index=chunk_index,
            text=text,
            start_char=start_char,
            end_char=end_char,
            page_number=None,  # Could be extracted from PDF metadata
            section_type=section_type,
            medical_entities=medical_entities,
            embedding_vector=None  # Will be set later when embeddings are generated
        )
    
    def determine_section_type(self, text: str) -> Optional[str]:
        """Determine the section type based on content patterns"""
        text_lower = text.lower()
        
        if any(keyword in text_lower for keyword in ['lab results', 'laboratory', 'test results']):
            return 'lab_results'
        elif any(keyword in text_lower for keyword in ['vital signs', 'vitals', 'blood pressure']):
            return 'vital_signs'
        elif any(keyword in text_lower for keyword in ['medication', 'prescription', 'drug']):
            return 'medications'
        elif any(keyword in text_lower for keyword in ['diagnosis', 'assessment', 'impression']):
            return 'diagnosis'
        elif any(keyword in text_lower for keyword in ['procedure', 'surgery', 'operation']):
            return 'procedures'
        elif any(keyword in text_lower for keyword in ['history', 'background', 'past medical']):
            return 'history'
        else:
            return 'general'
    
    def classify_document_type(self, text: str, filename: str) -> Optional[str]:
        """Classify document type based on content and filename"""
        text_lower = text.lower()
        filename_lower = filename.lower()
        
        # Check filename patterns
        for doc_type in DOCUMENT_TYPES:
            if doc_type.replace('_', '') in filename_lower:
                return doc_type
        
        # Check content patterns
        if any(keyword in text_lower for keyword in ['lab results', 'laboratory report', 'pathology']):
            return 'lab_report'
        elif any(keyword in text_lower for keyword in ['prescription', 'medication list', 'rx']):
            return 'prescription'
        elif any(keyword in text_lower for keyword in ['discharge summary', 'discharge instructions']):
            return 'discharge_summary'
        elif any(keyword in text_lower for keyword in ['radiology', 'x-ray', 'ct scan', 'mri']):
            return 'radiology_report'
        elif any(keyword in text_lower for keyword in ['consultation', 'clinic note']):
            return 'consultation_note'
        elif any(keyword in text_lower for keyword in ['progress note', 'follow-up']):
            return 'progress_note'
        elif any(keyword in text_lower for keyword in ['surgical', 'operation', 'procedure']):
            return 'surgical_report'
        else:
            return 'clinical_note'
    
    async def process_document(self, file, filename: str, description: Optional[str] = None) -> DocumentProcessingResult:
        """Process uploaded document completely"""
        start_time = datetime.now()
        document_id = str(uuid.uuid4())
        
        try:
            # Save file
            file_path = await self.save_uploaded_file(file, document_id)
            file_type = Path(filename).suffix.lower().lstrip('.')
            
            # Extract text
            extracted_text = self.extract_text(file_path, file_type)
            
            # Clean text
            cleaned_text = self.clean_text(extracted_text)
            
            # Create chunks
            chunks = self.intelligent_chunk_text(cleaned_text, document_id)
            
            # Classify document type first
            document_type = self.classify_document_type(cleaned_text, filename)
            
            # Extract medical entities from full text
            medical_entities_dict = self.extract_medical_entities(cleaned_text, document_type)
            

            
            # Generate embeddings for chunks and store in vector database
            embedding_success = False
            try:
                if chunks:
                    # Extract text from chunks for embedding
                    chunk_texts = [chunk.text for chunk in chunks]
                    
                    # Generate embeddings
                    logger.info(f"Generating embeddings for {len(chunk_texts)} chunks")
                    embeddings = embedding_service.embed_text(chunk_texts)
                    
                    # Convert to list of individual embeddings if needed
                    if isinstance(embeddings, np.ndarray) and embeddings.ndim == 2:
                        embedding_list: List[np.ndarray] = [embeddings[i] for i in range(embeddings.shape[0])]
                    elif isinstance(embeddings, list):
                        embedding_list = embeddings
                    else:
                        # Single embedding, wrap in list
                        embedding_list = [embeddings]
                    
                    # Store in vector database
                    embedding_success = vector_db_service.add_document_chunks(chunks, embedding_list)
                    
                    if embedding_success:
                        logger.info(f"Successfully stored {len(chunks)} chunks in vector database")
                    else:
                        logger.warning("Failed to store chunks in vector database")
                        
            except Exception as e:
                logger.error(f"Error processing embeddings for document {document_id}: {e}")
                embedding_success = False
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return DocumentProcessingResult(
                document_id=document_id,
                processing_status="completed",
                extracted_text=cleaned_text,
                chunk_count=len(chunks),
                medical_entities=medical_entities_dict,
                processing_time=processing_time,
                error_message=None,
                metadata={
                    'file_path': file_path,
                    'file_type': file_type,
                    'document_type': document_type,
                    'original_filename': filename,
                    'description': description,
                    'chunks': [chunk.dict() for chunk in chunks],
                    'embedding_success': embedding_success,
                    'vector_db_backend': vector_db_service.backend
                }
            )
            
        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds()
            logger.error(f"Document processing failed for {filename}: {str(e)}")
            
            return DocumentProcessingResult(
                document_id=document_id,
                processing_status="failed",
                extracted_text=None,
                chunk_count=0,
                medical_entities={},
                processing_time=processing_time,
                error_message=str(e),
                metadata={
                    'original_filename': filename,
                    'description': description
                }
            )
    
    def validate_file(self, file) -> Tuple[bool, Optional[str]]:
        """Validate uploaded file"""
        # Check file type
        if not file.filename:
            return False, "No filename provided"
        
        file_extension = Path(file.filename).suffix.lower().lstrip('.')
        if file_extension not in settings.allowed_file_types:
            return False, f"File type '{file_extension}' not allowed. Supported types: {settings.allowed_file_types}"
        
        # Check file size (this would be handled by FastAPI's file size limits in practice)
        # For now, we'll assume file size is validated at the API level
        
        return True, None
    
    async def cleanup_document(self, document_id: str, file_path: Optional[str] = None):
        """Clean up document files and vector database entries"""
        try:
            # Clean up vector database entries
            vector_cleanup_success = vector_db_service.delete_document(document_id)
            if vector_cleanup_success:
                logger.info(f"Cleaned up vector database entries for document: {document_id}")
            else:
                logger.warning(f"Failed to clean up vector database entries for document: {document_id}")
            
            # Clean up physical file
            if file_path and os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"Cleaned up file: {file_path}")
        except Exception as e:
            logger.error(f"Error cleaning up document {document_id}: {str(e)}")
    
    def get_vector_db_stats(self) -> Dict[str, Any]:
        """Get vector database statistics"""
        try:
            return vector_db_service.get_collection_stats()
        except Exception as e:
            logger.error(f"Error getting vector database stats: {e}")
            return {"error": str(e)}


# Global document processor instance
document_processor = DocumentProcessor()