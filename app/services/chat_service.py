"""
Chat service for Healthcare Chat API

Implements the RAG pipeline: embedding, similarity search, context retrieval, and LLM response generation.
"""
import logging
import time
from typing import List, Dict, Any, Optional
import numpy as np

from ..config import settings
from .embedding_service import embedding_service
from .vector_db_service import vector_db_service


logger = logging.getLogger(__name__)


class ChatService:
    """
    Chat service implementing RAG pipeline for healthcare documents
    """
    
    def __init__(self):
        self.llm_backend = None
        self._initialize_llm()
    
    def _initialize_llm(self):
        """Initialize LLM backend"""
        try:
            # Try OpenAI first
            if settings.openai_api_key:
                import openai
                self.llm_client = openai
                self.llm_backend = "openai"
                logger.info("✅ OpenAI LLM initialized")
            else:
                # Fallback to mock responses
                self.llm_backend = "mock"
                logger.info("📝 Using mock LLM responses (no API key configured)")
        except ImportError:
            self.llm_backend = "mock"
            logger.warning("OpenAI library not installed, using mock responses")
    
    def rag_pipeline(self, query: str, document_ids: Optional[List[str]] = None, 
                    top_k: Optional[int] = None) -> Dict[str, Any]:
        """
        Complete RAG pipeline implementation
        """
        start_time = time.time()
        
        try:
            if top_k is None:
                top_k = settings.max_relevant_chunks
            
            # Step 1: Generate query embedding
            logger.info(f"Generating embedding for query: {query[:50]}...")
            query_embedding = embedding_service.embed_text([query])[0]
            
            # Step 2: Similarity search in vector database
            logger.info(f"Performing similarity search (top_k={top_k})")
            search_results = vector_db_service.similarity_search(
                query_embedding, 
                top_k=top_k,
                document_ids=document_ids
            )
            
            if not search_results:
                logger.warning("No relevant documents found")
                return self._generate_no_context_response(query, start_time)
            
            # Step 3: Filter by similarity threshold
            filtered_results = [
                result for result in search_results 
                if result.get('score', 0) >= settings.similarity_threshold
            ]
            
            if not filtered_results:
                logger.warning(f"No results above similarity threshold ({settings.similarity_threshold})")
                return self._generate_no_context_response(query, start_time)
            
            # Step 4: Prepare context from relevant chunks
            context = self._prepare_context(filtered_results)
            
            # Step 5: Generate response using LLM
            response = self._generate_llm_response(query, context)
            
            # Step 6: Calculate confidence score
            confidence_score = self._calculate_confidence(filtered_results, query)
            
            processing_time = time.time() - start_time
            
            return {
                "response": response,
                "sources": self._format_sources(filtered_results),
                "confidence_score": confidence_score,
                "processing_time": processing_time,
                "context_chunks_used": len(filtered_results),
                "similarity_scores": [r.get('score', 0) for r in filtered_results]
            }
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"RAG pipeline error: {e}")
            
            return {
                "response": f"I apologize, but I encountered an error processing your question. Please try again or contact support.\n\n{settings.medical_disclaimer}",
                "sources": [],
                "confidence_score": 0.0,
                "processing_time": processing_time,
                "error": str(e)
            }
    
    def _prepare_context(self, search_results: List[Dict[str, Any]]) -> str:
        """Prepare context string from search results"""
        context_parts = []
        
        for i, result in enumerate(search_results):
            text = result.get('text', '')
            metadata = result.get('metadata', {})
            score = result.get('score', 0)
            
            # Add source information
            doc_type = metadata.get('document_type', 'document')
            section_type = metadata.get('section_type', 'general')
            
            context_part = f"[Source {i+1} - {doc_type}/{section_type} (relevance: {score:.2f})]:\n{text}\n"
            context_parts.append(context_part)
        
        return "\n---\n".join(context_parts)
    
    def _generate_llm_response(self, query: str, context: str) -> str:
        """Generate response using LLM"""
        try:
            if self.llm_backend == "openai":
                return self._generate_openai_response(query, context)
            else:
                return self._generate_mock_response(query, context)
                
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            return f"I encountered an error generating a response. Please try again.\n\n{settings.medical_disclaimer}"
    
    def _generate_openai_response(self, query: str, context: str) -> str:
        """Generate response using OpenAI"""
        try:
            system_prompt = """You are a knowledgeable healthcare assistant that helps users understand their medical documents. 

IMPORTANT GUIDELINES:
1. Base your answers ONLY on the provided context from the user's documents
2. Always include a medical disclaimer
3. Be clear about limitations - you cannot provide medical advice
4. If the context doesn't contain relevant information, say so clearly
5. Use simple, patient-friendly language
6. Highlight important medical terms when appropriate

Remember: You are helping users understand their existing medical information, not providing new medical advice."""
            
            user_prompt = f"""Based on the following medical document excerpts, please answer the user's question.

CONTEXT FROM USER'S DOCUMENTS:
{context}

USER'S QUESTION: {query}

Please provide a helpful answer based solely on the information in these documents. Include a medical disclaimer reminding the user to consult healthcare providers."""
            
            response = self.llm_client.chat.completions.create(
                model=settings.openai_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=settings.openai_max_tokens,
                temperature=settings.openai_temperature
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise
    
    def _generate_mock_response(self, query: str, context: str) -> str:
        """Generate mock response for development/testing"""
        query_lower = query.lower()
        
        # Extract key information from context
        context_lower = context.lower()
        
        if any(keyword in query_lower for keyword in ['medication', 'drug', 'prescription']):
            if 'medication' in context_lower or 'prescription' in context_lower:
                response = ("Based on your documents, I can see information about your medications. "
                          "The documents contain details about prescribed medications, dosages, and instructions. "
                          "Please review this information with your healthcare provider to ensure you understand "
                          "your medication regimen properly.")
            else:
                response = ("I don't see specific medication information in the available document excerpts. "
                          "Please check if you have uploaded your prescription or medication list documents.")
        
        elif any(keyword in query_lower for keyword in ['lab', 'test', 'result']):
            if 'lab' in context_lower or 'test' in context_lower:
                response = ("Your documents contain lab test results and values. "
                          "I can see various test results with their values and reference ranges. "
                          "It's important to discuss these results with your healthcare provider "
                          "for proper interpretation in the context of your overall health.")
            else:
                response = ("I don't see lab test results in the available document excerpts. "
                          "Please ensure you've uploaded your lab reports if you have questions about test results.")
        
        elif any(keyword in query_lower for keyword in ['blood pressure', 'bp', 'vital']):
            if 'blood pressure' in context_lower or 'vital' in context_lower:
                response = ("I can see vital signs information in your documents, including blood pressure readings. "
                          "These measurements are important indicators of your cardiovascular health. "
                          "Your healthcare provider can best explain what these values mean for your specific situation.")
            else:
                response = ("I don't see blood pressure or vital signs information in the current document excerpts. "
                          "This information might be in other sections of your medical documents.")
        
        else:
            # Generic response based on available context
            if context.strip():
                response = (f"Based on your medical documents, I can provide information to help you understand "
                          f"the content related to your question about: '{query}'. "
                          f"The documents contain relevant healthcare information that may address your concerns. "
                          f"Please discuss any questions or concerns with your healthcare provider.")
            else:
                response = (f"I don't have enough relevant information in your uploaded documents "
                          f"to fully answer your question about: '{query}'. "
                          f"You may want to upload additional documents or consult with your healthcare provider.")
        
        # Add medical disclaimer
        response += f"\n\n{settings.medical_disclaimer}"
        
        return response
    
    def _generate_no_context_response(self, query: str, start_time: float) -> Dict[str, Any]:
        """Generate response when no relevant context is found"""
        processing_time = time.time() - start_time
        
        response = (f"I don't have relevant information in your uploaded documents to answer your question about: '{query}'. "
                   f"This could be because:\n\n"
                   f"• The information isn't in the uploaded documents\n"
                   f"• The documents haven't been processed yet\n"
                   f"• The question requires information from different types of medical documents\n\n"
                   f"Please consider uploading additional relevant documents or consulting with your healthcare provider.\n\n"
                   f"{settings.medical_disclaimer}")
        
        return {
            "response": response,
            "sources": [],
            "confidence_score": 0.0,
            "processing_time": processing_time,
            "context_chunks_used": 0
        }
    
    def _calculate_confidence(self, search_results: List[Dict[str, Any]], query: str) -> float:
        """Calculate confidence score based on search results"""
        if not search_results:
            return 0.0
        
        # Base confidence on similarity scores
        scores = [result.get('score', 0) for result in search_results]
        avg_similarity = sum(scores) / len(scores)
        
        # Boost confidence if multiple high-quality results
        high_quality_results = len([s for s in scores if s > 0.8])
        quality_boost = min(high_quality_results * 0.1, 0.3)
        
        # Reduce confidence if query is very general
        query_words = len(query.split())
        if query_words < 3:
            generality_penalty = 0.2
        else:
            generality_penalty = 0.0
        
        confidence = avg_similarity + quality_boost - generality_penalty
        return max(0.0, min(1.0, confidence))
    
    def _format_sources(self, search_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Format sources for response"""
        sources = []
        
        for result in search_results:
            metadata = result.get('metadata', {})
            
            source = {
                "chunk_id": result.get('chunk_id', ''),
                "document_id": metadata.get('document_id', ''),
                "relevance_score": result.get('score', 0),
                "text_preview": result.get('text', '')[:200] + "..." if len(result.get('text', '')) > 200 else result.get('text', ''),
                "section_type": metadata.get('section_type', 'general'),
                "document_type": metadata.get('document_type', 'unknown')
            }
            sources.append(source)
        
        return sources


# Legacy function for backwards compatibility
def rag_pipeline(query: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Legacy RAG pipeline function - redirects to new implementation"""
    # Convert old format chunks to document IDs if possible
    document_ids = None
    if chunks and isinstance(chunks[0], dict) and 'document_id' in chunks[0]:
        document_ids = list(set(chunk['document_id'] for chunk in chunks))
    
    chat_service = ChatService()
    return chat_service.rag_pipeline(query, document_ids)


# Global chat service instance
chat_service = ChatService()
