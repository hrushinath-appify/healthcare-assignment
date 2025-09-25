"""
Embedding service for Healthcare Chat API

Handles vector embedding generation using multiple backends:
1. Sentence Transformers (preferred)
2. OpenAI Embeddings API
3. Simple TF-IDF as fallback
"""

import logging
import hashlib
from typing import List, Optional, Union
import numpy as np
import re
from collections import Counter
import math

from ..config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Embedding service with multiple backend support
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.backend = None
        self.embedding_dimension = settings.embedding_dimension
        
        # TF-IDF fallback components
        self.vocabulary = {}
        self.idf_scores = {}
        self.doc_count = 0
        
        # Initialize embedding backend
        self._initialize_backend()
    
    def _initialize_backend(self):
        """Initialize the embedding backend"""
        try:
            # Try Sentence Transformers first
            self._initialize_sentence_transformers()
            logger.info("✅ Sentence Transformers initialized successfully")
        except Exception as e:
            logger.warning(f"Sentence Transformers initialization failed: {e}")
            try:
                # Try OpenAI embeddings
                self._initialize_openai()
                logger.info("✅ OpenAI embeddings initialized successfully")
            except Exception as e:
                logger.warning(f"OpenAI embeddings initialization failed: {e}")
                # Fall back to TF-IDF
                self._initialize_tfidf()
                logger.info("✅ TF-IDF fallback initialized")
    
    def _initialize_sentence_transformers(self):
        """Initialize Sentence Transformers"""
        try:
            from sentence_transformers import SentenceTransformer
            
            self.model = SentenceTransformer(self.model_name)
            self.backend = "sentence_transformers"
            
            # Update embedding dimension based on model
            sample_embedding = self.model.encode(["test"], show_progress_bar=False)
            self.embedding_dimension = len(sample_embedding[0])
            
        except ImportError:
            raise Exception("Sentence Transformers not installed")
        except Exception as e:
            raise Exception(f"Sentence Transformers initialization error: {e}")
    
    def _initialize_openai(self):
        """Initialize OpenAI embeddings"""
        try:
            if not settings.openai_api_key:
                raise Exception("OpenAI API key not configured")
            
            import openai
            
            openai.api_key = settings.openai_api_key
            self.backend = "openai"
            self.embedding_dimension = 1536  # text-embedding-ada-002 dimension
            
        except ImportError:
            raise Exception("OpenAI library not installed")
        except Exception as e:
            raise Exception(f"OpenAI initialization error: {e}")
    
    def _initialize_tfidf(self):
        """Initialize TF-IDF fallback"""
        self.backend = "tfidf"
        self.embedding_dimension = 384  # Fixed dimension for TF-IDF
        logger.info("Using TF-IDF embeddings as fallback")
    
    def embed_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for input texts
        """
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            if self.backend == "sentence_transformers":
                return self._embed_sentence_transformers(texts)
            elif self.backend == "openai":
                return self._embed_openai(texts)
            else:
                return self._embed_tfidf(texts)
                
        except Exception as e:
            logger.error(f"Embedding generation error: {e}")
            # Return random embeddings as last resort
            return np.random.rand(len(texts), self.embedding_dimension).astype(np.float32)
    
    def _embed_sentence_transformers(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using Sentence Transformers"""
        try:
            embeddings = self.model.encode(
                texts, 
                show_progress_bar=False, 
                normalize_embeddings=True,
                convert_to_numpy=True
            )
            return embeddings.astype(np.float32)
            
        except Exception as e:
            logger.error(f"Sentence Transformers embedding error: {e}")
            raise
    
    def _embed_openai(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using OpenAI API"""
        try:
            import openai
            
            embeddings = []
            for text in texts:
                # Clean text for OpenAI API
                clean_text = text.replace('\n', ' ').strip()
                if len(clean_text) > 8000:  # OpenAI limit
                    clean_text = clean_text[:8000]
                
                response = openai.embeddings.create(
                    model="text-embedding-ada-002",
                    input=clean_text
                )
                embeddings.append(response.data[0].embedding)
            
            return np.array(embeddings, dtype=np.float32)
            
        except Exception as e:
            logger.error(f"OpenAI embedding error: {e}")
            raise
    
    def _embed_tfidf(self, texts: List[str]) -> np.ndarray:
        """Generate TF-IDF based embeddings"""
        try:
            # Simple TF-IDF implementation
            embeddings = []
            
            for text in texts:
                # Preprocess text
                words = self._preprocess_text(text)
                
                # Calculate TF-IDF vector
                tf_idf_vector = self._calculate_tfidf_vector(words)
                embeddings.append(tf_idf_vector)
            
            return np.array(embeddings, dtype=np.float32)
            
        except Exception as e:
            logger.error(f"TF-IDF embedding error: {e}")
            raise
    
    def _preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for TF-IDF"""
        # Convert to lowercase and extract words
        text = text.lower()
        words = re.findall(r'\b[a-z]+\b', text)
        
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those'
        }
        
        words = [word for word in words if word not in stop_words and len(word) > 2]
        return words
    
    def _calculate_tfidf_vector(self, words: List[str]) -> np.ndarray:
        """Calculate TF-IDF vector for a document"""
        # Build vocabulary if needed
        for word in set(words):
            if word not in self.vocabulary:
                self.vocabulary[word] = len(self.vocabulary)
        
        # Calculate term frequencies
        word_counts = Counter(words)
        total_words = len(words) if words else 1
        
        # Create fixed-size vector
        vector = np.zeros(self.embedding_dimension)
        
        for word, count in word_counts.items():
            if word in self.vocabulary:
                vocab_index = self.vocabulary[word]
                # Use modulo to ensure we stay within fixed dimensions
                vector_index = vocab_index % self.embedding_dimension
                tf = count / total_words
                idf = self.idf_scores.get(word, 1.0)  # Default IDF
                vector[vector_index] += tf * idf  # Use += in case of hash collisions
        
        # Normalize vector
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
            
        return vector
    
    def update_idf_scores(self, documents: List[str]):
        """Update IDF scores based on document corpus"""
        try:
            self.doc_count = len(documents)
            word_doc_counts = {}
            
            # Count document frequencies
            for doc in documents:
                words = set(self._preprocess_text(doc))
                for word in words:
                    word_doc_counts[word] = word_doc_counts.get(word, 0) + 1
            
            # Calculate IDF scores
            for word, doc_freq in word_doc_counts.items():
                self.idf_scores[word] = math.log(self.doc_count / (doc_freq + 1)) + 1
                
            logger.info(f"Updated IDF scores for {len(word_doc_counts)} words")
            
        except Exception as e:
            logger.error(f"Error updating IDF scores: {e}")
    
    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension"""
        return self.embedding_dimension
    
    def get_backend_info(self) -> dict:
        """Get information about the current backend"""
        return {
            "backend": self.backend,
            "model_name": self.model_name if self.backend == "sentence_transformers" else None,
            "embedding_dimension": self.embedding_dimension,
            "vocabulary_size": len(self.vocabulary) if self.backend == "tfidf" else None
        }
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        try:
            # Ensure embeddings are 1D
            if embedding1.ndim > 1:
                embedding1 = embedding1.flatten()
            if embedding2.ndim > 1:
                embedding2 = embedding2.flatten()
            
            # Calculate cosine similarity
            dot_product = np.dot(embedding1, embedding2)
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Similarity calculation error: {e}")
            return 0.0
    
    def batch_similarity_search(self, query_embedding: np.ndarray, 
                              embeddings: List[np.ndarray], 
                              top_k: int = 5) -> List[tuple]:
        """
        Batch similarity search against a list of embeddings
        Returns list of (index, similarity_score) tuples
        """
        try:
            similarities = []
            
            for i, embedding in enumerate(embeddings):
                similarity = self.calculate_similarity(query_embedding, embedding)
                similarities.append((i, similarity))
            
            # Sort by similarity score (descending)
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            return similarities[:top_k]
            
        except Exception as e:
            logger.error(f"Batch similarity search error: {e}")
            return []


# Global embedding service instance
embedding_service = EmbeddingService()
