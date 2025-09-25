"""
Vector Database Service for Healthcare Chat API

This service handles vector storage and similarity search for document embeddings.
Supports multiple backends: ChromaDB (preferred), FAISS, or in-memory numpy arrays.
"""

import os
import logging
import json
import uuid
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import numpy as np
from datetime import datetime

from ..config import settings
from ..models.schemas import DocumentChunk, MedicalEntity


logger = logging.getLogger(__name__)


class VectorDBService:
    """
    Vector database service with multiple backend support
    """
    
    def __init__(self):
        self.backend = None
        self.collection_name = settings.chroma_collection_name
        self.persist_directory = Path(settings.chroma_persist_directory)
        self.persist_directory.mkdir(exist_ok=True)
        
        # In-memory storage as fallback
        self.embeddings: Dict[str, np.ndarray] = {}
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.metadata_file = self.persist_directory / "vector_metadata.json"
        
        # Initialize the backend
        self._initialize_backend()
    
    def _initialize_backend(self):
        """Initialize the vector database backend"""
        try:
            # Try ChromaDB first
            self._initialize_chromadb()
            logger.info("✅ ChromaDB initialized successfully")
        except Exception as e:
            logger.warning(f"ChromaDB initialization failed: {e}")
            try:
                # Try FAISS
                self._initialize_faiss()
                logger.info("✅ FAISS initialized successfully")
            except Exception as e:
                logger.warning(f"FAISS initialization failed: {e}")
                # Fall back to numpy
                self._initialize_numpy()
                logger.info("✅ Numpy in-memory backend initialized")
    
    def _initialize_chromadb(self):
        """Initialize ChromaDB backend"""
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            
            # Create ChromaDB client with persistent storage
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Get or create collection
            try:
                self.collection = self.client.get_collection(
                    name=self.collection_name
                )
                logger.info(f"Retrieved existing ChromaDB collection: {self.collection_name}")
            except:
                # Create new collection
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "Healthcare documents embeddings"}
                )
                logger.info(f"Created new ChromaDB collection: {self.collection_name}")
            
            self.backend = "chromadb"
            
        except ImportError:
            raise Exception("ChromaDB not installed")
        except Exception as e:
            raise Exception(f"ChromaDB initialization error: {e}")
    
    def _initialize_faiss(self):
        """Initialize FAISS backend"""
        try:
            import faiss
            
            # Initialize FAISS index (we'll use L2 distance for similarity)
            self.dimension = settings.embedding_dimension
            self.index = faiss.IndexFlatL2(self.dimension)
            
            # Store document metadata separately
            self.faiss_metadata = {}
            self.faiss_id_counter = 0
            
            # Try to load existing index
            index_file = self.persist_directory / "faiss_index.bin"
            metadata_file = self.persist_directory / "faiss_metadata.json"
            
            if index_file.exists() and metadata_file.exists():
                self.index = faiss.read_index(str(index_file))
                with open(metadata_file, 'r') as f:
                    self.faiss_metadata = json.load(f)
                self.faiss_id_counter = len(self.faiss_metadata)
                logger.info("Loaded existing FAISS index")
            
            self.backend = "faiss"
            
        except ImportError:
            raise Exception("FAISS not installed")
        except Exception as e:
            raise Exception(f"FAISS initialization error: {e}")
    
    def _initialize_numpy(self):
        """Initialize numpy in-memory backend"""
        # Load existing data if available
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    data = json.load(f)
                
                # Load embeddings and documents
                for chunk_id, metadata in data.get('documents', {}).items():
                    embedding_file = self.persist_directory / f"{chunk_id}.npy"
                    if embedding_file.exists():
                        self.embeddings[chunk_id] = np.load(embedding_file)
                        self.documents[chunk_id] = metadata
                
                logger.info(f"Loaded {len(self.documents)} documents from numpy backend")
            except Exception as e:
                logger.warning(f"Error loading numpy backend data: {e}")
        
        self.backend = "numpy"
    
    def add_document_chunks(self, chunks: List[DocumentChunk], embeddings: List[np.ndarray]) -> bool:
        """
        Add document chunks with their embeddings to the vector database
        """
        try:
            if len(chunks) != len(embeddings):
                raise ValueError("Number of chunks must match number of embeddings")
            
            if self.backend == "chromadb":
                return self._add_chunks_chromadb(chunks, embeddings)
            elif self.backend == "faiss":
                return self._add_chunks_faiss(chunks, embeddings)
            else:
                return self._add_chunks_numpy(chunks, embeddings)
                
        except Exception as e:
            logger.error(f"Error adding document chunks: {e}")
            return False
    
    def _add_chunks_chromadb(self, chunks: List[DocumentChunk], embeddings: List[np.ndarray]) -> bool:
        """Add chunks to ChromaDB"""
        try:
            # Prepare data for ChromaDB
            ids = [chunk.chunk_id for chunk in chunks]
            documents = [chunk.text for chunk in chunks]
            metadatas = []
            
            for chunk in chunks:
                metadata = {
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "section_type": chunk.section_type or "general",
                    "medical_entities": json.dumps([entity.dict() for entity in chunk.medical_entities])
                }
                metadatas.append(metadata)
            
            # Add to ChromaDB collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings.tolist() if isinstance(embeddings, np.ndarray) else [emb.tolist() for emb in embeddings],
                documents=documents,
                metadatas=metadatas
            )
            
            logger.info(f"Added {len(chunks)} chunks to ChromaDB")
            return True
            
        except Exception as e:
            logger.error(f"ChromaDB add error: {e}")
            return False
    
    def _add_chunks_faiss(self, chunks: List[DocumentChunk], embeddings: List[np.ndarray]) -> bool:
        """Add chunks to FAISS"""
        try:
            # Convert embeddings to numpy array
            if isinstance(embeddings, list):
                embedding_matrix = np.vstack(embeddings).astype('float32')
            else:
                embedding_matrix = embeddings.astype('float32')
            
            # Add to FAISS index
            self.index.add(embedding_matrix)
            
            # Store metadata
            for i, chunk in enumerate(chunks):
                faiss_id = self.faiss_id_counter + i
                self.faiss_metadata[faiss_id] = {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "section_type": chunk.section_type or "general",
                    "medical_entities": [entity.dict() for entity in chunk.medical_entities]
                }
            
            self.faiss_id_counter += len(chunks)
            
            # Save to disk
            self._save_faiss_data()
            
            logger.info(f"Added {len(chunks)} chunks to FAISS")
            return True
            
        except Exception as e:
            logger.error(f"FAISS add error: {e}")
            return False
    
    def _add_chunks_numpy(self, chunks: List[DocumentChunk], embeddings: List[np.ndarray]) -> bool:
        """Add chunks to numpy in-memory storage"""
        try:
            for chunk, embedding in zip(chunks, embeddings):
                # Store embedding
                self.embeddings[chunk.chunk_id] = embedding
                
                # Store document metadata
                self.documents[chunk.chunk_id] = {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "section_type": chunk.section_type or "general",
                    "medical_entities": [entity.dict() for entity in chunk.medical_entities]
                }
                
                # Save embedding to disk
                embedding_file = self.persist_directory / f"{chunk.chunk_id}.npy"
                np.save(embedding_file, embedding)
            
            # Save metadata
            self._save_numpy_metadata()
            
            logger.info(f"Added {len(chunks)} chunks to numpy storage")
            return True
            
        except Exception as e:
            logger.error(f"Numpy add error: {e}")
            return False
    
    def similarity_search(self, query_embedding: np.ndarray, top_k: int = 5, 
                         document_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Perform similarity search for query embedding
        """
        try:
            if self.backend == "chromadb":
                return self._similarity_search_chromadb(query_embedding, top_k, document_ids)
            elif self.backend == "faiss":
                return self._similarity_search_faiss(query_embedding, top_k, document_ids)
            else:
                return self._similarity_search_numpy(query_embedding, top_k, document_ids)
                
        except Exception as e:
            logger.error(f"Similarity search error: {e}")
            return []
    
    def _similarity_search_chromadb(self, query_embedding: np.ndarray, top_k: int = 5, 
                                  document_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """ChromaDB similarity search"""
        try:
            # Prepare query
            query_embeddings = [query_embedding.tolist()]
            
            # Add document filter if specified
            where_filter = None
            if document_ids:
                where_filter = {"document_id": {"$in": document_ids}}
            
            # Query ChromaDB
            results = self.collection.query(
                query_embeddings=query_embeddings,
                n_results=top_k,
                where=where_filter
            )
            
            # Format results
            formatted_results = []
            for i in range(len(results['ids'][0])):
                result = {
                    "chunk_id": results['ids'][0][i],
                    "text": results['documents'][0][i],
                    "score": 1.0 - results['distances'][0][i],  # Convert distance to similarity
                    "metadata": results['metadatas'][0][i]
                }
                formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"ChromaDB similarity search error: {e}")
            return []
    
    def _similarity_search_faiss(self, query_embedding: np.ndarray, top_k: int = 5, 
                               document_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """FAISS similarity search"""
        try:
            # Search FAISS index
            query_vec = query_embedding.reshape(1, -1).astype('float32')
            distances, indices = self.index.search(query_vec, min(top_k, self.index.ntotal))
            
            # Format results
            formatted_results = []
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx == -1:  # No more results
                    break
                
                metadata = self.faiss_metadata.get(idx, {})
                
                # Filter by document_ids if specified
                if document_ids and metadata.get('document_id') not in document_ids:
                    continue
                
                result = {
                    "chunk_id": metadata.get('chunk_id', f"faiss_{idx}"),
                    "text": metadata.get('text', ''),
                    "score": 1.0 / (1.0 + distance),  # Convert distance to similarity
                    "metadata": metadata
                }
                formatted_results.append(result)
            
            return formatted_results[:top_k]
            
        except Exception as e:
            logger.error(f"FAISS similarity search error: {e}")
            return []
    
    def _similarity_search_numpy(self, query_embedding: np.ndarray, top_k: int = 5, 
                               document_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Numpy similarity search"""
        try:
            if not self.embeddings:
                return []
            
            # Calculate similarities
            similarities = []
            for chunk_id, embedding in self.embeddings.items():
                metadata = self.documents.get(chunk_id, {})
                
                # Filter by document_ids if specified
                if document_ids and metadata.get('document_id') not in document_ids:
                    continue
                
                # Calculate cosine similarity
                similarity = np.dot(query_embedding, embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
                )
                
                similarities.append({
                    "chunk_id": chunk_id,
                    "text": metadata.get('text', ''),
                    "score": float(similarity),
                    "metadata": metadata
                })
            
            # Sort by similarity and return top_k
            similarities.sort(key=lambda x: x['score'], reverse=True)
            return similarities[:top_k]
            
        except Exception as e:
            logger.error(f"Numpy similarity search error: {e}")
            return []
    
    def get_document_chunks(self, document_id: str) -> List[Dict[str, Any]]:
        """Get all chunks for a specific document"""
        try:
            if self.backend == "chromadb":
                results = self.collection.get(where={"document_id": document_id})
                return [
                    {
                        "chunk_id": results['ids'][i],
                        "text": results['documents'][i],
                        "metadata": results['metadatas'][i]
                    }
                    for i in range(len(results['ids']))
                ]
            elif self.backend == "faiss":
                return [
                    {"chunk_id": chunk_id, "text": metadata.get('text', ''), "metadata": metadata}
                    for chunk_id, metadata in self.faiss_metadata.items()
                    if metadata.get('document_id') == document_id
                ]
            else:
                return [
                    {"chunk_id": chunk_id, "text": metadata.get('text', ''), "metadata": metadata}
                    for chunk_id, metadata in self.documents.items()
                    if metadata.get('document_id') == document_id
                ]
                
        except Exception as e:
            logger.error(f"Error getting document chunks: {e}")
            return []
    
    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document"""
        try:
            if self.backend == "chromadb":
                # Get chunk IDs to delete
                results = self.collection.get(where={"document_id": document_id})
                if results['ids']:
                    self.collection.delete(ids=results['ids'])
                    logger.info(f"Deleted {len(results['ids'])} chunks for document {document_id}")
                return True
                
            elif self.backend == "faiss":
                # FAISS doesn't support deletion, would need to rebuild index
                # For now, just mark as deleted in metadata
                deleted_count = 0
                for chunk_id, metadata in list(self.faiss_metadata.items()):
                    if metadata.get('document_id') == document_id:
                        del self.faiss_metadata[chunk_id]
                        deleted_count += 1
                
                if deleted_count > 0:
                    self._save_faiss_data()
                    logger.info(f"Marked {deleted_count} chunks as deleted for document {document_id}")
                return True
                
            else:
                # Numpy storage
                deleted_count = 0
                for chunk_id in list(self.documents.keys()):
                    if self.documents[chunk_id].get('document_id') == document_id:
                        # Delete embedding and metadata
                        del self.embeddings[chunk_id]
                        del self.documents[chunk_id]
                        
                        # Delete embedding file
                        embedding_file = self.persist_directory / f"{chunk_id}.npy"
                        if embedding_file.exists():
                            embedding_file.unlink()
                        
                        deleted_count += 1
                
                if deleted_count > 0:
                    self._save_numpy_metadata()
                    logger.info(f"Deleted {deleted_count} chunks for document {document_id}")
                return True
                
        except Exception as e:
            logger.error(f"Error deleting document {document_id}: {e}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector database"""
        try:
            if self.backend == "chromadb":
                count_result = self.collection.count()
                return {
                    "backend": "chromadb",
                    "total_chunks": count_result,
                    "collection_name": self.collection_name
                }
            elif self.backend == "faiss":
                return {
                    "backend": "faiss",
                    "total_chunks": self.index.ntotal,
                    "dimension": self.index.d
                }
            else:
                return {
                    "backend": "numpy",
                    "total_chunks": len(self.documents),
                    "total_embeddings": len(self.embeddings)
                }
                
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"backend": self.backend, "error": str(e)}
    
    def _save_faiss_data(self):
        """Save FAISS index and metadata to disk"""
        try:
            index_file = self.persist_directory / "faiss_index.bin"
            metadata_file = self.persist_directory / "faiss_metadata.json"
            
            # Save FAISS index
            import faiss
            faiss.write_index(self.index, str(index_file))
            
            # Save metadata
            with open(metadata_file, 'w') as f:
                json.dump(self.faiss_metadata, f, indent=2)
                
        except Exception as e:
            logger.error(f"Error saving FAISS data: {e}")
    
    def _save_numpy_metadata(self):
        """Save numpy metadata to disk"""
        try:
            data = {
                "backend": "numpy",
                "last_updated": datetime.now().isoformat(),
                "documents": self.documents
            }
            
            with open(self.metadata_file, 'w') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            logger.error(f"Error saving numpy metadata: {e}")


# Global vector database service instance
vector_db_service = VectorDBService()
