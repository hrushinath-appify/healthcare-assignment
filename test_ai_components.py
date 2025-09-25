#!/usr/bin/env python3
"""
Test script for the updated Healthcare Chat API with real AI/ML components
"""

import sys
import os
import asyncio
from pathlib import Path

# Add the project to Python path
sys.path.insert(0, str(Path(__file__).parent))

from app.services.embedding_service import embedding_service
from app.services.vector_db_service import vector_db_service
from app.services.chat_service import chat_service
from app.services.document_processor import document_processor


async def test_embedding_service():
    """Test the embedding service"""
    print("\n🧠 Testing Embedding Service...")
    
    test_texts = [
        "Patient has diabetes and takes metformin 500mg twice daily",
        "Blood pressure reading shows 140/90 mmHg which is elevated",
        "Lab results indicate glucose level of 180 mg/dL"
    ]
    
    try:
        # Test embedding generation
        embeddings = embedding_service.embed_text(test_texts)
        print(f"✅ Generated embeddings: shape {embeddings.shape}")
        print(f"   Embedding dimension: {embedding_service.get_embedding_dimension()}")
        print(f"   Backend: {embedding_service.get_backend_info()}")
        
        # Test similarity calculation
        similarity = embedding_service.calculate_similarity(embeddings[0], embeddings[1])
        print(f"   Similarity between texts 1&2: {similarity:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Embedding service error: {e}")
        return False


def test_vector_db_service():
    """Test the vector database service"""
    print("\n🗄️  Testing Vector Database Service...")
    
    try:
        # Get stats
        stats = vector_db_service.get_collection_stats()
        print(f"✅ Vector DB stats: {stats}")
        
        return True
        
    except Exception as e:
        print(f"❌ Vector DB error: {e}")
        return False


async def test_document_processing():
    """Test document processing with embeddings"""
    print("\n📄 Testing Document Processing...")
    
    try:
        # Test with sample document
        sample_doc_path = Path("sample_documents/lab_report_john_doe.txt")
        
        if sample_doc_path.exists():
            with open(sample_doc_path, 'r') as f:
                content = f.read()
            
            print(f"   Processing sample document: {sample_doc_path.name}")
            
            # Create a mock file object
            class MockFile:
                def __init__(self, content, filename):
                    self.content = content.encode()
                    self.filename = filename
                    self.pos = 0
                
                async def read(self):
                    return self.content
                
                def seek(self, pos):
                    self.pos = pos
            
            mock_file = MockFile(content, sample_doc_path.name)
            
            # Process document
            result = await document_processor.process_document(
                mock_file, 
                sample_doc_path.name, 
                "Test lab report"
            )
            
            print(f"✅ Document processed successfully:")
            print(f"   Status: {result.processing_status}")
            print(f"   Chunks: {result.chunk_count}")
            print(f"   Entities found: {len(result.medical_entities)}")
            print(f"   Processing time: {result.processing_time:.2f}s")
            print(f"   Embedding success: {result.metadata.get('embedding_success', 'Unknown')}")
            
            return result.document_id
        else:
            print(f"⚠️  Sample document not found: {sample_doc_path}")
            return None
            
    except Exception as e:
        print(f"❌ Document processing error: {e}")
        return None


def test_chat_service(document_id=None):
    """Test the chat service"""
    print("\n💬 Testing Chat Service...")
    
    try:
        # Test queries
        test_queries = [
            "What are my lab results?",
            "What medications am I taking?", 
            "What is my blood pressure?"
        ]
        
        for query in test_queries:
            print(f"\n   Query: {query}")
            
            result = chat_service.rag_pipeline(
                query=query,
                document_ids=[document_id] if document_id else None,
                top_k=3
            )
            
            print(f"   Response length: {len(result.get('response', ''))}")
            print(f"   Confidence: {result.get('confidence_score', 0):.3f}")
            print(f"   Sources: {result.get('context_chunks_used', 0)}")
            print(f"   Processing time: {result.get('processing_time', 0):.3f}s")
        
        return True
        
    except Exception as e:
        print(f"❌ Chat service error: {e}")
        return False


async def main():
    """Run all tests"""
    print("🚀 Testing Healthcare Chat API AI/ML Components")
    print("=" * 50)
    
    results = []
    
    # Test embedding service
    results.append(await test_embedding_service())
    
    # Test vector database
    results.append(test_vector_db_service())
    
    # Test document processing
    document_id = await test_document_processing()
    results.append(document_id is not None)
    
    # Test chat service
    results.append(test_chat_service(document_id))
    
    # Summary
    print("\n" + "=" * 50)
    print("🎯 Test Results Summary:")
    print(f"   Embedding Service: {'✅ PASS' if results[0] else '❌ FAIL'}")
    print(f"   Vector Database: {'✅ PASS' if results[1] else '❌ FAIL'}")
    print(f"   Document Processing: {'✅ PASS' if results[2] else '❌ FAIL'}")
    print(f"   Chat Service: {'✅ PASS' if results[3] else '❌ FAIL'}")
    
    all_passed = all(results)
    print(f"\n🏆 Overall Result: {'✅ ALL TESTS PASSED' if all_passed else '❌ SOME TESTS FAILED'}")
    
    if all_passed:
        print("\n🎉 Your Healthcare Chat API is ready with full AI/ML capabilities!")
    else:
        print("\n⚠️  Some components need attention. Check the error messages above.")


if __name__ == "__main__":
    asyncio.run(main())