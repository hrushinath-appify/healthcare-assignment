"""
Simple test script for Healthcare Chat API

This script demonstrates how to use the API endpoints for document upload,
processing, and chat functionality.
"""

import requests
import json
import time
import os
from pathlib import Path


class HealthcareChatAPITest:
    def __init__(self, base_url="http://localhost:8001"):
        self.base_url = base_url
        self.session = requests.Session()
        self.uploaded_docs = []
        self.chat_session_id = None
    
    def test_health_check(self):
        """Test API health endpoint"""
        print("🔍 Testing health check...")
        
        response = self.session.get(f"{self.base_url}/api/v1/health")
        if response.status_code == 200:
            health_data = response.json()
            print(f"✅ API is healthy - Status: {health_data['status']}")
            print(f"   Version: {health_data['version']}")
            print(f"   Uptime: {health_data['uptime_seconds']:.1f} seconds")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    
    def upload_document(self, file_path, description=None, document_type=None):
        """Upload a document to the API"""
        print(f"\n📄 Uploading document: {file_path}")
        
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return None
        
        with open(file_path, 'rb') as file:
            files = {'file': (os.path.basename(file_path), file, 'text/plain')}
            data = {}
            
            if description:
                data['description'] = description
            if document_type:
                data['document_type'] = document_type
            
            response = self.session.post(
                f"{self.base_url}/api/v1/documents/upload",
                files=files,
                data=data
            )
        
        if response.status_code == 200:
            doc_data = response.json()
            print(f"✅ Document uploaded successfully")
            print(f"   Document ID: {doc_data['id']}")
            print(f"   Filename: {doc_data['filename']}")
            print(f"   File size: {doc_data['file_size']} bytes")
            print(f"   Chunks created: {doc_data['chunk_count']}")
            print(f"   Text length: {doc_data['extracted_text_length']} characters")
            
            if doc_data.get('medical_entities'):
                print(f"   Medical entities found:")
                for entity_type, entities in doc_data['medical_entities'].items():
                    print(f"     {entity_type}: {len(entities)} items")
            
            self.uploaded_docs.append(doc_data['id'])
            return doc_data['id']
        else:
            print(f"❌ Upload failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return None
    
    def list_documents(self):
        """List all uploaded documents"""
        print(f"\n📋 Listing documents...")
        
        response = self.session.get(f"{self.base_url}/api/v1/documents/")
        
        if response.status_code == 200:
            docs = response.json()
            print(f"✅ Found {len(docs)} documents:")
            for doc in docs:
                print(f"   - {doc['filename']} ({doc['id'][:8]}...)")
                print(f"     Type: {doc.get('document_type', 'Unknown')}")
                print(f"     Status: {doc['processing_status']}")
            return docs
        else:
            print(f"❌ Failed to list documents: {response.status_code}")
            return []
    
    def get_document_entities(self, document_id):
        """Get medical entities from a document"""
        print(f"\n🏥 Getting medical entities for document {document_id[:8]}...")
        
        response = self.session.get(f"{self.base_url}/api/v1/documents/{document_id}/entities")
        
        if response.status_code == 200:
            entities_data = response.json()
            print(f"✅ Medical entities extracted:")
            
            for entity_type, entities in entities_data['medical_entities'].items():
                print(f"   {entity_type.title()}: {len(entities)} found")
                for i, entity in enumerate(entities[:3]):  # Show first 3
                    entity_value = entity.get('entity_value', 'Unknown')
                    confidence = entity.get('confidence', 0)
                    print(f"     - {entity_value} (confidence: {confidence:.2f})")
                if len(entities) > 3:
                    print(f"     ... and {len(entities) - 3} more")
            
            return entities_data
        else:
            print(f"❌ Failed to get entities: {response.status_code}")
            return None
    
    def create_chat_session(self):
        """Create a new chat session"""
        print(f"\n💬 Creating new chat session...")
        
        response = self.session.post(f"{self.base_url}/api/v1/chat/sessions/new")
        
        if response.status_code == 200:
            session_data = response.json()
            self.chat_session_id = session_data['session_id']
            print(f"✅ Chat session created: {self.chat_session_id}")
            return self.chat_session_id
        else:
            print(f"❌ Failed to create chat session: {response.status_code}")
            return None
    
    def send_chat_message(self, message, context_documents=None):
        """Send a message to the chat API"""
        if not self.chat_session_id:
            print("❌ No chat session available. Create one first.")
            return None
        
        print(f"\n💭 Sending message: '{message[:50]}...'")
        
        chat_data = {
            "session_id": self.chat_session_id,
            "message": message,
            "include_medical_disclaimer": True
        }
        
        if context_documents:
            chat_data["context_documents"] = context_documents
        
        response = self.session.post(
            f"{self.base_url}/api/v1/chat/message",
            json=chat_data
        )
        
        if response.status_code == 200:
            chat_response = response.json()
            print(f"✅ Chat response received:")
            print(f"   Response: {chat_response['response'][:200]}...")
            print(f"   Confidence: {chat_response['confidence_score']:.2f}")
            print(f"   Processing time: {chat_response['processing_time']:.2f}s")
            print(f"   Sources used: {len(chat_response['sources'])}")
            
            return chat_response
        else:
            print(f"❌ Chat failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return None
    
    def get_chat_suggestions(self):
        """Get chat suggestions"""
        if not self.chat_session_id:
            print("❌ No chat session available. Create one first.")
            return None
        
        print(f"\n💡 Getting chat suggestions...")
        
        response = self.session.get(f"{self.base_url}/api/v1/chat/suggestions/{self.chat_session_id}")
        
        if response.status_code == 200:
            suggestions_data = response.json()
            suggestions = suggestions_data.get('suggestions', [])
            print(f"✅ Found {len(suggestions)} suggestions:")
            for i, suggestion in enumerate(suggestions, 1):
                print(f"   {i}. {suggestion}")
            return suggestions
        else:
            print(f"❌ Failed to get suggestions: {response.status_code}")
            return None
    
    def run_full_test(self):
        """Run a complete test of the API"""
        print("🚀 Starting Healthcare Chat API Test")
        print("=" * 50)
        
        # Test health check
        if not self.test_health_check():
            print("❌ API not healthy, stopping tests")
            return
        
        # Upload sample documents
        sample_files = [
            ("sample_documents/lab_report_john_doe.txt", "Lab report for John Doe", "lab_report"),
            ("sample_documents/prescription_jane_smith.txt", "Prescription for Jane Smith", "prescription"),
            ("sample_documents/discharge_summary_robert_johnson.txt", "Discharge summary for Robert Johnson", "discharge_summary")
        ]
        
        for file_path, description, doc_type in sample_files:
            full_path = Path(__file__).parent / file_path
            self.upload_document(str(full_path), description, doc_type)
        
        # List documents
        documents = self.list_documents()
        
        # Get medical entities for first document
        if documents:
            self.get_document_entities(documents[0]['id'])
        
        # Create chat session
        self.create_chat_session()
        
        # Get chat suggestions
        self.get_chat_suggestions()
        
        # Send test messages
        test_messages = [
            "What medications am I taking?",
            "What do my lab results show?",
            "Summarize my medical condition",
            "Are there any drug interactions I should know about?"
        ]
        
        for message in test_messages:
            self.send_chat_message(message, context_documents=self.uploaded_docs[:2])
            time.sleep(1)  # Brief pause between requests
        
        print("\n" + "=" * 50)
        print("🎉 Test completed successfully!")
        print(f"   Documents uploaded: {len(self.uploaded_docs)}")
        print(f"   Chat session: {self.chat_session_id}")


def main():
    """Main test function"""
    # Check if server is running
    try:
        response = requests.get("http://localhost:8001/")
        if response.status_code != 200:
            print("❌ Server not responding. Make sure the API is running on localhost:8001")
            print("   Run: python3 run_server.py")
            return
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API server.")
        print("   Make sure the server is running: python3 run_server.py")
        return
    
    # Run tests
    tester = HealthcareChatAPITest()
    tester.run_full_test()


if __name__ == "__main__":
    main()