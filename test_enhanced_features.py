#!/usr/bin/env python3
"""
Comprehensive test for enhanced healthcare chat API features:
- Authentication (JWT and API Key)
- Enhanced Medical NLP
- Database integration
"""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

# Add the app directory to Python path
sys.path.append(str(Path(__file__).parent / "app"))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.config import settings
from app.database.database import Base, get_db
from app.auth.auth_service import AuthService
from app.services.enhanced_medical_nlp import EnhancedMedicalNLPService

# Test configuration
TEST_DATABASE_URL = "sqlite:///./test_enhanced.db"
TEST_USER_EMAIL = "test@healthcare.com"
TEST_USER_PASSWORD = "testpassword123"
TEST_COUNTER = 0

def setup_test_database():
    """Set up a test database"""
    # Create test database engine
    engine = create_engine(TEST_DATABASE_URL, connect_args={"check_same_thread": False})
    
    # Drop and recreate all tables to ensure clean state
    try:
        Base.metadata.drop_all(bind=engine)
    except Exception:
        pass  # Ignore errors if tables don't exist
    
    # Create all tables
    Base.metadata.create_all(bind=engine)
    
    # Create session factory
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    
    # Override the get_db dependency
    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()
    
    app.dependency_overrides[get_db] = override_get_db
    return engine

def test_authentication_system():
    """Test JWT and API Key authentication"""
    print("🔐 Testing Authentication System...")
    
    setup_test_database()
    client = TestClient(app)
    
    global TEST_COUNTER
    TEST_COUNTER += 1
    
    # Test user registration
    register_response = client.post("/api/v1/auth/register", json={
        "username": f"testuser{TEST_COUNTER}",
        "email": f"test{TEST_COUNTER}@healthcare.com",
        "password": TEST_USER_PASSWORD,
        "full_name": "Test User"
    })
    
    if register_response.status_code == 201:
        print("   ✅ User registration successful")
    else:
        print(f"   ❌ User registration failed: {register_response.status_code} - {register_response.text}")
        return False
    
    # Test user login
    login_response = client.post("/api/v1/auth/login", json={
        "username": f"testuser{TEST_COUNTER}",  # Can use username or email
        "password": TEST_USER_PASSWORD
    })
    
    if login_response.status_code == 200:
        print("   ✅ User login successful")
        token_data = login_response.json()
        access_token = token_data["access_token"]
    else:
        print(f"   ❌ User login failed: {login_response.status_code} - {login_response.text}")
        return False
    
    # Test protected endpoint with JWT
    headers = {"Authorization": f"Bearer {access_token}"}
    protected_response = client.get("/api/v1/auth/me", headers=headers)
    
    if protected_response.status_code == 200:
        print("   ✅ JWT authentication working")
    else:
        print(f"   ❌ JWT authentication failed: {protected_response.status_code}")
        return False
    
    # Test API key creation
    api_key_response = client.post("/api/v1/auth/api-keys", 
                                   json={"name": "test-key"}, 
                                   headers=headers)
    
    if api_key_response.status_code == 200:
        print("   ✅ API key creation successful")
        api_key = api_key_response.json()["key"]
        
        # Test API key authentication
        api_headers = {"X-API-Key": api_key}
        api_protected_response = client.get("/api/v1/auth/me", headers=api_headers)
        
        if api_protected_response.status_code == 200:
            print("   ✅ API key authentication working")
        else:
            print(f"   ❌ API key authentication failed: {api_protected_response.status_code}")
            return False
    else:
        print(f"   ❌ API key creation failed: {api_key_response.status_code}")
        return False
    
    return True

def test_enhanced_medical_nlp():
    """Test enhanced medical NLP service"""
    print("🧠 Testing Enhanced Medical NLP...")
    
    try:
        nlp_service = EnhancedMedicalNLPService()
        
        # Test medical text
        test_text = """
        Patient presents with acute myocardial infarction. 
        Prescribed aspirin 81mg daily and atorvastatin 20mg.
        Blood pressure: 140/90 mmHg. Heart rate: 88 bpm.
        Diagnosed with diabetes mellitus type 2.
        """
        
        # Test entity extraction
        entities = nlp_service.extract_medical_entities(test_text)
        
        print(f"   📊 Extracted entities: {len(entities)} total")
        for entity_type, entity_list in entities.items():
            if entity_list:
                print(f"      - {entity_type}: {len(entity_list)} entities")
                for entity in entity_list[:3]:  # Show first 3
                    print(f"        • {entity}")
        
        # Test backend info
        backend_info = nlp_service.get_backend_info()
        print(f"   🔧 NLP Backend: {backend_info['backend']}")
        if backend_info.get('models_available'):
            print(f"      Available models: {backend_info['models_available']}")
        if backend_info.get('fallback_reason'):
            print(f"      Fallback reason: {backend_info['fallback_reason']}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Enhanced Medical NLP failed: {str(e)}")
        return False

def test_document_processing_with_nlp():
    """Test document processing with enhanced NLP"""
    print("📄 Testing Document Processing with Enhanced NLP...")
    
    setup_test_database()
    client = TestClient(app)
    
    global TEST_COUNTER
    TEST_COUNTER += 1
    
    # First register a user for document test
    register_response = client.post("/api/v1/auth/register", json={
        "username": f"testuser{TEST_COUNTER}",
        "email": f"test{TEST_COUNTER}@healthcare.com",
        "password": TEST_USER_PASSWORD,
        "full_name": "Test User"
    })
    
    if register_response.status_code != 201:
        print(f"   ❌ User registration failed for document test: {register_response.status_code}")
        return False
    
    # Login to get token
    login_response = client.post("/api/v1/auth/login", json={
        "username": f"testuser{TEST_COUNTER}",
        "password": TEST_USER_PASSWORD
    })
    
    if login_response.status_code != 200:
        print("   ❌ Login failed for document test")
        return False
    
    access_token = login_response.json()["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}
    
    # Test document upload
    test_document_content = """
    DISCHARGE SUMMARY
    Patient: John Doe
    DOB: 01/15/1980
    
    DIAGNOSIS: Acute myocardial infarction, diabetes mellitus type 2
    
    MEDICATIONS:
    - Metoprolol 50mg BID
    - Lisinopril 10mg daily  
    - Metformin 500mg BID
    - Aspirin 81mg daily
    
    VITAL SIGNS:
    Blood pressure: 130/80 mmHg
    Heart rate: 72 bpm
    Temperature: 98.6°F
    
    PLAN:
    Follow up in 2 weeks. Continue current medications.
    Cardiac rehabilitation recommended.
    """
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as tmp_file:
        tmp_file.write(test_document_content)
        tmp_file_path = tmp_file.name
    
    try:
        with open(tmp_file_path, 'rb') as f:
            files = {"file": ("test_discharge.txt", f, "text/plain")}
            upload_response = client.post("/api/v1/documents/upload", files=files, headers=headers)
        
        if upload_response.status_code == 200:
            print("   ✅ Document upload successful")
            doc_data = upload_response.json()
            
            # Check if medical entities were extracted
            if doc_data.get('medical_entities'):
                print(f"   🧠 Medical entities extracted from document:")
                for entity_type, entities in doc_data['medical_entities'].items():
                    if entities:
                        print(f"      - {entity_type}: {entities}")
            
            return True
        else:
            print(f"   ❌ Document upload failed: {upload_response.status_code} - {upload_response.text}")
            return False
    
    finally:
        # Clean up
        os.unlink(tmp_file_path)

def test_database_operations():
    """Test database connectivity and operations"""
    print("🗄️ Testing Database Operations...")
    
    try:
        engine = setup_test_database()
        
        # Test connection
        from sqlalchemy import text
        with engine.connect() as connection:
            result = connection.execute(text("SELECT 1"))
            if result.fetchone():
                print("   ✅ Database connection successful")
            else:
                print("   ❌ Database connection failed")
                return False
        
        # Test table creation
        from sqlalchemy import inspect
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        
        expected_tables = ['users', 'api_keys', 'documents', 'document_chunks', 
                          'medical_entities', 'chat_sessions', 'chat_messages']
        
        missing_tables = [table for table in expected_tables if table not in tables]
        if missing_tables:
            print(f"   ⚠️  Missing tables: {missing_tables}")
        else:
            print("   ✅ All database tables created successfully")
        
        return len(missing_tables) == 0
        
    except Exception as e:
        print(f"   ❌ Database test failed: {str(e)}")
        return False

def test_system_integration():
    """Test complete system integration"""
    print("🔄 Testing System Integration...")
    
    # Test that all systems work together
    auth_ok = test_authentication_system()
    nlp_ok = test_enhanced_medical_nlp()
    db_ok = test_database_operations()
    doc_ok = test_document_processing_with_nlp()
    
    if auth_ok and nlp_ok and db_ok and doc_ok:
        print("   ✅ All systems integrated successfully!")
        return True
    else:
        print("   ❌ Integration issues detected")
        return False

def main():
    """Run all tests"""
    print("🚀 Healthcare Chat API - Enhanced Features Test Suite")
    print("=" * 60)
    
    # Clean up any existing test database
    test_db_path = Path("./test_enhanced.db")
    if test_db_path.exists():
        test_db_path.unlink()
    
    tests = [
        ("Database Operations", test_database_operations),
        ("Enhanced Medical NLP", test_enhanced_medical_nlp),
        ("Authentication System", test_authentication_system),
        ("Document Processing with NLP", test_document_processing_with_nlp),
        ("System Integration", test_system_integration),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n🧪 Running: {test_name}")
        print("-" * 40)
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"   ❌ Test failed with exception: {str(e)}")
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for result in results.values() if result)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
    
    print(f"\n📈 Overall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("🎉 All tests passed! The enhanced features are working correctly.")
    else:
        print("⚠️  Some tests failed. Please review the output above.")
    
    # Clean up
    test_db_path = Path("./test_enhanced.db")
    if test_db_path.exists():
        test_db_path.unlink()
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)