# Healthcare Chat API

A FastAPI-based backend service that processes healthcare documents and provides intelligent chat capabilities using RAG (Retrieval-Augmented Generation) architecture.

## Features

- 🏥 **Healthcare Document Processing**: Upload and process medical documents (PDFs, Word docs, text files)
- 🔍 **Medical Entity Recognition**: Extract medications, diagnoses, lab values, and medical terminology
- 💬 **Intelligent Chat Interface**: Query your medical documents with natural language
- 📊 **Document Classification**: Automatically classify document types (lab reports, prescriptions, discharge summaries)
- 🔐 **Healthcare Compliance**: Built with medical data privacy and security in mind
- 📈 **Vector Search**: Semantic search across medical documents using embeddings
- 🎯 **Medical Context**: Specialized prompts and responses for healthcare scenarios

## Tech Stack

- **Backend Framework**: FastAPI 0.117.1
- **Document Processing**: PyPDF2, python-docx
- **Medical NLP**: Custom regex patterns for medical entity extraction
- **Async Support**: Full async/await implementation
- **API Documentation**: Auto-generated OpenAPI/Swagger documentation
- **Data Validation**: Pydantic models for type safety
- **Health Monitoring**: Built-in health checks and status endpoints

## Quick Start

### Prerequisites

- Python 3.10+
- pip or conda package manager
- Virtual environment (recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd healthcare-chat-api
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv healthcare-chat-env
   source healthcare-chat-env/bin/activate  # On Windows: healthcare-chat-env\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables** (optional)
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

5. **Run the API server**
   ```bash
   uvicorn app.main:app --reload
   ```

6. **Test the API**
   ```bash
   python test_api.py
   ```

The API will be available at `http://localhost:8000` with interactive documentation at `http://localhost:8000/docs`.

## API Endpoints

### Health & Status
- `GET /api/v1/health` - API health check
- `GET /api/v1/status` - Detailed system status

### Document Management
- `POST /api/v1/documents/upload` - Upload healthcare document
- `GET /api/v1/documents/` - List all documents
- `GET /api/v1/documents/{document_id}` - Get document details
- `GET /api/v1/documents/{document_id}/entities` - Extract medical entities
- `DELETE /api/v1/documents/{document_id}` - Delete document

### Chat Interface
- `POST /api/v1/chat/sessions/new` - Create new chat session
- `POST /api/v1/chat/message` - Send message to chat
- `GET /api/v1/chat/history/{session_id}` - Get chat history
- `GET /api/v1/chat/suggestions/{session_id}` - Get conversation suggestions

## Usage Examples

### Upload a Document

```python
import requests

# Upload a medical document
with open('lab_report.pdf', 'rb') as file:
    files = {'file': ('lab_report.pdf', file, 'application/pdf')}
    data = {
        'description': 'Lab report for patient analysis',
        'document_type': 'lab_report'
    }
    
    response = requests.post(
        'http://localhost:8000/api/v1/documents/upload',
        files=files,
        data=data
    )
    
document = response.json()
print(f"Document uploaded: {document['id']}")
```

### Start a Chat Session

```python
# Create new chat session
response = requests.post('http://localhost:8000/api/v1/chat/sessions/new')
session_data = response.json()
session_id = session_data['session_id']

# Send a message
chat_request = {
    "session_id": session_id,
    "message": "What medications am I currently taking?",
    "context_documents": [document_id],
    "include_medical_disclaimer": True
}

response = requests.post(
    'http://localhost:8000/api/v1/chat/message',
    json=chat_request
)

chat_response = response.json()
print(f"Response: {chat_response['response']}")
```

## Project Structure

```
healthcare-chat-api/
├── app/                          # Main application package
│   ├── __init__.py
│   ├── main.py                   # FastAPI application setup
│   ├── config.py                 # Configuration and settings
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py            # Pydantic data models
│   ├── services/
│   │   ├── __init__.py
│   │   └── document_processor.py # Document processing service
│   └── api/
│       ├── __init__.py
│       ├── documents.py          # Document endpoints
│       └── chat.py               # Chat endpoints
├── tests/                        # Test suite
│   └── __init__.py
├── sample_documents/             # Sample medical documents
│   ├── lab_report_john_doe.txt
│   ├── prescription_jane_smith.txt
│   └── discharge_summary_robert_johnson.txt
├── requirements.txt              # Python dependencies
├── test_api.py                   # API testing script
└── README.md                     # This file
```

## Configuration

The application can be configured using environment variables:

```bash
# API Configuration
API_TITLE="Healthcare Chat API"
API_VERSION="1.0.0"
DEBUG=false

# Security
SECRET_KEY="your-secret-key-here"
ALLOWED_ORIGINS="http://localhost:3000,http://localhost:8080"

# File Upload
MAX_FILE_SIZE_MB=10
ALLOWED_FILE_TYPES="pdf,docx,txt"

# AI/ML Configuration
EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE=500
CHUNK_OVERLAP=50

# Medical Processing
EXTRACT_MEDICAL_ENTITIES=true
MEDICAL_DISCLAIMER_ENABLED=true
```

## Medical Entity Extraction

The system automatically extracts medical entities from uploaded documents:

- **Medications**: Drug names, dosages, frequencies
- **Diagnoses**: ICD codes, condition names, symptoms  
- **Lab Values**: Test names, results, reference ranges
- **Procedures**: Medical procedures and treatments
- **Anatomy**: Body parts, organ systems
- **Measurements**: Vital signs, measurements, units

## Sample Documents

The project includes sample healthcare documents for testing:

1. **Lab Report** (`lab_report_john_doe.txt`)
   - Complete Blood Count (CBC)
   - Comprehensive Metabolic Panel (CMP)
   - Lipid Panel
   - Thyroid Function Tests

2. **Prescription** (`prescription_jane_smith.txt`)
   - Multiple medications with dosages
   - Pharmacy instructions
   - Refill information

3. **Discharge Summary** (`discharge_summary_robert_johnson.txt`)
   - Hospital stay details
   - Procedures performed
   - Follow-up instructions

## Testing

Run the comprehensive API test:

```bash
# Make sure the server is running first
uvicorn app.main:app --reload

# In another terminal
python test_api.py
```

The test script will:
- Check API health
- Upload sample documents
- Extract medical entities
- Create chat session
- Test conversation capabilities

## Security & Compliance

- **Data Privacy**: No data is stored permanently (demo mode)
- **Input Validation**: All inputs validated using Pydantic
- **Error Handling**: Comprehensive error handling and logging
- **Medical Disclaimers**: Automatic medical disclaimers in responses
- **File Validation**: Secure file upload with type/size restrictions

## Development

### Adding New Features

1. **New API Endpoint**: Add to `app/api/` directory
2. **New Data Model**: Define in `app/models/schemas.py`
3. **New Service**: Implement in `app/services/` directory
4. **Configuration**: Update `app/config.py`

### Running Tests

```bash
# Run API tests
python test_api.py

# Run unit tests (when available)
pytest tests/
```

### Code Style

The project follows Python best practices:
- Type hints throughout
- Async/await for I/O operations
- Pydantic for data validation
- Structured logging
- Error handling with proper HTTP status codes

## Future Enhancements

- [ ] **Advanced NLP**: Implement spaCy or Transformers for better entity recognition
- [ ] **Vector Database**: Add ChromaDB or Pinecone for semantic search
- [ ] **LLM Integration**: Connect to OpenAI, Anthropic, or local models
- [ ] **User Authentication**: Add JWT-based user management
- [ ] **Database Persistence**: Replace in-memory storage with PostgreSQL
- [ ] **File Storage**: Implement AWS S3 or similar for document storage
- [ ] **Real-time Chat**: Add WebSocket support for real-time conversations
- [ ] **Medical Knowledge Base**: Integrate with medical ontologies (UMLS, SNOMED)

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Disclaimer

This is a demonstration application for educational purposes. It is not intended for use in actual medical diagnosis or treatment. Always consult qualified healthcare professionals for medical advice.

## Support

For questions or issues, please:
1. Check the API documentation at `/docs`
2. Review the test cases in `test_api.py`
3. Check the logs for detailed error messages
4. Open an issue on the project repository

---

**Happy coding! 🏥💻**