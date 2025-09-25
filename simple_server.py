#!/usr/bin/env python3
"""
Simple Healthcare Chat API for testing the frontend
"""

import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title='Healthcare Chat API - Simple')

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    session_id: str = None

@app.get('/health')
async def health():
    return {'status': 'ok', 'message': 'Healthcare Chat API is running'}

@app.post('/chat')
async def chat(request: ChatRequest):
    return {
        'response': f'This is a test RAG response to: {request.message}. The system has processed your healthcare query and found relevant information in the knowledge base.',
        'session_id': request.session_id or 'test-session-123',
        'sources': ['sample_document_1.txt', 'medical_guidelines.pdf']
    }

@app.get('/documents')
async def get_documents():
    return [
        {'filename': 'sample_report.pdf', 'size': 1024, 'upload_date': '2025-09-25', 'status': 'processed'},
        {'filename': 'medical_record.txt', 'size': 512, 'upload_date': '2025-09-24', 'status': 'processed'}
    ]

@app.post('/upload')
async def upload_file(file: UploadFile = File(...)):
    return {'message': f'File {file.filename} uploaded successfully', 'filename': file.filename}

if __name__ == "__main__":
    print("🚀 Starting Simple Healthcare Chat API...")
    print("📖 API Documentation will be available at: http://localhost:8000/docs")
    print("🔍 Health check at: http://localhost:8000/health")
    print("Press CTRL+C to stop the server")
    print("-" * 60)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)