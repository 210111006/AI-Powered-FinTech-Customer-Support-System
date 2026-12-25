import os
import shutil
from typing import List
from dotenv import load_dotenv
from backend.rag_engine import EnterpriseRAGEngine
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel

load_dotenv()

app = FastAPI(
    title="Enterprise Hybrid RAG API",
    description="Multi-stage RAG backend with Role-Based Admin Access Control",
)

UPLOAD_DIR = "uploaded_docs"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
os.makedirs(UPLOAD_DIR, exist_ok=True)

rag_engine = EnterpriseRAGEngine()

class QueryRequest(BaseModel):
    question: str

def verify_admin(x_admin_password: str = Header(None)):
    """Verify admin password before allowing upload or delete operations."""
    if x_admin_password != ADMIN_PASSWORD:
        raise HTTPException(
            status_code=403, detail="Unauthorized: Invalid Admin Password."
        )

@app.get("/")
def health_check():
    return {
        "status": "running",
        "indexed_documents": rag_engine.get_indexed_documents(),
        "total_chunks": len(rag_engine.chunks),
    }

@app.post("/verify-admin")
def check_admin_login(x_admin_password: str = Header(None)):
    verify_admin(x_admin_password)
    return {"status": "authenticated", "role": "admin"}

@app.post("/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    x_admin_password: str = Header(None),
):
    """Admin-only endpoint to upload and index documents live."""
    verify_admin(x_admin_password)

    results = []
    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type: {file.filename}. Allowed: PDF,"
                    " DOCX, TXT"
                ),
            )

        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        chunks_added = rag_engine.ingest_document(file_path, file.filename)
        results.append({"filename": file.filename, "chunks_indexed": chunks_added})

    return {
        "message": "Documents processed and knowledge base updated live!",
        "details": results,
        "active_documents": rag_engine.get_indexed_documents(),
    }
class DeleteRequest(BaseModel):
    filename: str

@app.post("/delete")
def delete_document(
    request: DeleteRequest, x_admin_password: str = Header(None)
):
    """Admin-only endpoint to delete a document from the knowledge base."""
    verify_admin(x_admin_password)

    removed = rag_engine.delete_document(request.filename)
    if not removed:
        raise HTTPException(
            status_code=404, detail=f"Document '{request.filename}' not found."
        )

    file_path = os.path.join(UPLOAD_DIR, request.filename)
    if os.path.exists(file_path):
        os.remove(file_path)

    return {
        "message": f"'{request.filename}' deleted successfully!",
        "active_documents": rag_engine.get_indexed_documents(),
    }


@app.post("/ask")
def ask_question(request: QueryRequest):
    """Public employee endpoint to query the knowledge base."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer, sources = rag_engine.ask(request.question)
    return {
        "question": request.question,
        "answer": answer,
        "sources": sources,
    }
