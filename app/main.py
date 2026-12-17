import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Optional

from app.database import init_db, save_contract, get_contract_pages, save_analysis
from app.ingestion.pdf_parser import extract_pages_from_pdf
from app.ingestion.vector_store import build_and_save_index
from app.agents.graph import contract_graph

app = FastAPI(title="Agentic Legal Contract Reviewer API", version="1.0.0")
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
init_db()

class ChatRequest(BaseModel):
    session_id: str
    query: str
    force_agent: Optional[str] = None  # optional: "extract", "risk", "redline", "qa"

@app.get("/")
def health_check():
    return {"status": "ok", "service": "Agentic Legal Contract Reviewer"}

@app.post("/upload")
async def upload_contract(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    session_id = str(uuid.uuid4())[:8]
    file_path = os.path.join(UPLOAD_DIR, f"{session_id}_{file.filename}")

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        pages_data = extract_pages_from_pdf(file_path)
        if not pages_data:
            raise HTTPException(status_code=400, detail="Could not extract text from PDF.")
        build_and_save_index(session_id, pages_data)
        save_contract(session_id, file.filename, pages_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "session_id": session_id,
        "filename": file.filename,
        "pages_extracted": len(pages_data),
        "message": "Contract processed and indexed successfully."
    }

@app.post("/analyze/{session_id}")
def full_analysis(session_id: str):
    pages = get_contract_pages(session_id)
    if not pages:
        raise HTTPException(status_code=404, detail="Session ID not found.")

    risk_result = contract_graph.invoke({
        "session_id": session_id,
        "user_query": "Analyze all risks in this contract",
        "raw_text_pages": pages,
        "next_agent": "risk"
    })
    redline_result = contract_graph.invoke({
        "session_id": session_id,
        "user_query": "Suggest safer redlines for risky clauses",
        "raw_text_pages": pages,
        "next_agent": "redline"
    })

    save_analysis(session_id, "Full Risk Analysis", "risk", risk_result["final_response"])
    save_analysis(session_id, "Full Redlines", "redline", redline_result["final_response"])

    return {
        "session_id": session_id,
        "risk_report": risk_result["final_response"],
        "redlines": redline_result["final_response"]
    }

@app.post("/chat")
def chat_with_contract(req: ChatRequest):
    pages = get_contract_pages(req.session_id)
    if not pages:
        raise HTTPException(status_code=404, detail="Session ID not found.")

    state = {
        "session_id": req.session_id,
        "user_query": req.query,
        "raw_text_pages": pages,
    }
    if req.force_agent in ("extract", "risk", "redline", "qa"):
        state["next_agent"] = req.force_agent

    result = contract_graph.invoke(state)
    citations = result.get("citations") or []
    save_analysis(req.session_id, req.query, result["next_agent"], result["final_response"], citations)

    return {
        "session_id": req.session_id,
        "routed_to": result["next_agent"],
        "response": result["final_response"],
        "citations": citations
    }
