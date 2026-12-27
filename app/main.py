import logging, time
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .ingest import load_chunks
from .rag import answer
from .retriever import Retriever

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="FinBase Support Assistant")
retriever = Retriever(load_chunks())

class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    history: list[str] = Field(default_factory=list, max_length=10)

@app.post("/api/ask")
def ask(body: Ask):
    start = time.time()
    result = answer(retriever, body.question, body.history)
    logging.info("mode=%s found=%s ms=%d", result["mode"], result["found"], (time.time() - start) * 1000)
    return result

@app.get("/api/health")
def health():
    return {"chunks": len(retriever.chunks), "retrieval": retriever.mode}

@app.get("/")
def home():
    return FileResponse("static/index.html")
