from app.ingest import load_chunks
from app.rag import NOT_FOUND, answer, standalone
from app.retriever import Retriever

chunks = load_chunks()
r = Retriever(chunks, dense=False)

def test_cleaning_and_dedup():
    text = " ".join(c["text"] for c in chunks)
    assert "\u25a0" not in text and "₹" in text
    assert sum("break my Fixed Deposit before maturity" in c["section"] for c in chunks) == 1

def test_refuses_off_topic():
    assert answer(r, "Who won the football world cup?")["answer"] == NOT_FOUND

def test_follow_up_uses_history():
    assert "Luxe" in standalone("and the annual fee?", ["Tell me about the Luxe card"])
