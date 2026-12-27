"""python -m eval.run  : retrieval, refusal, correctness, citation and groundedness metrics."""
import json
from app.ingest import load_chunks
from app.rag import answer
from app.retriever import Retriever

r = Retriever(load_chunks())
cases = json.load(open("eval/questions.json"))
pos = [c for c in cases if c["file"]]
neg = [c for c in cases if not c["file"]]
hit = mrr = correct = cite = grounded = 0
modes = set()
for c in pos:
    files = [h["file"] for h in r.search(c["q"])]
    if c["file"] in files:
        hit += 1
        mrr += 1 / (files.index(c["file"]) + 1)
    a = answer(r, c["q"])
    modes.add(a["mode"])
    ok = c["expect"].lower() in a["answer"].lower().replace("t + ", "t+")
    correct += ok
    cite += any(s["file"] == c["file"] for s in a["sources"])
    grounded += a["found"] and not a["unverified_numbers"]
    if not ok:
        print("MISS:", c["q"])
n = len(pos)
print(f"retrieval={r.mode} answers={sorted(modes)}")
print(f"hit@5={hit/n:.2f} MRR={mrr/n:.2f} correctness={correct/n:.2f} citation={cite/n:.2f} numeric_groundedness={grounded/n:.2f}")
print(f"refusal_accuracy={sum(not answer(r, c['q'])['found'] for c in neg)/len(neg):.2f}")
