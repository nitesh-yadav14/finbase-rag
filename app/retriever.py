"""Hybrid retrieval: dense (bge-small + FAISS) and BM25, fused with Reciprocal Rank Fusion."""
import logging, os, re
from rank_bm25 import BM25Okapi

STOP = set("a an the is are was be to of on in for and or if i my me do does can how what when which will with "
           "it its this that there any get much many from at by about finbase you your please tell".split())

def tokens(s):
    words = re.findall(r"[a-z0-9]+", s.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOP]

class Retriever:
    def __init__(self, chunks, dense=None):
        self.chunks = chunks
        docs = [tokens(c["doc"] + " " + c["text"]) for c in chunks]
        self.bm25, self.sets = BM25Okapi(docs), [set(d) for d in docs]
        self.model = self.index = None
        if dense is None:
            dense = os.getenv("USE_DENSE", "1") == "1"
        if dense:
            try:
                import faiss, numpy as np
                from fastembed import TextEmbedding
                self.model = TextEmbedding(os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
                vecs = np.array(list(self.model.embed([c["doc"] + "\n" + c["text"] for c in chunks], batch_size=16)), dtype="float32")
                faiss.normalize_L2(vecs)
                self.index = faiss.IndexFlatIP(vecs.shape[1])
                self.index.add(vecs)
            except Exception as e:
                logging.warning("Dense retrieval unavailable, using BM25 only: %s", e)
                self.model = None

    @property
    def mode(self):
        return "hybrid" if self.model else "bm25"

    def search(self, query, k=5):
        q = tokens(query)
        scores = self.bm25.get_scores(q)
        sparse = [i for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:20] if scores[i] > 0]
        ranks, sims = [sparse], {}
        if self.model:
            import faiss, numpy as np
            v = np.array(list(self.model.query_embed(query)), dtype="float32")
            faiss.normalize_L2(v)
            s, ids = self.index.search(v, 20)
            sims = dict(zip(ids[0].tolist(), s[0].tolist()))
            ranks.append(ids[0].tolist())
        fused = {}
        for ranking in ranks:
            for r, i in enumerate(ranking):
                fused[i] = fused.get(i, 0) + 1 / (60 + r)
        hits = []
        for i in sorted(fused, key=lambda i: -fused[i])[:k]:
            # relevance in [0,1]: best of IDF-weighted term coverage and cosine similarity
            idf = {t: self.bm25.idf.get(t, 6.0) for t in set(q)}
            cover = sum(w for t, w in idf.items() if t in self.sets[i]) / (sum(idf.values()) or 1)
            hits.append({**self.chunks[i], "cover": round(cover, 3), "cosine": round(float(sims.get(i, 0)), 3)})
        return hits

    def relevant(self, hits):
        return any(h["cover"] >= float(os.getenv("MIN_COVER", "0.45")) or
                   h["cosine"] >= float(os.getenv("MIN_COSINE", "0.68")) for h in hits)
