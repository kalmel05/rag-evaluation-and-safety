from dataclasses import dataclass
from collections import Counter
from pathlib import Path
import json
import math
import re

@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    text: str

@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

def load_chunks(path: Path, size: int = 80, overlap: int = 15):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size.")
    chunks = []
    ids = set()
    for row in json.loads(path.read_text(encoding="utf-8")):
        if row["id"] in ids:
            raise ValueError("Duplicate document ID.")
        ids.add(row["id"])
        words = row["text"].split()
        for start in range(0, len(words), size - overlap):
            part = words[start:start + size]
            chunks.append(Chunk(f'{row["id"]}:{start}', row["id"], " ".join(part)))
            if start + size >= len(words):
                break
    if not chunks:
        raise ValueError("No chunks to index.")
    return chunks

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

class BM25Retriever:
    """Dependency-free lexical baseline; not a dense embedding model."""
    name = "bm25"
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.counts = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg = sum(self.lengths) / len(chunks)
        self.df = Counter(t for c in self.counts for t in c)
        self.k1, self.b = k1, b
    def search(self, query, k=3):
        if k < 1:
            raise ValueError("k must be positive.")
        scores = []
        for i, counts in enumerate(self.counts):
            score = 0.0
            for term in set(tokenize(query)):
                freq = counts[term]
                df = self.df[term]
                idf = math.log(1 + (len(self.chunks)-df+0.5)/(df+0.5))
                denom = freq + self.k1*(1-self.b+self.b*self.lengths[i]/self.avg)
                if freq:
                    score += idf*freq*(self.k1+1)/denom
            if score > 0:
                scores.append(Hit(self.chunks[i], score))
        return sorted(scores, key=lambda h: (-h.score,h.chunk.id))[:k]

class DenseRetriever:
    """Normalized MiniLM vectors; exact cosine similarity via FAISS IndexFlatIP."""
    name = "dense-faiss"
    def __init__(self, chunks, model_name="sentence-transformers/all-MiniLM-L6-v2", encoder=None):
        import faiss
        import numpy as np
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(model_name)
        self.model_name, self.chunks, self.encoder = model_name, chunks, encoder
        matrix = np.ascontiguousarray(encoder.encode([c.text for c in chunks], normalize_embeddings=True), dtype=np.float32)
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)
    def search(self, query, k=3):
        import numpy as np
        if k < 1:
            raise ValueError("k must be positive.")
        vector = np.ascontiguousarray(self.encoder.encode([query], normalize_embeddings=True), dtype=np.float32)
        scores, ids = self.index.search(vector, min(k, len(self.chunks)))
        return [Hit(self.chunks[int(i)],float(s)) for s,i in zip(scores[0],ids[0]) if i >= 0]

def make_retriever(name, chunks):
    return DenseRetriever(chunks) if name == "dense" else BM25Retriever(chunks)
