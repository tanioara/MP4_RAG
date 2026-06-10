import hashlib
import re
from collections import Counter
from sentence_transformers import SentenceTransformer
from .config import SPARSE_VOCAB_SIZE

_model = None

def get_model():
    global _model
    if _model is None:
        print("[embedder] Loading embedding model (first time only)...")
        _model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return _model

def embed_texts(texts: list[str], task_type: str = "retrieval_document") -> list[list[float]]:
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()

def embed_single(text: str, task_type: str = "retrieval_query") -> list[float]:
    return embed_texts([text])[0]

def _tokenize(text: str) -> list[str]:
    return re.findall(r'\b\w+\b', text.lower())

def make_sparse_vector(text: str) -> tuple[list[int], list[float]]:
    tokens = _tokenize(text)
    if not tokens:
        return [], []
    counts = Counter(tokens)
    total = len(tokens)
    bucket: dict[int, float] = {}
    for token, count in counts.items():
        idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % SPARSE_VOCAB_SIZE
        bucket[idx] = bucket.get(idx, 0.0) + count / total
    return list(bucket.keys()), list(bucket.values())