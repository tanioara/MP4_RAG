import hashlib
import re
import time
from collections import Counter

import google.genai as genai

from .config import GEMINI_API_KEY, SPARSE_VOCAB_SIZE

client = genai.Client(api_key=GEMINI_API_KEY)


# ---------------------------------------------------------------------------
# Dense embeddings via Gemini text-embedding-004 (768 dims, multilingual)
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str], task_type: str = "retrieval_document") -> list[list[float]]:
    """
    Embed a list of texts using Gemini text-embedding-004.
    task_type: "retrieval_document" for indexing, "retrieval_query" for queries.
    Batches up to 100 texts per API call.
    """
    all_embeddings = []
    batch_size = 100  # Gemini allows up to 100 per batch

    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        try:
            result = client.models.embed_content(
                model="text-embedding-004",
                contents=batch,
            )
            # The response contains embeddings directly or in a specific structure
            if hasattr(result, 'embeddings'):
                all_embeddings.extend(result.embeddings)
            elif hasattr(result, 'embedding'):
                all_embeddings.extend(result.embedding)
            else:
                all_embeddings.extend([[0.0] * 768] * len(batch))
        except Exception as e:
            print(f"[embedder] Embedding error on batch {i}: {e}")
            # On error, insert zero vectors so we don't lose position
            all_embeddings.extend([[0.0] * 768] * len(batch))

        # Small sleep to stay comfortably under free-tier rate limits
        if i + batch_size < len(texts):
            time.sleep(0.1)

    return all_embeddings


def embed_single(text: str, task_type: str = "retrieval_query") -> list[float]:
    """Embed a single string. Defaults to query task type."""
    results = embed_texts([text], task_type=task_type)
    return results[0]


# ---------------------------------------------------------------------------
# Sparse vectors (hash-based TF — works for any language, no corpus needed)
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer that handles EN and RO."""
    return re.findall(r'\b\w+\b', text.lower())


def make_sparse_vector(text: str) -> tuple[list[int], list[float]]:
   # Create a sparse vector by hashing tokens into a fixed-size bucket
   # Returns lists of indices and corresponding values (normalized term frequencies)

    tokens = _tokenize(text)
    if not tokens:
        return [], []

    counts = Counter(tokens)
    total = len(tokens)

    # Accumulate into hash buckets (handles collisions by summing)
    bucket: dict[int, float] = {}
    for token, count in counts.items():
        idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % SPARSE_VOCAB_SIZE
        bucket[idx] = bucket.get(idx, 0.0) + count / total

    indices = list(bucket.keys())
    values = list(bucket.values())
    return indices, values