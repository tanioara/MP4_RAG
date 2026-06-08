import google.genai as genai
from sentence_transformers import CrossEncoder

from .config import GEMINI_API_KEY
from .embedder import embed_single, make_sparse_vector
from .vectorstore import hybrid_search
import time
from google.genai import errors

client = genai.Client(api_key=GEMINI_API_KEY)

# Multilingual cross-encoder for re-ranking (supports EN + RO and many others)
_reranker = None

def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        print("[rag] Loading re-ranker model (first time only)...")
        _reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    return _reranker


# ---------------------------------------------------------------------------
# Step 1 — HyDE: generate a hypothetical answer to embed instead of the query
# ---------------------------------------------------------------------------

def generate_hypothetical_answer(query: str) -> str:
    """
    HyDE: ask Gemini to write a short hypothetical news paragraph that would
    answer the query. We embed THIS instead of the raw query — it retrieves
    much more relevant chunks.
    """
    prompt = (
    "Write one short sentence (max 20 words) that would directly answer: "
    f"{query}")
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
        )
        # Handle different response structures
        if hasattr(response, 'text'):
            return response.text.strip()
        elif hasattr(response, 'candidates') and response.candidates:
            return response.candidates[0].content.parts[0].text.strip()
        else:
            return query  # graceful fallback
    except Exception as e:
        print(f"[rag] HyDE failed, falling back to raw query: {e}")
        return query  # graceful fallback


# ---------------------------------------------------------------------------
# Step 2 — Re-rank with cross-encoder
# ---------------------------------------------------------------------------

def rerank(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """
    Score (query, chunk_text) pairs with a cross-encoder and return top_k.
    Much more precise than cosine similarity alone.
    """
    if not chunks:
        return []

    reranker = get_reranker()
    pairs = [(query, chunk["text"]) for chunk in chunks]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in ranked[:top_k]]


# ---------------------------------------------------------------------------
# Step 3 — Build the prompt
# ---------------------------------------------------------------------------

def build_prompt(query: str, chunks: list[dict]) -> str:
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        context_blocks.append(
            f"[{i}] Source: {chunk['source']} | {chunk['published'][:10]}\n"
            f"Title: {chunk['title']}\n"
            f"{chunk['text']}"
        )

    context = "\n\n---\n\n".join(context_blocks)

    return f"""You are a news assistant. Answer the user's question using ONLY the provided context.
Cite sources using their bracket numbers like [1], [2].
If the context does not contain enough information to answer, say so clearly.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""


# ---------------------------------------------------------------------------
# Step 4 — Generate answer with Gemini
# ---------------------------------------------------------------------------

def generate_answer(prompt, retries=3, delay=5):
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=prompt,
            )
            return response.text
            
        except errors.ClientError as e:
            # Check if it's a rate limit error
            if e.code == 429:
                print(f"Rate limit hit! Attempt {attempt + 1}/{retries}. Sleeping for {delay}s...")
                time.sleep(delay)
                # Double the wait time for the next attempt (exponential backoff)
                delay *= 2 
            else:
                # If it's a different error (400, 403, etc.), raise it immediately
                raise e
                
    # If we run out of retries, raise an exception that FastAPI can handle gracefully
    raise Exception("Failed to generate answer after multiple retries due to rate limits.")

# ---------------------------------------------------------------------------
# Step 5 — Faithfulness check
# ---------------------------------------------------------------------------

def check_faithfulness(answer: str, chunks: list[dict]) -> dict:
    """
    Ask Gemini to verify whether the answer is grounded in the provided context.
    Returns {"faithful": bool, "reason": str}.
    """
    context = "\n\n".join(chunk["text"] for chunk in chunks)

    prompt = f"""Given the following context and answer, determine if the answer is fully grounded 
in the context (does not add facts not present in the context).

CONTEXT:
{context}

ANSWER:
{answer}

Reply in this exact format:
FAITHFUL: yes or no
REASON: one sentence explanation"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
        )
        if hasattr(response, 'text'):
            text = response.text.strip()
        elif hasattr(response, 'candidates') and response.candidates:
            text = response.candidates[0].content.parts[0].text.strip()
        else:
            text = ""

        faithful = "FAITHFUL: yes" in text.lower()
        reason_line = next((l for l in text.splitlines() if l.lower().startswith("reason:")), "")
        reason = reason_line.split(":", 1)[-1].strip() if reason_line else ""

        return {"faithful": faithful, "reason": reason}
    except Exception as e:
        print(f"[rag] Faithfulness check failed: {e}")
        return {"faithful": None, "reason": "check unavailable"}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def ask(
    query: str,
    lang_filter: str | None = None,
    source_filter: str | None = None,
    top_k: int = 5,
    use_hyde: bool = True,
) -> dict:
    """
    Full RAG pipeline:
    1. HyDE  → generate hypothetical answer
    2. Embed → dense + sparse vectors
    3. Search → hybrid search in Qdrant
    4. Rerank → cross-encoder top-k
    5. Generate → Gemini answer
    6. Faithfulness → grounding check
    """

    # 1. HyDE
    search_text = generate_hypothetical_answer(query) if use_hyde else query

    # 2. Embed
    dense = embed_single(search_text, task_type="retrieval_query")
    sparse_indices, sparse_values = make_sparse_vector(search_text)

    # 3. Hybrid search (fetch more than top_k so re-ranker has room to work)
    raw_chunks = hybrid_search(
        dense_vector=dense,
        sparse_indices=sparse_indices,
        sparse_values=sparse_values,
        limit=20,
        lang_filter=lang_filter,
        source_filter=source_filter,
    )

    if not raw_chunks:
        return {
            "answer":      "No relevant articles found for this query.",
            "sources":     [],
            "faithful":    None,
            "hyde_used":   use_hyde,
        }

    # 4. Re-rank
    top_chunks = rerank(query, raw_chunks, top_k=top_k)

    # 5. Generate
    prompt = build_prompt(query, top_chunks)
    answer = generate_answer(prompt)

    # 6. Faithfulness
    faith = check_faithfulness(answer, top_chunks)

    return {
        "answer":    answer,
        "sources":   [
            {"title": c["title"], "url": c["url"], "source": c["source"], "lang": c["lang"]}
            for c in top_chunks
        ],
        "faithful":  faith["faithful"],
        "faith_reason": faith["reason"],
        "hyde_used": use_hyde,
    }
