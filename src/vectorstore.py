import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Fusion,
    FusionQuery,
    PointStruct,
    Prefetch,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from .config import COLLECTION_NAME, EMBEDDING_DIM, QDRANT_HOST, QDRANT_PORT

client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def ensure_collection() -> None:
    """Create the collection if it doesn't already exist."""
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        print(f"[vectorstore] Collection '{COLLECTION_NAME}' already exists")
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(index=SparseIndexParams(on_disk=False))
        },
    )
    print(f"[vectorstore] Created collection '{COLLECTION_NAME}'")


def article_exists(article_id: str) -> bool:
    """Check if any chunk for this article is already stored."""
    results = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter={"must": [{"key": "article_id", "match": {"value": article_id}}]},
        limit=1,
        with_payload=False,
        with_vectors=False,
    )
    return len(results[0]) > 0


def upsert_chunks(chunks: list[dict], dense_vectors: list[list[float]]) -> None:
    """
    Upsert a list of chunks with their dense + sparse vectors.
    chunks and dense_vectors must be the same length and in the same order.

    We send data to Qdrant in smaller batches because sending thousands of
    chunks in one request can break the local Docker/Windows connection.
    """
    from .embedder import make_sparse_vector

    points = []

    for chunk, dense in zip(chunks, dense_vectors):
        sparse_indices, sparse_values = make_sparse_vector(chunk["text"])

        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["chunk_id"])),
                vector={
                    "dense": dense,
                    "sparse": SparseVector(
                        indices=sparse_indices,
                        values=sparse_values,
                    ),
                },
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "article_id": chunk["article_id"],
                    "text": chunk["text"],
                    "title": chunk["title"],
                    "url": chunk["url"],
                    "source": chunk["source"],
                    "lang": chunk["lang"],
                    "published": chunk["published"],
                    "chunk_index": chunk["chunk_index"],
                },
            )
        )

    batch_size = 50

    for start in range(0, len(points), batch_size):
        batch = points[start:start + batch_size]

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch,
            wait=True,
            timeout=60,
        )

        print(f"[vectorstore] Upserted {start + len(batch)}/{len(points)} chunks")

def hybrid_search(
    dense_vector: list[float],
    sparse_indices: list[int],
    sparse_values: list[float],
    limit: int = 20,
    lang_filter: str | None = None,
    source_filter: str | None = None,
) -> list[dict]:
    """
    Hybrid search using RRF fusion of dense + sparse results.
    Returns a list of payload dicts (the stored chunk metadata + text).
    """
    # Build optional metadata filters
    must_conditions = []
    if lang_filter:
        must_conditions.append({"key": "lang", "match": {"value": lang_filter}})
    if source_filter:
        must_conditions.append({"key": "source", "match": {"value": source_filter}})

    query_filter = {"must": must_conditions} if must_conditions else None

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(query=dense_vector, using="dense", limit=limit),
            Prefetch(
                query=SparseVector(indices=sparse_indices, values=sparse_values),
                using="sparse",
                limit=limit,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=limit,
        with_payload=True,
        query_filter=query_filter,
    )

    return [point.payload for point in results.points]


def collection_stats() -> dict:
    try:
        info = client.get_collection(COLLECTION_NAME)

        return {
            "collection_name": COLLECTION_NAME,
            "points_count": getattr(info, "points_count", None),
            "vectors_count": getattr(info, "vectors_count", None),
            "indexed_vectors_count": getattr(info, "indexed_vectors_count", None),
            "status": str(getattr(info, "status", "unknown")),
        }

    except Exception as e:
        return {
            "collection_name": COLLECTION_NAME,
            "points_count": None,
            "vectors_count": None,
            "indexed_vectors_count": None,
            "status": "error",
            "error": str(e),
        }