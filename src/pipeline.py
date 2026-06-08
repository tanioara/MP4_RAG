from .article_fetch import fetch_articles
from .chunker import chunk_article
from .embedder import embed_texts
from .vectorstore import article_exists, upsert_chunks


def run_ingestion() -> dict:
    """
    Full ingestion pipeline:
    1. Fetch articles from all RSS feeds
    2. Deduplicate (skip articles already in Qdrant)
    3. Chunk each new article
    4. Embed all chunks in batches
    5. Upsert into Qdrant
    """
    articles = fetch_articles()

    new_articles = [a for a in articles if not article_exists(a["id"])]
    print(f"[pipeline] {len(new_articles)} new articles (skipped {len(articles) - len(new_articles)} duplicates)")

    if not new_articles:
        return {"articles_found": len(articles), "articles_inserted": 0, "chunks_inserted": 0}

    # Chunk all new articles
    all_chunks = []
    for article in new_articles:
        all_chunks.extend(chunk_article(article))

    print(f"[pipeline] Created {len(all_chunks)} chunks from {len(new_articles)} articles")

    # Embed all chunks (batched inside embed_texts)
    texts = [chunk["text"] for chunk in all_chunks]
    dense_vectors = embed_texts(texts, task_type="retrieval_document")

    # Upsert into Qdrant
    upsert_chunks(all_chunks, dense_vectors)

    print(f"[pipeline] Done — inserted {len(all_chunks)} chunks")

    return {
        "articles_found":   len(articles),
        "articles_inserted": len(new_articles),
        "chunks_inserted":  len(all_chunks),
    }
