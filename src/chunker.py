import re


CHUNK_SIZE = 300      # target tokens per chunk (approx — we use words as proxy)
CHUNK_OVERLAP = 50   # words of overlap between chunks


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences. Works for both English and Romanian."""
    # split on . ! ? followed by space or end of string
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:

    # sentence-aware chunking with overlap
   
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    chunks = []
    current_words = []
    current_size = 0

    for sentence in sentences:
        words = sentence.split()
        word_count = len(words)

        # If adding this sentence exceeds chunk size, flush current chunk
        if current_size + word_count > chunk_size and current_words:
            chunks.append(" ".join(current_words))
            # Keep last `overlap` words for context continuity
            overlap_words = current_words[-overlap:] if len(current_words) > overlap else current_words
            current_words = overlap_words[:]
            current_size = len(current_words)

        current_words.extend(words)
        current_size += word_count

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def chunk_article(article: dict) -> list[dict]:
    # split into chunks and create metadata for each chunk
    chunks_text = chunk_text(article["content"])

    return [
        {
            "chunk_id":   f"{article['id']}_{i}",
            "article_id": article["id"],
            "text":       chunk,
            "title":      article["title"],
            "url":        article["url"],
            "source":     article["source"],
            "lang":       article["lang"],
            "published":  article["published"],
            "chunk_index": i,
            "total_chunks": len(chunks_text),
        }
        for i, chunk in enumerate(chunks_text)
    ]