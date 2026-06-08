import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

COLLECTION_NAME = "news"
EMBEDDING_DIM = 768   # text-embedding-004 outputs 768 dimensions
SPARSE_VOCAB_SIZE = 50000  # hash space for sparse vectors

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")