from contextlib import asynccontextmanager

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .pipeline import run_ingestion
from .rag import ask
from .vectorstore import collection_stats, ensure_collection


scheduler = AsyncIOScheduler()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("[main] Starting NewsLens...")
    ensure_collection()

    # Run ingestion immediately on startup so DB isn't empty
    print("[main] Running initial ingestion...")
    result = run_ingestion()
    print(f"[main] Initial ingestion: {result}")

    # Schedule daily re-ingestion
    scheduler.add_job(run_ingestion, "interval", hours=24, id="daily_sync")
    scheduler.start()

    yield

    # Shutdown
    scheduler.shutdown()


app = FastAPI(title="NewsLens", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class SourceInfo(BaseModel):
    title: str
    url: str
    source: str
    lang: str


class QueryRequest(BaseModel):
    query: str
    lang: str | None = None       # "en" or "ro" — filters results by language
    source: str | None = None     # e.g. "BBC News" — filters by outlet
    top_k: int = 5
    use_hyde: bool = True


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
    faithful: bool | None
    faith_reason: str = ""
    hyde_used: bool


class ClaimRequest(BaseModel):
    claim: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats():
    """Show how many chunks are in the database."""
    return collection_stats()


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """Ask a natural language question against the news database."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    result = ask(
        query=req.query,
        lang_filter=req.lang,
        source_filter=req.source,
        top_k=req.top_k,
        use_hyde=req.use_hyde,
    )
    return result


@app.post("/claim")
def check_claim(req: ClaimRequest):
    """
    Claim tracker: given a claim, find articles that confirm or contradict it
    across English and Romanian sources separately.
    """
    if not req.claim.strip():
        raise HTTPException(status_code=400, detail="Claim cannot be empty")

    # Run the same claim against EN and RO sources independently
    en_result = ask(query=req.claim, lang_filter="en", top_k=3, use_hyde=True)
    ro_result = ask(query=req.claim, lang_filter="ro", top_k=3, use_hyde=True)

    return {
        "claim": req.claim,
        "english_coverage": {
            "answer":  en_result["answer"],
            "sources": en_result["sources"],
            "faithful": en_result["faithful"],
        },
        "romanian_coverage": {
            "answer":  ro_result["answer"],
            "sources": ro_result["sources"],
            "faithful": ro_result["faithful"],
        },
    }


@app.post("/admin/sync")
def manual_sync():
    """Manually trigger a news ingestion — useful during development."""
    result = run_ingestion()
    return result
