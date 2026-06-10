import time
from datetime import datetime

import httpx
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------

st.set_page_config(
    page_title="NewsLens RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    .main {
        background-color: #f7f8fb;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero-card {
        background: linear-gradient(135deg, #111827, #1f2937);
        color: white;
        padding: 2rem;
        border-radius: 24px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.15);
    }

    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }

    .hero-subtitle {
        font-size: 1.1rem;
        color: #d1d5db;
        line-height: 1.6;
    }

    .metric-card {
        background: white;
        padding: 1.3rem;
        border-radius: 18px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 4px 16px rgba(0,0,0,0.04);
    }

    .answer-card {
        background: white;
        padding: 1.5rem;
        border-radius: 18px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 6px 20px rgba(0,0,0,0.05);
        line-height: 1.7;
        font-size: 1.05rem;
    }

    .source-card {
        background: #ffffff;
        padding: 1rem;
        border-radius: 14px;
        border-left: 5px solid #6366f1;
        margin-bottom: 0.8rem;
        box-shadow: 0 3px 12px rgba(0,0,0,0.04);
    }

    .pipeline-step {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 1rem;
        text-align: center;
        min-height: 145px;
        box-shadow: 0 3px 12px rgba(0,0,0,0.04);
    }

    .small-muted {
        color: #6b7280;
        font-size: 0.9rem;
    }

    .success-pill {
        display: inline-block;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        background: #dcfce7;
        color: #166534;
        font-weight: 700;
        font-size: 0.9rem;
    }

    .warning-pill {
        display: inline-block;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        background: #fef3c7;
        color: #92400e;
        font-weight: 700;
        font-size: 0.9rem;
    }

    .danger-pill {
        display: inline-block;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        background: #fee2e2;
        color: #991b1b;
        font-weight: 700;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# API helpers
# ---------------------------------------------------------

def get_api_url() -> str:
    return st.session_state.get("api_url", "http://localhost:8000")


def api_get(path: str):
    url = f"{get_api_url()}{path}"
    with httpx.Client(timeout=30.0) as client:
        response = client.get(url)
        response.raise_for_status()
        return response.json()


def api_post(path: str, payload: dict, timeout: float = 120.0):
    url = f"{get_api_url()}{path}"
    with httpx.Client(timeout=timeout) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


def check_backend():
    try:
        data = api_get("/health")
        return True, data
    except Exception as exc:
        return False, str(exc)


def get_stats():
    try:
        return api_get("/stats")
    except Exception as exc:
        return {"error": str(exc)}


def render_faithfulness(faithful):
    if faithful is True:
        st.markdown('<span class="success-pill">Grounded / Faithful</span>', unsafe_allow_html=True)
    elif faithful is False:
        st.markdown('<span class="danger-pill">Not fully grounded</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="warning-pill">Faithfulness unavailable</span>', unsafe_allow_html=True)


def render_sources(sources):
    if not sources:
        st.info("No sources returned for this answer.")
        return

    st.subheader("Sources used")
    for idx, source in enumerate(sources, start=1):
        title = source.get("title", "Untitled")
        url = source.get("url", "")
        outlet = source.get("source", "Unknown source")
        lang = source.get("lang", "unknown")

        st.markdown(
            f"""
            <div class="source-card">
                <strong>[{idx}] {title}</strong><br>
                <span class="small-muted">Source: {outlet} | Language: {lang}</span><br>
                <a href="{url}" target="_blank">Open article</a>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:
    st.title("🧠 NewsLens")
    st.caption("RAG + Vector Database News Assistant")

    api_url = st.text_input(
        "Backend API URL",
        value=st.session_state.get("api_url", "http://localhost:8000"),
        help="FastAPI backend address.",
    )
    st.session_state["api_url"] = api_url.rstrip("/")

    st.divider()

    backend_ok, backend_info = check_backend()

    if backend_ok:
        st.success("Backend is online")
    else:
        st.error("Backend is offline")
        st.caption(str(backend_info))

    if st.button("Refresh status"):
        st.rerun()

    st.divider()

    st.caption("Run order:")
    st.code(
        "1. Docker Qdrant\n"
        "2. FastAPI backend\n"
        "3. Streamlit frontend",
        language="text",
    )


# ---------------------------------------------------------
# Hero
# ---------------------------------------------------------

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">NewsLens RAG Dashboard</div>
        <div class="hero-subtitle">
            Ask questions about recent news, check claims, inspect retrieved sources,
            and demonstrate how Retrieval-Augmented Generation works with a Qdrant vector database.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Tabs
# ---------------------------------------------------------

tab_dashboard, tab_query, tab_claim, tab_pipeline, tab_admin = st.tabs(
    [
        "📊 Dashboard",
        "💬 Ask NewsLens",
        "🧾 Claim Checker",
        "🧩 RAG Pipeline",
        "⚙️ Admin",
    ]
)


# ---------------------------------------------------------
# Dashboard
# ---------------------------------------------------------

with tab_dashboard:
    st.header("System overview")

    stats = get_stats()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Backend", "Online" if backend_ok else "Offline")

    with col2:
        st.metric("Collection", "news")

    with col3:
        if "points_count" in stats:
            st.metric("Stored chunks", stats.get("points_count", 0))
        else:
            st.metric("Stored chunks", "N/A")

    with col4:
        st.metric("Vector DB", "Qdrant")

    st.divider()

    st.subheader("Current database status")

    if "error" in stats:
        st.error(stats["error"])
    else:
        st.json(stats)

    st.divider()

    st.subheader("What this app does")

    st.write(
        """
        NewsLens collects articles from RSS feeds and NewsAPI, splits them into chunks,
        transforms those chunks into vectors, stores them in Qdrant, and uses them later
        to answer user questions with source-based context.
        """
    )

    st.info(
        "This is not a normal chatbot. It searches the vector database first, retrieves relevant article chunks, "
        "then asks Gemini to answer using that context."
    )


# ---------------------------------------------------------
# Query
# ---------------------------------------------------------

with tab_query:
    st.header("Ask a question about the news")

    with st.form("query_form"):
        query_text = st.text_area(
            "Your question",
            placeholder="Example: What are the main recent technology news?",
            height=120,
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            lang_choice = st.selectbox(
                "Language filter",
                options=["All", "English", "Romanian"],
            )

        with col2:
            top_k = st.slider("Number of final chunks", min_value=1, max_value=10, value=5)

        with col3:
            use_hyde = st.toggle("Use HyDE", value=True)

        source_filter = st.text_input(
            "Optional source filter",
            placeholder="Example: BBC News, Digi24, TechCrunch",
        )

        submitted = st.form_submit_button("Ask NewsLens", use_container_width=True)

    if submitted:
        if not query_text.strip():
            st.warning("Please write a question first.")
        else:
            lang_map = {
                "All": None,
                "English": "en",
                "Romanian": "ro",
            }

            payload = {
                "query": query_text.strip(),
                "lang": lang_map[lang_choice],
                "source": source_filter.strip() or None,
                "top_k": top_k,
                "use_hyde": use_hyde,
            }

            with st.spinner("Searching Qdrant, re-ranking results, and generating answer..."):
                try:
                    result = api_post("/query", payload, timeout=180.0)

                    st.subheader("Answer")
                    st.markdown(
                        f"""
                        <div class="answer-card">
                            {result.get("answer", "").replace(chr(10), "<br>")}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.divider()

                    col_a, col_b = st.columns([1, 2])

                    with col_a:
                        st.subheader("Faithfulness")
                        render_faithfulness(result.get("faithful"))

                    with col_b:
                        st.subheader("Explanation")
                        reason = result.get("faith_reason") or "No explanation returned."
                        st.write(reason)

                    st.caption(f"HyDE used: {result.get('hyde_used')}")

                    st.divider()
                    render_sources(result.get("sources", []))

                except httpx.HTTPStatusError as exc:
                    st.error(f"Backend returned error {exc.response.status_code}")
                    st.code(exc.response.text)
                except Exception as exc:
                    st.error("Could not contact backend.")
                    st.code(str(exc))


# ---------------------------------------------------------
# Claim checker
# ---------------------------------------------------------

with tab_claim:
    st.header("Claim checker")

    st.write(
        """
        Use this to check how a claim is covered in the stored news sources.
        The backend searches English and Romanian sources separately.
        """
    )

    with st.form("claim_form"):
        claim_text = st.text_area(
            "Claim to check",
            placeholder="Example: A major AI company released a new model this week.",
            height=100,
        )

        claim_submitted = st.form_submit_button("Check claim", use_container_width=True)

    if claim_submitted:
        if not claim_text.strip():
            st.warning("Please write a claim first.")
        else:
            payload = {"claim": claim_text.strip()}

            with st.spinner("Checking claim across English and Romanian sources..."):
                try:
                    result = api_post("/claim", payload, timeout=180.0)

                    st.subheader("Claim")
                    st.info(result.get("claim"))

                    english = result.get("english_coverage", {})
                    romanian = result.get("romanian_coverage", {})

                    col_en, col_ro = st.columns(2)

                    with col_en:
                        st.markdown("### English coverage")
                        st.markdown(
                            f"""
                            <div class="answer-card">
                                {english.get("answer", "").replace(chr(10), "<br>")}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.write("Faithfulness:")
                        render_faithfulness(english.get("faithful"))

                    with col_ro:
                        st.markdown("### Romanian coverage")
                        st.markdown(
                            f"""
                            <div class="answer-card">
                                {romanian.get("answer", "").replace(chr(10), "<br>")}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.write("Faithfulness:")
                        render_faithfulness(romanian.get("faithful"))

                except httpx.HTTPStatusError as exc:
                    st.error(f"Backend returned error {exc.response.status_code}")
                    st.code(exc.response.text)
                except Exception as exc:
                    st.error("Could not contact backend.")
                    st.code(str(exc))


# ---------------------------------------------------------
# Pipeline
# ---------------------------------------------------------

with tab_pipeline:
    st.header("How the RAG pipeline works")

    steps = [
        (
            "1",
            "News ingestion",
            "RSS feeds and NewsAPI are used to collect recent articles.",
            "📰",
        ),
        (
            "2",
            "Chunking",
            "Long articles are split into smaller text chunks with overlap.",
            "✂️",
        ),
        (
            "3",
            "Embeddings",
            "Each chunk is transformed into a dense vector representation.",
            "🧬",
        ),
        (
            "4",
            "Sparse vector",
            "Keywords are also transformed into a sparse vector for hybrid search.",
            "🔎",
        ),
        (
            "5",
            "Qdrant",
            "Dense and sparse vectors are stored in the Qdrant vector database.",
            "🗄️",
        ),
        (
            "6",
            "Hybrid search",
            "The app combines semantic search and keyword-style search using RRF fusion.",
            "⚡",
        ),
        (
            "7",
            "Re-ranking",
            "A CrossEncoder re-ranks retrieved chunks for better relevance.",
            "🏆",
        ),
        (
            "8",
            "Gemini answer",
            "Gemini receives the best chunks and generates a cited answer.",
            "✨",
        ),
        (
            "9",
            "Faithfulness check",
            "The answer is checked to see if it is grounded in the retrieved context.",
            "✅",
        ),
    ]

    for row_start in range(0, len(steps), 3):
        cols = st.columns(3)
        for col, step in zip(cols, steps[row_start:row_start + 3]):
            number, title, description, icon = step
            with col:
                st.markdown(
                    f"""
                    <div class="pipeline-step">
                        <div style="font-size: 2rem;">{icon}</div>
                        <h4>{number}. {title}</h4>
                        <p class="small-muted">{description}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()

    st.subheader("Why this demonstrates RAG + Vector Database")

    st.write(
        """
        The important part is that the model does not answer directly from its general knowledge.
        First, the app retrieves relevant chunks from Qdrant. Then, Gemini receives those chunks
        as context and produces an answer with citations.
        """
    )


# ---------------------------------------------------------
# Admin
# ---------------------------------------------------------

with tab_admin:
    st.header("Admin panel")

    st.warning(
        "Manual sync may take time because the app fetches articles, chunks them, embeds them, "
        "and stores them in Qdrant."
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Run manual sync", use_container_width=True):
            with st.spinner("Running ingestion pipeline..."):
                try:
                    result = api_post("/admin/sync", {}, timeout=300.0)
                    st.success("Sync completed.")
                    st.json(result)
                except httpx.HTTPStatusError as exc:
                    st.error(f"Backend returned error {exc.response.status_code}")
                    st.code(exc.response.text)
                except Exception as exc:
                    st.error("Could not run sync.")
                    st.code(str(exc))

    with col2:
        if st.button("Load database stats", use_container_width=True):
            st.json(get_stats())

    st.divider()

    st.subheader("Useful local URLs")

    st.code(
        "FastAPI docs: http://localhost:8000/docs\n"
        "Qdrant:       http://localhost:6333\n"
        "Frontend:     http://localhost:8501",
        language="text",
    )

    st.subheader("Demo checklist")

    demo_steps = pd.DataFrame(
        [
            {"Step": "1", "What to show": "Backend health", "Where": "Dashboard"},
            {"Step": "2", "What to show": "Qdrant stored chunks", "Where": "Dashboard / Admin"},
            {"Step": "3", "What to show": "Ask a news question", "Where": "Ask NewsLens"},
            {"Step": "4", "What to show": "Sources and citations", "Where": "Ask NewsLens"},
            {"Step": "5", "What to show": "Faithfulness check", "Where": "Ask NewsLens"},
            {"Step": "6", "What to show": "Claim checker EN/RO", "Where": "Claim Checker"},
            {"Step": "7", "What to show": "RAG pipeline explanation", "Where": "RAG Pipeline"},
        ]
    )

    st.dataframe(demo_steps, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.divider()
st.caption(
    f"NewsLens RAG Dashboard | Last UI refresh: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
)