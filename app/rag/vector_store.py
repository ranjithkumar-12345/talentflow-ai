import numpy as np
import faiss
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import GEMINI_API_KEY

SAMPLE_BENCHMARKS = [
    (
        "GenAI Engineer Competency Benchmark: Must demonstrate production RAG architecture "
        "(chunking, vector retrieval with FAISS/ChromaDB), structured LLM outputs using Pydantic, "
        "REST API deployment via FastAPI, and automated evaluation metrics (faithfulness, latency)."
    ),
    (
        "HR Compliance & Fair Hiring Policy: Avoid age-coded terms like 'digital native' or "
        "'recent grad only'. Do not require a Master's degree unless legally mandated; prioritize "
        "demonstrated portfolio systems and equivalent practical experience."
    ),
    (
        "Backend & Systems Benchmark: Strong grasp of Python OOP, async endpoints, SQL schema "
        "design, Docker containerization, and unit testing with Pytest."
    ),
]

_embedder = None
_index = None


def _get_vector_index():
    global _embedder, _index
    if _index is None:
        _embedder = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=GEMINI_API_KEY,
        )
        vectors = np.array(_embedder.embed_documents(SAMPLE_BENCHMARKS), dtype="float32")
        faiss.normalize_L2(vectors)
        _index = faiss.IndexFlatIP(vectors.shape[1])
        _index.add(vectors)
    return _embedder, _index


def query_role_benchmarks(query_text: str, k: int = 2) -> str:
    embedder, index = _get_vector_index()
    q_vec = np.array([embedder.embed_query(query_text)], dtype="float32")
    faiss.normalize_L2(q_vec)
    _, indices = index.search(q_vec, k)
    docs = [SAMPLE_BENCHMARKS[i] for i in indices[0] if i != -1]
    return "\n---\n".join(docs)