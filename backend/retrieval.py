import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from langchain_qdrant import QdrantVectorStore
from main import get_embeddings
from hybrid_retrieval import hybrid_retrieve

k_val = int(os.getenv("RETRIEVAL_TOP_K", "10"))

def load_db(collection_name="rag_default"):
    from main import open_vectorstore
    return open_vectorstore(collection_name)

def retrieve_chunks(db, query, k=k_val):
    return hybrid_retrieve(db, query, k=k)

def build_context(results):
    parts = []
    for i, item in enumerate(results, start=1):
        if isinstance(item, (tuple, list)):
            doc = item[0]
            score = item[1] if len(item) > 1 else 0.0
        else:
            doc = item
            score = doc.metadata.get("rrf_score", 0.0) if hasattr(doc, "metadata") else 0.0

        source = doc.metadata.get("source", "unknown") if hasattr(doc, "metadata") else "unknown"
        score_val = round(float(score), 4) if isinstance(score, (int, float)) else 0.0
        content = getattr(doc, "page_content", str(doc))
        part = f"[Source {i} - {source} | score={score_val}]\n{content}"
        parts.append(part)

    return "\n\n".join(parts)
