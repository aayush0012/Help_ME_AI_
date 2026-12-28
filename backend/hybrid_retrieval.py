import os
import re
import time
from collections import deque
from threading import Lock

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from query_rewriting import generate_conceptual_expansions, rewrite_reason, rewrite_threshold, vocabulary_hints

ENGLISH_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "how", "what", "which", "who", "whom", "this", "that", "these", "those", "and", "but", "or",
    "because", "as", "until", "while", "of", "can", "could", "will", "would", "should", "why"
}

def tokenize_text(text: str) -> list[str]:
    if not text:
        return []
    tokens = re.findall(r"\b\w+\b", text.lower())
    filtered = [t for t in tokens if t not in ENGLISH_STOPWORDS]
    return filtered if filtered else tokens

def get_all_documents(vectorstore) -> list[Document]:
    try:
        client = vectorstore.client
        collection_name = vectorstore.collection_name

        documents = []
        next_offset = None
        while True:
            points, next_offset = client.scroll(
                collection_name=collection_name,
                limit=100,
                offset=next_offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                documents.append(Document(
                    page_content=payload.get("page_content", ""),
                    metadata=payload.get("metadata", {}),
                ))
            if next_offset is None:
                break
        return documents
    except Exception as e:
        print(f"Error fetching all documents from Qdrant: {e}")
        return []

_bm25_cache = {}
_hybrid_cache = {}
_cache_lock = Lock()
CACHE_SECONDS = 600


def _cached(cache, key):
    with _cache_lock:
        entry = cache.get(key)
        if entry is None:
            return None
        expires, value = entry
        if expires <= time.monotonic():
            del cache[key]
            return None
        return value


def _remember(cache, key, value, limit):
    # FIFO bounds retained collections and query results across browser sessions.
    with _cache_lock:
        cache.pop(key, None)
        if len(cache) >= limit:
            del cache[next(iter(cache))]
        cache[key] = (time.monotonic() + CACHE_SECONDS, value)

def get_bm25_index(vectorstore, force_refresh: bool = False):
    collection_name = getattr(vectorstore, "collection_name", "rag_default")
    cached = _cached(_bm25_cache, collection_name)
    if cached is not None and not force_refresh:
        return cached

    all_docs = get_all_documents(vectorstore)
    if not all_docs:
        return None, []

    tokenized_corpus = [tokenize_text(doc.page_content) for doc in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    _remember(_bm25_cache, collection_name, (bm25, all_docs), limit=1)
    return bm25, all_docs

def clear_bm25_cache(collection_name: str = None):
    with _cache_lock:
        if collection_name:
            _bm25_cache.pop(collection_name, None)
        else:
            _bm25_cache.clear()
        _hybrid_cache.clear()

def doc_key(doc):
    return (doc.metadata.get("source"), doc.metadata.get("chunk_index"), doc.page_content)


def _search_once(vectorstore, query, k, bm25, all_docs, dense_candidates, bm25_candidates,
                 dense_weight, bm25_weight, timings):
    """Run identical retrieval for the original and every additional question."""
    # 1. Dense Vector Search
    dense_k = max(dense_candidates, k)
    t_embed_start = time.perf_counter()
    try:
        embedding = getattr(vectorstore, "embeddings", None) or getattr(vectorstore, "embedding", None)
        if hasattr(embedding, "embed_query") and hasattr(vectorstore, "similarity_search_by_vector_with_score"):
            query_vector = embedding.embed_query(query)
            timings["query_embed_ms"] = round((time.perf_counter() - t_embed_start) * 1000, 2)
            t_qdrant_start = time.perf_counter()
            dense_results = vectorstore.similarity_search_by_vector_with_score(query_vector, k=dense_k)
            t_qdrant_end = time.perf_counter()
            timings["qdrant_network_ms"] = round((t_qdrant_end - t_qdrant_start) * 1000, 2)
        else:
            dense_results = vectorstore.similarity_search_with_score(query, k=dense_k)
            t_qdrant_end = time.perf_counter()
            timings["query_embed_ms"] = 0.0
            timings["qdrant_network_ms"] = round((t_qdrant_end - t_embed_start) * 1000, 2)
    except Exception as e:
        timings["dense_error"] = type(e).__name__
        dense_results = []
        t_qdrant_end = time.perf_counter()
        timings["query_embed_ms"] = 0.0
        timings["qdrant_network_ms"] = 0.0
    timings["dense_search_ms"] = round((t_qdrant_end - t_embed_start) * 1000, 2)

    dense_docs = [doc for doc, _ in dense_results]

    # 2. Sparse BM25 Keyword Search
    t_sparse_start = time.perf_counter()
    sparse_docs = []
    sparse_k = max(bm25_candidates, k)
    if bm25 and all_docs:
        tokenized_query = tokenize_text(query)
        if tokenized_query:
            bm25_scores = bm25.get_scores(tokenized_query)
            doc_scores = list(zip(all_docs, bm25_scores))
            relevant_doc_scores = [ds for ds in doc_scores if ds[1] > 0]
            relevant_doc_scores.sort(key=lambda x: x[1], reverse=True)
            sparse_docs = [doc for doc, _ in relevant_doc_scores[:sparse_k]]
    t_sparse_end = time.perf_counter()
    timings["sparse_search_ms"] = round((t_sparse_end - t_sparse_start) * 1000, 2)

    # 3. Reciprocal Rank Fusion (RRF)
    RRF_CONSTANT = 60
    rrf_scores = {}
    doc_map = {}

    for rank, doc in enumerate(dense_docs, start=1):
        key = doc_key(doc)
        doc_map[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (dense_weight / (RRF_CONSTANT + rank))

    for rank, doc in enumerate(sparse_docs, start=1):
        key = doc_key(doc)
        doc_map[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (bm25_weight / (RRF_CONSTANT + rank))

    t_rrf_start = time.perf_counter()
    sorted_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    t_rrf_end = time.perf_counter()
    timings["rrf_fusion_ms"] = round((t_rrf_end - t_rrf_start) * 1000, 2)

    fused_results = [(doc_map[key], rrf_scores[key]) for key in sorted_keys[:k]]
    overlap = {doc_key(d) for d in dense_docs[:5]} & {doc_key(d) for d in sparse_docs[:5]}
    terms = set(tokenize_text(query)) - {"s", "it", "its", "each"}
    matched = set()
    for doc, _ in fused_results[:5]:
        matched.update(tokenize_text(doc.page_content))
    timings["top5_overlap"] = len(overlap)
    timings["term_coverage"] = len(terms & matched) / len(terms) if terms else 1.0
    return fused_results


def _interleave(original, alternatives, limit):
    """Keep the first original hit and alternate original and subquery slots.

    Scores remain local to each query. A chunk shared by multiple lists takes
    one slot, regardless of how many paraphrases repeated it.
    """
    streams = deque(iter(items) for items in alternatives if items)
    primary = iter(original)
    seen, merged = set(), []
    while len(merged) < limit and (primary is not None or streams):
        if primary is not None:
            pair = next(primary, None)
            while pair is not None and doc_key(pair[0]) in seen:
                pair = next(primary, None)
            if pair is None:
                primary = None
            else:
                seen.add(doc_key(pair[0]))
                merged.append(pair)
        if streams and len(merged) < limit:
            stream = streams.popleft()
            for pair in stream:
                key = doc_key(pair[0])
                if key not in seen:
                    merged.append(pair)
                    seen.add(key)
                    streams.append(stream)
                    break
    return merged


def hybrid_retrieve(
    vectorstore,
    query: str,
    k: int = 10,
    return_timings: bool = False,
    dense_candidates: int = 40,
    bm25_candidates: int = 40,
    llm=None,
    confidence_threshold: float | None = None,
    dense_weight: float = 0.25,
    bm25_weight: float = 0.75,
) -> list[tuple[Document, float]] | tuple[list[tuple[Document, float]], dict]:
    """Search the original question, then optionally expand once before reranking."""
    start = time.perf_counter()
    query = query.strip()
    if not query or k < 1:
        return ([], {}) if return_timings else []

    try:
        bm25_weight = float(os.getenv("BM25_WEIGHT", bm25_weight))
        dense_weight = float(os.getenv("DENSE_WEIGHT", dense_weight))
    except ValueError:
        pass

    threshold = rewrite_threshold(confidence_threshold)
    enabled = os.getenv("ENABLE_QUERY_REWRITING", "true").lower() == "true"
    model = getattr(llm, "model_name", type(llm).__name__) if llm is not None else None
    cache_key = (getattr(vectorstore, "collection_name", "default"), query, k,
                 dense_candidates, bm25_candidates, bm25_weight, dense_weight,
                 threshold, enabled, model)
    cached = _cached(_hybrid_cache, cache_key)
    if cached is not None:
        results, info = cached
        info = dict(info, cache_hit=True, rewrite_calls=0, conceptual_boost_ms=0,
                    total_retrieval_ms=round((time.perf_counter() - start) * 1000, 2))
        return (results, info) if return_timings else results

    bm25, docs = get_bm25_index(vectorstore)
    info = dict(bm25_load_ms=round((time.perf_counter() - start) * 1000, 2),
                cache_hit=False, rewrite_calls=0, conceptual_boost_triggered=False,
                conceptual_paraphrases=[], conceptual_boost_ms=0)

    def search(text, stats):
        return _search_once(vectorstore, text, k, bm25, docs, dense_candidates,
                            bm25_candidates, dense_weight, bm25_weight, stats)

    results = search(query, info)
    top_score = results[0][1] if results else 0.0
    info["initial_top_score"] = round(top_score, 4)
    reason = rewrite_reason(
        query, has_results=bool(results), agreement=info["top5_overlap"],
        coverage=info["term_coverage"], score=top_score / (dense_weight + bm25_weight or 1),
        threshold=threshold,
    )
    info["rewrite_reason"] = reason
    info["rewrite_status"] = "skipped" if enabled else "disabled"
    if reason and enabled and llm is not None:
        rewrite_start = time.perf_counter()
        info["rewrite_calls"] = 1
        info["rewrite_status"] = "no_valid_queries"
        try:
            variants = generate_conceptual_expansions(llm, query, vocabulary_hints(query, results))
        except Exception as exc:
            # A provider outage must not discard usable original results.
            info.update(rewrite_status="failed", rewrite_error=type(exc).__name__)
            variants = []
        extra = []
        for variant in variants:
            stats = {}
            try:
                hits = search(variant, stats)
            except Exception as exc:
                info["rewrite_error"] = type(exc).__name__
                continue
            if "dense_error" in stats:
                info["rewrite_error"] = stats["dense_error"]
            if hits:
                extra.append(hits)
                info["conceptual_paraphrases"].append(variant)
        if extra:
            results = _interleave(results, extra, k)
            info.update(rewrite_status="applied", conceptual_boost_triggered=True)
        elif variants:
            info["rewrite_status"] = "failed" if "rewrite_error" in info else "no_hits"
        info["conceptual_boost_ms"] = round((time.perf_counter() - rewrite_start) * 1000, 2)

    info["top_rrf_score"] = round(results[0][1], 4) if results else 0.0
    info["total_retrieval_ms"] = round((time.perf_counter() - start) * 1000, 2)
    if (results and "dense_error" not in info and "rewrite_error" not in info
            and info["rewrite_status"] != "no_valid_queries"):
        _remember(_hybrid_cache, cache_key, (results, info), limit=32)
    return (results, info) if return_timings else results
