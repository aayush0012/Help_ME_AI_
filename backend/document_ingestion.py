import os
import hashlib
from itertools import islice
from collections.abc import Iterable, Iterator
from functools import lru_cache
from tokenizers import Tokenizer
import time
import re
from dotenv import load_dotenv
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

try:
    import pymupdf
    import pymupdf4llm
except ImportError:
    pymupdf4llm = None

load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))


# The neural layout analyzer has a high per-page peak even on small PDFs.
# Use font-based Markdown headings by default on memory-constrained hosts.
USE_LAYOUT = os.getenv("PDF_USE_LAYOUT", "false").lower() == "true"
if pymupdf4llm is not None:
    pymupdf4llm.use_layout(USE_LAYOUT)

PAGE_BATCH_SIZE = 8
EMBED_BATCH_SIZE = 8
CHILD_TOKENS = 256
CHILD_OVERLAP = 32
CHILD_TOKENIZER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def child_tokenizer() -> Tokenizer:
    """Use the MiniLM vocabulary without model padding, truncation or special tokens."""
    tokenizer = Tokenizer.from_pretrained(CHILD_TOKENIZER)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def token_windows(text: str):
    """Yield original text and half-open token offsets within one child stream."""
    encoded = child_tokenizer().encode(text, add_special_tokens=False)
    offsets, words = encoded.offsets, encoded.word_ids
    start, total = 0, len(offsets)
    while start < total:
        end = min(start + CHILD_TOKENS, total)
        if end < total:
            # Move both edges back together to avoid cutting WordPiece words.
            for stop in range(end, start + CHILD_OVERLAP, -1):
                next_start = stop - CHILD_OVERLAP
                if words[stop-1] != words[stop] and words[next_start-1] != words[next_start]:
                    end = stop
                    break
        left = offsets[start][0] if start else 0
        right = offsets[end-1][1] if end < total else len(text)
        yield text[left:right].strip(), start, end
        if end == total:
            break
        start = end - CHILD_OVERLAP


def section_streams(section: str):
    """Group paragraphs across blank lines and keep each table row with its header."""
    lines = section.splitlines()
    table = [line for line in lines if line.strip().startswith("|") and line.strip().endswith("|")]
    if len(table) >= 3:
        for row in table[2:]:
            if not re.match(r"^\|[\s\-:|]+\|$", row.strip()):
                yield "table_row", "\n".join([*table[:2], row.strip()])
        lines = [line for line in lines if line not in table]
    narrative = "\n".join(lines).strip()
    if len(narrative) > 25:
        yield "text", narrative


def iter_markdown_pages(file_path: str):
    """Read bounded groups of pages. Source page numbers are one-based."""
    if pymupdf4llm is None:
        raise ImportError("Install pymupdf4llm to ingest PDFs")
    with pymupdf.open(file_path) as pdf:
        # Share the heading rules across batches instead of rescanning per call.
        options = ({"use_ocr": False} if USE_LAYOUT else
                   {"hdr_info": pymupdf4llm.IdentifyHeaders(pdf)})
        for start in range(0, pdf.page_count, PAGE_BATCH_SIZE):
            indices = list(range(start, min(start + PAGE_BATCH_SIZE, pdf.page_count)))
            pages = pymupdf4llm.to_markdown(
                pdf, pages=indices, page_chunks=True, show_progress=False, **options
            )
            if len(pages) != len(indices):
                raise ValueError("PDF parser returned an incomplete page batch")
            yield from zip(range(start + 1, start + 1 + len(indices)), pages)
            del pages
            pymupdf.TOOLS.store_shrink(100)


def iter_hierarchical_chunks(file_path: str) -> Iterator[Document]:
    """Keep page-bounded parent sections and stream child windows in source order."""
    source = os.path.basename(file_path)
    child_counter = 0
    for page_no, page_obj in iter_markdown_pages(file_path):
        raw_text = page_obj.get("text", "").strip()
        if not raw_text or len(raw_text) < 15:
            continue

        # Split page by Markdown headers (#, ##, ###) while preserving section hierarchy
        section_splits = re.split(r"\n(?=#{1,3}\s+)", raw_text)

        for s_idx, sec_text in enumerate(section_splits):
            sec_text = sec_text.strip()
            if not sec_text:
                continue

            parent_id = f"{source}::p{page_no}::sec{s_idx}"

            # Extract any section headings
            headings = re.findall(r"^#{1,3}\s+(.+)$", sec_text, re.MULTILINE)

            for stream, (kind, text) in enumerate(section_streams(sec_text)):
                for content, start_token, end_token in token_windows(text):
                    child_counter += 1
                    yield Document(page_content=content, metadata={
                        "source": source,
                        "pages": str(page_no),
                        "parent_id": parent_id,
                        "parent_content": sec_text,
                        "chunk_index": child_counter,
                        "headings": headings,
                        "is_child": True,
                        "child_type": kind,
                        "is_prechunked": True,
                        "stream_index": stream,
                        "token_start": start_token,
                        "token_end": end_token,
                    })


def create_hierarchical_chunks(file_path: str) -> list[Document]:
    """List interface for callers that need random access to all chunks."""
    return list(iter_hierarchical_chunks(file_path))


def partition_document(file_path: str) -> list[Document]:
    """Primary document partitioner using PyMuPDF4LLM and Hierarchical Chunking."""
    return create_hierarchical_chunks(file_path)


def chunk_document(elements: list[Document], chunk_size: int = None, chunk_overlap: int = None) -> list[Document]:
    """Retains pre-chunked hierarchical child documents."""
    if not elements:
        return []
    if any(doc.metadata.get("is_prechunked") for doc in elements):
        return elements
    return elements


def iter_processed_chunks(chunks: Iterable[Document], source_name: str) -> Iterator[Document]:
    """Standardizes chunk metadata ensuring parent_content and exact page citations are preserved."""
    for i, c in enumerate(chunks):
        if len(c.page_content.strip()) >= 10:
            meta = dict(c.metadata)
            meta["source"] = source_name
            meta["chunk_index"] = i
            if "pages" not in meta:
                meta["pages"] = str(meta.get("page", 0) + 1)
            yield Document(page_content=c.page_content, metadata=meta)


def process_chunks(chunks: list[Document], source_name: str) -> list[Document]:
    return list(iter_processed_chunks(chunks or [], source_name))


def iter_batches(documents: Iterable[Document]) -> Iterator[list[Document]]:
    stream = iter(documents)
    while batch := list(islice(stream, EMBED_BATCH_SIZE)):
        yield batch


def make_doc_id(doc: Document) -> str:
    key = f"{doc.metadata.get('source')}::chunk_{doc.metadata.get('chunk_index')}::{doc.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def create_vectorstore(documents: Iterable[Document], collection_name: str = "rag_default"):
    """Compatibility interface for evaluation and local scripts."""
    from main import get_embeddings, get_qdrant_client
    local_client = get_qdrant_client() if os.getenv("QDRANT_LOCAL_PATH") else None
    store, _ = index_documents(documents, collection_name, get_embeddings(), local_client)
    return store


def index_documents(documents: Iterable[Document], collection_name: str, embeddings,
                    local_client=None, *, replace_local=False):
    """Use the running API's model and client, regardless of how Uvicorn imported it."""
    qdrant_url, qdrant_api_key = os.getenv("QDRANT_URL"), os.getenv("QDRANT_API_KEY")
    collection_name = collection_name or "rag_default"
    batches = iter_batches(documents)
    first = next(batches, None)
    if not first:
        raise ValueError("No usable content could be extracted from this PDF")

    def _retry(action, desc):
        for attempt in range(6):
            try:
                return action()
            except Exception as ex:
                if attempt == 5:
                    raise
                err = str(ex).lower()
                if any(w in err for w in ("rate", "429", "ratelimit")):
                    wait = 25 * (attempt + 1)
                    print(f"  [RateLimit] Rate limit hit ({desc}). Waiting {wait}s (attempt {attempt+1}/6)...")
                    time.sleep(wait)
                else:
                    print(f"  Retry {desc} (attempt {attempt+1}) after error: {ex}")
                    time.sleep(5)

    if local_client is not None:
        from qdrant_client.models import VectorParams, Distance
        client = local_client
        if client.collection_exists(collection_name):
            if not replace_local:
                raise ValueError("Use a fresh collection for local ingestion")
            client.delete_collection(collection_name)
        client.create_collection(collection_name, vectors_config=VectorParams(
            size=len(embeddings.embed_query("dimension")), distance=Distance.COSINE))
        vs = QdrantVectorStore(client=client, collection_name=collection_name, embedding=embeddings)
        vs.add_documents(documents=first)
    else:
        vs = _retry(
            lambda: QdrantVectorStore.from_documents(
                documents=first, embedding=embeddings,
                url=qdrant_url, api_key=qdrant_api_key,
                collection_name=collection_name, force_recreate=True,
            ),
            "initial batch",
        )
    total = len(first)
    for batch in batches:
        # Reuse IDs so a retried upload cannot duplicate points.
        ids = [make_doc_id(doc)[:32] for doc in batch]
        _retry(lambda: vs.add_documents(documents=batch, ids=ids), f"offset {total}")
        total += len(batch)
    return vs, total


if __name__ == "__main__":
    file_path = os.path.join("docs", "testing_2.pdf")
    if not os.path.exists(file_path):
        file_path = os.path.join("Help_ME_AI_", "docs", "testing_2.pdf")
    try:
        elements = partition_document(file_path)
        chunks = chunk_document(elements)
        docs = process_chunks(chunks, os.path.basename(file_path))
        print(f"Successfully processed {len(docs)} child documents with parent context metadata.")
    except Exception as e:
        print(f"Error during ingestion test: {e}")
