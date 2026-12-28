"""Measure the live low-memory upload path in a fresh process with isolated local Qdrant.

Run from the repository root with psutil and httpx installed:
    python examples/measure_upload_memory.py [path/to/document.pdf]
"""
import os
from pathlib import Path
import sys
import tempfile
import time

import psutil


ROOT = Path(__file__).resolve().parents[1]


def measure(path: Path):
    process = psutil.Process()
    start = time.monotonic()

    def report(stage):
        memory = process.memory_info()
        if sys.platform == "win32":
            peak = memory.peak_wset
        else:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                peak *= 1024
        print(f"{stage}: RSS {memory.rss / 2**20:.1f} MiB, peak {peak / 2**20:.1f} MiB, "
              f"elapsed {time.monotonic() - start:.1f}s", flush=True)

    with tempfile.TemporaryDirectory(prefix="helpme-ram-") as folder:
        # Set these before importing the app so local .env secrets are never needed.
        os.environ.update(QDRANT_LOCAL_PATH=str(Path(folder) / "qdrant"),
                          EMBEDDINGS_PROVIDER="fastembed", FASTEMBED_MODEL="BAAI/bge-small-en-v1.5",
                          ENABLE_CROSS_ENCODER="false", PDF_USE_LAYOUT="false")
        sys.path.insert(0, str(ROOT))
        from backend import main
        from fastapi.testclient import TestClient

        main.upload_folder = folder
        report("Imports")
        try:
            with TestClient(main.app) as client:
                report("Startup")
                with path.open("rb") as pdf:
                    result = client.post("/upload?session_id=memorytest",
                                         files={"file": (path.name, pdf, "application/pdf")})
                result.raise_for_status()
                report("Upload")
                collection = main.get_collection_name("memorytest")
                count = main.get_qdrant_client().count(collection, exact=True).count
                assert count == result.json()["chunks_indexed"] > 0
                print(f"Verified {count} Qdrant points")
                store = main.open_vectorstore(collection)
                # Exercise retrieval only, without contacting Groq.
                agent = main.StudyAgent(store, None)
                state = agent.node_retrieve({"question": "How do evaluative and instructive feedback differ?"})
                report("First retrieval")
                assert state["documents"] and all(row[3] is None for row in state["candidate_scores"])
                assert "torch" not in sys.modules
                print("Pages", [d.metadata["pages"] for d in state["documents"]])
        finally:
            if main._local_client is not None:
                main._local_client.close()


if __name__ == "__main__":
    measure(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/SuttonBartoIPRLBook2ndEd.pdf")
