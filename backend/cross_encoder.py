import math
import os
from pathlib import Path
from threading import Lock
from typing import List, Tuple, Optional
from langchain_core.documents import Document

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def sigmoid(x: float) -> float:
    """Compute standard logistic sigmoid."""
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


class CrossEncoderReranker:
    """Score individual query/child pairs with Sentence Transformers or a legacy ONNX model."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER,
        threads: Optional[int] = 2,
        relevance_threshold: float = -5.0,
    ):
        self.model_name = model_name
        self.threads = threads
        self.relevance_threshold = relevance_threshold
        self._model = None
        self._init_model()

    def _init_model(self):
        try:
            if self.model_name in (DEFAULT_RERANKER, "BAAI/bge-reranker-v2-m3"):
                from sentence_transformers import CrossEncoder
                import torch
                # Return raw logits so score_pairs controls optional normalization.
                self._model = CrossEncoder(self.model_name, activation_fn=torch.nn.Identity())
                return
            local = Path(os.getenv("BGE_ONNX_DIR", str(Path.home()/".cache"/"helpme-pilot")))
            if self.model_name == "BAAI/bge-reranker-base" and (local/"model_quantized.onnx").is_file():
                import onnxruntime as ort
                from tokenizers import Tokenizer
                self._tokenizer = Tokenizer.from_file(str(local/"tokenizer.json"))
                self._tokenizer.enable_truncation(max_length=512)
                self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
                options = ort.SessionOptions()
                options.intra_op_num_threads = self.threads or 2
                self._model = ort.InferenceSession(str(local/"model_quantized.onnx"), options)
                return
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._model = TextCrossEncoder(
                model_name=self.model_name,
                threads=self.threads,
            )
            print(f"[CrossEncoder] Initialized '{self.model_name}' (threads={self.threads}) successfully.")
        except Exception as e:
            print(f"[CrossEncoder] Failed to initialize {self.model_name}: {e}")
            self._model = None

    @property
    def is_available(self) -> bool:
        return self._model is not None

    def score_pairs(self, query: str, texts: List[str], normalize_sigmoid: bool = False) -> List[float]:
        """Compute cross-attention relevance scores for (query, text) pairs.

        Args:
            query: The user search query.
            texts: List of candidate text chunks to score.
            normalize_sigmoid: If True, maps raw logits to [0.0, 1.0] probability.

        Returns:
            One score per input in original order, or an empty list on failure.
        """
        if not self.is_available or not query or not texts:
            return []

        try:
            if self.model_name in (DEFAULT_RERANKER, "BAAI/bge-reranker-v2-m3"):
                raw_scores = self._model.predict(
                    [(query, text) for text in texts], batch_size=8, show_progress_bar=False
                )
            elif hasattr(self, "_tokenizer"):
                import numpy as np
                raw_scores = []
                for i in range(0, len(texts), 8):
                    batch = self._tokenizer.encode_batch([(query,t) for t in texts[i:i+8]])
                    fields = {"input_ids":"ids","attention_mask":"attention_mask","token_type_ids":"type_ids"}
                    inputs = {x.name:np.asarray([getattr(b,fields[x.name]) for b in batch],dtype=np.int64)
                              for x in self._model.get_inputs()}
                    raw_scores.extend(self._model.run(None,inputs)[0].reshape(-1))
            else:
                raw_scores = list(self._model.rerank(query, texts))
            if len(raw_scores) != len(texts) or not all(math.isfinite(x) for x in raw_scores):
                raise ValueError("Invalid cross-encoder output")
            float_scores = [float(s) for s in raw_scores]
            if normalize_sigmoid:
                return [sigmoid(s) for s in float_scores]
            return float_scores
        except Exception as e:
            print(f"[CrossEncoder] Error scoring pairs: {e}")
            return []

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5,
        normalize_sigmoid: bool = False,
    ) -> List[Tuple[Document, float]]:
        """Rerank a pool of candidate Documents against the query.

        Args:
            query: The search query.
            documents: Initial candidate Document pool (e.g. top 15-20 from hybrid search).
            top_k: Number of highest-scoring documents to return.
            normalize_sigmoid: Whether to map logit scores to [0.0, 1.0].

        Returns:
            List of (Document, score) tuples sorted in descending order of relevance.
        """
        if not documents:
            return []

        if not self.is_available:
            return [(doc, 0.0) for doc in documents[:top_k]]

        texts = [doc.page_content for doc in documents]
        scores = self.score_pairs(query, texts, normalize_sigmoid=normalize_sigmoid)
        if not scores:
            return [(doc, 0.0) for doc in documents[:top_k]]

        scored_docs = []
        for doc, score in zip(documents, scores):
            # Attach score into metadata for downstream graders or provenance
            doc.metadata["rerank_score"] = score
            scored_docs.append((doc, score))

        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return scored_docs[:top_k]

    def is_relevant(self, score: float, threshold: Optional[float] = None) -> bool:
        """Evaluate if a score satisfies the relevance threshold for document grading."""
        cutoff = self.relevance_threshold if threshold is None else threshold
        return score >= cutoff


# Global cached singleton instance
_cross_encoder_instance: Optional[CrossEncoderReranker] = None
_model_lock = Lock()


def get_cross_encoder(model_name: str = DEFAULT_RERANKER) -> Optional[CrossEncoderReranker]:
    """Retrieve or lazily initialize the shared CrossEncoderReranker singleton."""
    global _cross_encoder_instance
    with _model_lock:
        if _cross_encoder_instance is None or _cross_encoder_instance.model_name != model_name:
            instance = CrossEncoderReranker(model_name=model_name)
            if not instance.is_available:
                return None
            _cross_encoder_instance = instance
        return _cross_encoder_instance
