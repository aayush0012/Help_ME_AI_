import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cross_encoder
from agent import StudyAgent


class RerankTests(unittest.TestCase):
    def setUp(self):
        # Keep unit tests offline, including the first lazy model load.
        self.st = Mock()
        self.torch = Mock()
        for context in (
            patch.dict(sys.modules, sentence_transformers=self.st, torch=self.torch),
            patch.object(cross_encoder, "_cross_encoder_instance", None),
            patch.dict(os.environ, ENABLE_CROSS_ENCODER="true"),
        ):
            context.start()
            self.addCleanup(context.stop)
        os.environ.pop("RETRIEVAL_TOP_K", None)
        self.model = self.st.CrossEncoder.return_value
        self.docs = [
            Document(page_content=f"chunk {i}", metadata={"chunk_index": i, "pages": "22"})
            for i in range(40)
        ]

    def retrieve(self):
        with patch("agent.hybrid_retrieve", return_value=([(d, 0.01) for d in self.docs], {})) as search:
            state = StudyAgent(Mock(), Mock()).node_retrieve({"question": "Why?"})
            self.assertEqual(search.call_args.kwargs["k"], 40)
            return state

    def test_40_children_from_one_page_keep_separate_ranks_and_stable_ties(self):
        self.model.predict.return_value = list(range(39)) + [38]
        state = self.retrieve()
        self.st.CrossEncoder.assert_called_once_with(
            "cross-encoder/ms-marco-MiniLM-L-6-v2", activation_fn=self.torch.nn.Identity.return_value
        )
        self.model.predict.assert_called_once_with(
            [("Why?", d.page_content) for d in self.docs], batch_size=8, show_progress_bar=False
        )
        self.assertEqual(len(state["candidate_scores"]), 40)
        self.assertEqual([d.metadata["chunk_index"] for d in state["documents"]], [38, 39, 37, 36, 35])
        self.assertTrue(all("rerank_score" not in d.metadata for d in self.docs))

    def test_invalid_scores_keep_original_order_without_fake_scores(self):
        for scores in ([1.0], [float("nan")] * 40, [float("inf")] * 40):
            self.model.predict.return_value = scores
            state = self.retrieve()
            self.assertEqual([d.metadata["chunk_index"] for d in state["documents"]], list(range(5)))
            self.assertTrue(all(row[3] is None for row in state["candidate_scores"]))

    def test_cached_model_and_optional_normalization(self):
        self.model.predict.return_value = [0.0]
        encoder = cross_encoder.get_cross_encoder()
        self.assertIs(encoder, cross_encoder.get_cross_encoder())
        self.assertEqual(encoder.score_pairs("Why?", ["one"]), [0.0])
        self.assertEqual(encoder.score_pairs("Why?", ["one"], normalize_sigmoid=True), [0.5])
