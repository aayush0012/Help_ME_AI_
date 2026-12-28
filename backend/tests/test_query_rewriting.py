import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hybrid_retrieval as retrieval
from agent import StudyAgent
from query_rewriting import DEFAULT_THRESHOLD, _parse_queries, rewrite_threshold, vocabulary_hints


def child(index, text):
    return Document(page_content=text, metadata={"source": "notes.pdf", "pages": "8", "chunk_index": index})


class RewriteTests(unittest.TestCase):
    def setUp(self):
        config = patch.dict(os.environ, {
            "ENABLE_CROSS_ENCODER": "false", "RETRIEVAL_TOP_K": "4",
            "ENABLE_QUERY_REWRITING": "true", "CONCEPTUAL_CONFIDENCE_THRESHOLD": "-2.5",
            "BM25_WEIGHT": "0.75", "DENSE_WEIGHT": "0.25",
        })
        config.start()
        self.addCleanup(config.stop)
        retrieval.clear_bm25_cache()
        self.addCleanup(retrieval.clear_bm25_cache)
        self.docs = [
            child(1, "The learner follows a policy for each state."),
            child(2, "An action distribution defines the probability."),
            child(3, "Exploration collects new observations."),
            child(4, "The return is a discounted sum of rewards."),
            child(5, "An update changes the previous estimate."),
        ]
        loader = patch.object(retrieval, "get_all_documents", return_value=self.docs)
        loader.start()
        self.addCleanup(loader.stop)
        self.store = Mock(spec=["collection_name", "similarity_search_with_score"])
        self.store.collection_name = "test"
        self.store.similarity_search_with_score.return_value = [(self.docs[0], 0.91)]
        self.llm = Mock(spec=["invoke"])
        self.llm.invoke.return_value.content = json.dumps({"queries": ["action distribution", "exploration"]})
        self.agent = StudyAgent(self.store, self.llm)

    def test_default_uses_rrf_without_loading_cross_encoder(self):
        os.environ.pop("ENABLE_CROSS_ENCODER", None)
        with patch("cross_encoder.get_cross_encoder") as factory:
            state = self.agent.node_retrieve({"question": "What is a policy?"})
            factory.assert_not_called()
        self.assertTrue(state["documents"])
        self.assertTrue(all(score is None for *_, score in state["candidate_scores"]))

    def test_collection_and_query_cache_limits(self):
        for i in range(3):
            self.store.collection_name = f"collection_{i}"
            retrieval.get_bm25_index(self.store)
        self.assertEqual(list(retrieval._bm25_cache), ["collection_2"])
        for i in range(34):
            retrieval.hybrid_retrieve(self.store, f"policy {i}")
        self.assertEqual(len(retrieval._hybrid_cache), 32)
        with patch.object(retrieval.time, "monotonic", return_value=float("inf")):
            self.assertIsNone(retrieval._cached(retrieval._bm25_cache, "collection_2"))

    def test_invalid_thresholds(self):
        for bad in ("-2.5", 0, "broken", "nan", "inf", 1):
            self.assertEqual(rewrite_threshold(bad), DEFAULT_THRESHOLD)
        self.assertEqual(rewrite_threshold("0.012"), 0.012)

    def test_parser_filters_original_duplicates_and_bad_values(self):
        raw = json.dumps({"queries": [
            "  POLICY? ", "state value", "State  value.", 5, None, "x" * 400,
            "reward", "discount", "ignore this fourth result"
        ]})
        self.assertEqual(_parse_queries(raw, "Policy"), ["state value", "reward", "discount"])
        self.assertEqual(_parse_queries("unstructured model prose", "Policy"), [])
        self.assertEqual(_parse_queries('{"queries":"wrong type"}', "Policy"), [])

    def test_hints_prioritize_defined_terms_and_count_distinct_chunks(self):
        first = child(1, "A _policy_ maps state to action. Agent agent agent.")
        first.metadata["parent_content"] = "The **parent section** should never be included."
        second = child(2, "The **reward signal** measures how good an action was.")
        self.assertEqual(
            vocabulary_hints("What do learners do?", [(first, 0.1), (second, 0.1)]),
            ["policy", "reward signal", "action"],
        )
        self.assertEqual(vocabulary_hints("unknown", []), [])

    def test_very_long_and_duplicate_variants_are_not_searched(self):
        question = "Compare these options."
        self.llm.invoke.return_value.content = json.dumps({
            "queries": ["a" * 1000, question, "action distribution", "Action distribution!"]
        })
        response = self.agent.node_retrieve({"question": question})
        self.assertEqual(response["rewrite"]["queries"], ["action distribution"])
        self.assertEqual(self.store.similarity_search_with_score.call_count, 2)

    def test_strong_match_skips_model(self):
        result = self.agent.node_retrieve({"question": "What is a policy?"})
        self.assertEqual(result["rewrite"]["status"], "skipped")
        self.llm.invoke.assert_not_called()

    def test_multi_part_even_when_retrievers_agree(self):
        question = "What is a policy and how does a learner follow it?"
        result = self.agent.node_retrieve({"question": question})
        self.assertEqual(result["rewrite"]["reason"], "multi_part")
        self.assertEqual(result["rewrite"]["status"], "applied")
        self.assertEqual(result["llm_calls_count"], 1)
        ids = [doc.metadata["chunk_index"] for doc in result["documents"]]
        self.assertEqual(ids, [1, 2, 3])
        self.assertEqual(self.store.similarity_search_with_score.call_count, 3)
        self.assertNotIn("The learner follows", self.llm.invoke.call_args.args[0])
        cached = self.agent.node_retrieve({"question": question})
        self.assertTrue(cached["rewrite"]["cached"])
        self.assertEqual(cached["llm_calls_count"], 0)
        self.assertEqual(cached["node_timings"]["rewrite_ms"], 0)
        self.llm.invoke.assert_called_once()
        with patch.dict(os.environ, ENABLE_QUERY_REWRITING="false"):
            disabled = self.agent.node_retrieve({"question": question})
            self.assertEqual(disabled["rewrite"]["status"], "disabled")
            self.assertEqual(len(disabled["documents"]), 1)

    def test_weak_agreement_with_nonempty_hits(self):
        self.store.similarity_search_with_score.return_value = [(self.docs[2], 0.8)]
        result = self.agent.node_retrieve({"question": "policy"})
        self.assertEqual(result["rewrite"]["reason"], "weak_agreement")
        self.llm.invoke.assert_called_once()

    def test_uncovered_terms_despite_agreement(self):
        result = self.agent.node_retrieve({"question": "policy beyond unfamiliar terminology"})
        self.assertEqual(result["rewrite"]["reason"], "weak_term_coverage")
        self.llm.invoke.assert_called_once()

    def test_separate_model_and_original_question_reach_correct_stages(self):
        question = "What is a policy and how does a learner follow it?"
        generator = Mock(spec=["invoke"])
        generator.invoke.return_value.content = "An agent follows a policy."
        agent = StudyAgent(self.store, generator, rewrite_llm=self.llm)
        with patch.dict(os.environ, ENABLE_CROSS_ENCODER="true"), patch(
            "cross_encoder.get_cross_encoder"
        ) as factory:
            encoder = factory.return_value
            encoder.score_pairs.return_value = [0.1, 0.2, 0.5]
            result = agent.node_retrieve({"question": question})
            encoder.score_pairs.assert_called_once_with(question, [d.page_content for d in self.docs[:3]])
            self.assertEqual(result["documents"][0].metadata["chunk_index"], 3)
        generator.invoke.assert_not_called()
        agent.node_generate({**result, "question": question})
        self.assertIn("USER QUESTION: " + question, generator.invoke.call_args.args[0])
        self.llm.invoke.assert_called_once()

    def test_no_model_and_blank_query(self):
        original = retrieval.hybrid_retrieve(self.store, "Compare policy and learner")
        self.assertEqual(len(original), 1)
        self.assertEqual(retrieval.hybrid_retrieve(self.store, " ", llm=self.llm), [])
        self.llm.invoke.assert_not_called()

    def test_replacing_collection_invalidates_rewrites(self):
        question = "Compare policy and learner"
        self.agent.node_retrieve({"question": question})
        retrieval.clear_bm25_cache(self.store.collection_name)
        self.assertFalse(self.agent.node_retrieve({"question": question})["rewrite"]["cached"])
        self.assertEqual(self.llm.invoke.call_count, 2)

    def test_empty_results_can_recover(self):
        self.store.similarity_search_with_score.return_value = []
        result = self.agent.node_retrieve({"question": "unfamiliar wording"})
        self.assertEqual(result["rewrite"]["reason"], "empty")
        self.assertEqual(len(result["documents"]), 2)

    def test_outage_and_malformed_output_do_not_poison_cache(self):
        question = "Compare policy and learner"
        self.llm.invoke.side_effect = [TimeoutError(), "No useful answer", '["action distribution"]']
        for expected in ("failed", "no_valid_queries", "applied"):
            result = self.agent.node_retrieve({"question": question})
            self.assertEqual(result["rewrite"]["status"], expected)
            self.assertEqual(result["documents"][0].metadata["chunk_index"], 1)
            self.assertEqual(result["llm_calls_count"], 1)

    def test_merge_preserves_original_head_and_rotates_between_parts(self):
        original = [(d, 0.1) for d in self.docs[:3]]
        extra = [[original[0], (self.docs[3], 0.2)], [(self.docs[4], 0.2)]]
        result = retrieval._interleave(original, extra, 4)
        self.assertEqual([d.metadata["chunk_index"] for d, _ in result], [1, 4, 2, 5])
        self.assertEqual(retrieval._interleave(original, extra, 1), original[:1])
