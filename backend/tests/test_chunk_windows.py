import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import document_ingestion as ingestion


class ChildWindowTests(unittest.TestCase):
    def setUp(self):
        vocab = {"[UNK]": 0, "a": 1, "play": 2, "##ing": 3}
        self.tk = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
        self.tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        lookup = patch.object(ingestion, "child_tokenizer", return_value=self.tk)
        lookup.start()
        self.addCleanup(lookup.stop)

    def test_exact_boundaries_and_no_redundant_tail(self):
        for n, expected in [(0, []), (256, [256]), (257, [256, 33]),
                            (480, [256, 256]), (481, [256, 256, 33])]:
            windows = list(ingestion.token_windows(" ".join(["a"] * n)))
            self.assertEqual([b-a for _, a, b in windows], expected)
            for prev, curr in zip(windows, windows[1:]):
                self.assertEqual(prev[2]-curr[1], 32)

    def test_wordpiece_boundaries_and_original_text(self):
        text = "a " * 223 + "playing\n\n" + "a " * 30 + "playing " * 300
        ids = self.tk.encode(text, add_special_tokens=False).ids
        windows = list(ingestion.token_windows(text))
        self.assertEqual(windows[-1][2], len(ids))
        self.assertIn("playing\n\n", windows[0][0])
        for content, a, b in windows:
            self.assertLessEqual(b-a, 256)
            self.assertEqual(self.tk.encode(content, add_special_tokens=False).ids, ids[a:b])
        for prev, curr in zip(windows, windows[1:]):
            self.assertEqual(prev[2]-curr[1], 32)

    def test_page_section_and_table_boundaries(self):
        parser = Mock()
        parser.to_markdown.return_value = [
            {"text": "# Heading\n" + "a " * 140 + "\n\n" + "a " * 140 +
                     "\n## Other\n|type|value|\n|---|---|\n|cell|value|"},
            {"text": "A second page has independent context."},
        ]
        with patch.object(ingestion, "pymupdf4llm", parser), patch.object(
            ingestion.pymupdf, "open"
        ) as pdf:
            pdf.return_value.__enter__.return_value.page_count = 2
            docs = ingestion.process_chunks(ingestion.partition_document(__file__), "book.pdf")
        self.assertEqual([d.metadata["pages"] for d in docs], ["1", "1", "1", "2"])
        self.assertEqual(docs[0].metadata["parent_id"], docs[1].metadata["parent_id"])
        self.assertNotEqual(docs[1].metadata["parent_id"], docs[2].metadata["parent_id"])
        self.assertEqual(docs[2].metadata["child_type"], "table_row")
        self.assertIn("|type|value|", docs[2].page_content)
        self.assertEqual(docs[3].metadata["token_start"], 0)

    def test_partial_last_batch_preserves_absolute_pages_and_child_indices(self):
        parser = Mock()
        parser.to_markdown.side_effect = lambda pdf, pages, **kwargs: [
            {"text": "a " * 30, "metadata": {"page": i + 1}} for i in pages
        ]
        with patch.object(ingestion, "pymupdf4llm", parser), patch.object(
            ingestion.pymupdf, "open"
        ) as pdf:
            pdf.return_value.__enter__.return_value.page_count = 17
            rows = ingestion.iter_processed_chunks(ingestion.iter_hierarchical_chunks("book.pdf"), "book.pdf")
            batches = ingestion.iter_batches(rows)
            first = next(batches)
            self.assertEqual(parser.to_markdown.call_count, 1)
            rest = list(batches)
            self.assertEqual([len(first), *map(len, rest)], [8, 8, 1])
            docs = first + rest[0] + rest[1]
            self.assertEqual([d.metadata["chunk_index"] for d in docs], list(range(17)))
            self.assertEqual([int(d.metadata["pages"]) for d in docs], list(range(1, 18)))
            self.assertEqual(docs[8].metadata["parent_id"], "book.pdf::p9::sec0")
            self.assertEqual(parser.to_markdown.call_args.kwargs["pages"], [16])
