"""Offline smoke test for the parser installed in the production image."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf
from document_ingestion import iter_markdown_pages


class PDFParserTests(unittest.TestCase):
    def test_extract_text_using_live_parser(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "upload.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((72, 120), "Verify PDF extraction in the production image.")
                pdf.save(str(path))
            pages = list(iter_markdown_pages(str(path)))
            self.assertEqual(len(pages), 1)
            number, content = pages[0]
            self.assertEqual(number, 1)
            self.assertIn("Verify PDF extraction", content["text"])
