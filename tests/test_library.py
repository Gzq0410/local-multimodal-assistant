"""Offline behavior tests. Substitute deterministic encoders only in this module."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pypdf import PdfWriter

from assistant.library import Library, parse_topics, scan
from assistant.library import pages as real_pages


class FakeText:
    def encode(self, texts, prefix=""):
        return np.array([[0, 1] if "language" in s else [1, 0] for s in texts], np.float32)


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.lib = Library(self.root / ".test")
        self.addCleanup(self.lib.db.close)
        self.lib.paper = FakeText()
        self.pdf = self.root / "文献.PDF"
        self.pdf.write_bytes(b"placeholder")
        mock = patch("assistant.library.pages", return_value=[(1, "vision"), (2, "vision"), (3, "language")])
        self.pages = mock.start()
        self.addCleanup(mock.stop)

    def organize(self, preview=False):
        return self.lib.ingest([self.pdf], "paper", self.root, ["CV", "NLP"], preview)

    def test_topic_validation(self):
        for invalid in ("../x", "C:/path", "A,,B", "CV,cv", "aux", "x\\y", ".", ".."):
            with self.assertRaises(ValueError):
                parse_topics(invalid)
        self.assertEqual(parse_topics("CV， NLP"), ["CV", "NLP"])

    def test_recursive_scan(self):
        d = self.root / "nested"
        d.mkdir()
        img = d / "x.JPg"
        img.touch()
        self.assertEqual(scan(self.root, "image"), [img])
        self.assertEqual(scan(self.root, "paper"), [self.pdf])

    def test_top_page_and_incremental_index(self):
        self.lib.ingest([self.pdf], "paper")
        out = self.lib.ingest([self.pdf], "paper")
        self.assertEqual((out["reused"], self.pages.call_count), (1, 1))
        rows = self.lib.search("paper", "language", 10)
        self.assertEqual([r["page"] for r in rows], [3])
        self.pdf.write_bytes(b"new")
        self.assertEqual(self.lib.search("paper", "vision", 2), [])
        self.assertEqual(self.lib.ingest([self.pdf], "paper")["indexed"], 1)
        self.pdf.unlink()
        self.assertEqual(self.lib.search("paper", "vision", 2), [])

    def test_dry_run(self):
        out = self.organize(True)
        self.assertEqual(out["changes"][0]["topic"], "CV")
        self.assertTrue(self.pdf.exists())
        self.assertFalse((self.root / "CV").exists())
        self.assertEqual(self.lib.search("paper", "vision", 1), [])

    def test_collision_and_path_update(self):
        self.lib.ingest([self.pdf], "paper")
        other = self.root / "CV" / self.pdf.name
        other.parent.mkdir()
        other.write_bytes(b"do not replace")
        self.assertEqual(self.organize()["moved"], 1)
        self.assertEqual(other.read_bytes(), b"do not replace")
        new = other.with_name("文献_1.PDF")
        self.assertEqual(new.read_bytes(), b"placeholder")
        self.assertEqual(self.lib.search("paper", "vision", 1)[0]["path"], str(new))
        self.assertEqual(self.lib.db.execute("SELECT count(distinct path) FROM items").fetchone()[0], 1)
        self.pdf = new
        self.assertEqual(self.organize()["moved"], 0)

    def test_partial_failure(self):
        other = self.root / "b.pdf"
        other.write_bytes(b"bad file")
        self.pages.side_effect = [ValueError("unreadable"), [(1, "vision")]]
        result = self.lib.ingest([other, self.pdf], "paper")
        self.assertEqual((result["failed"], result["indexed"]), (1, 1))

    def test_blank_pdf(self):
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.write(str(self.pdf))
        with self.assertRaisesRegex(ValueError, "OCR"):
            real_pages(self.pdf)


if __name__ == "__main__":
    unittest.main()
