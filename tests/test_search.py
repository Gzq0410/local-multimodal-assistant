import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from assistant.library import Library, passage_score, query_terms, signature
from assistant.preview import section, write_page


class SearchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.lib = Library(self.root)
        self.addCleanup(self.lib.db.close)
        self.lib.captions = Mock()
        self.lib.chinese = Mock()
        self.lib.vision = Mock()
        self.en = np.eye(1, 512, dtype=np.float32)
        self.zh = np.roll(self.en, 1)
        self.lib.captions.encode.return_value = self.en
        self.lib.chinese.query.return_value = self.zh[0]
        self.lib.chinese.image.return_value = self.zh
        self.lib.vision.encode.return_value = self.en
        self.path = self.root / "x.jpg"
        self.path.touch()

    def test_upgrade_and_reuse(self):
        self.lib.save(self.path, self.path, "image", signature(self.path), [(0, "")], self.en)
        with self.assertWarns(UserWarning):
            self.assertEqual(self.lib.search("image", "山", 1)[0]["score"], 1)
        self.assertEqual(self.lib.ingest([self.path], "image")["indexed"], 1)
        self.lib.vision.encode.assert_not_called()
        self.assertEqual(self.lib.ingest([self.path], "image")["reused"], 1)
        self.lib.chinese.image.assert_called_once()

    def test_language_routing(self):
        self.lib.ingest([self.path], "image")
        self.assertEqual(self.lib.search("image", "高山", 1)[0]["score"], 1)
        self.assertEqual(self.lib.chinese.query.call_count, 2)
        self.lib.captions.encode.assert_not_called()
        self.assertEqual(self.lib.search("image", "mountain", 1)[0]["score"], 1)
        self.lib.captions.encode.assert_called_once()

    def test_snippet_focus(self):
        score, excerpt = passage_score("paper " * 100 + "PPO model", .8, query_terms("ppo 的原理"))
        self.assertGreater(score, .8)
        self.assertIn("PPO", excerpt)
        self.assertLessEqual(len(excerpt), 242)
        self.assertLess(passage_score("[1] [2] [3] [4]", .8, set())[0], .8)

    def test_preview_is_escaped_and_exclusive(self):
        data = dict(path=str(self.root / "文献 #1.pdf"), snippet="<script>", score=.7, page=4)
        result = section("paper", "A & B", [data])
        target = self.root / "view.html"
        write_page(target, "检索", [result])
        html = target.read_text(encoding="utf-8")
        self.assertNotIn("<script>", html)
        self.assertIn("%231.pdf#page=4", html)
        self.assertIn("A &amp; B", html)
        with self.assertRaises(FileExistsError):
            write_page(target, "another", [])
        with self.assertRaises(ValueError):
            write_page(self.path, "another", [])
