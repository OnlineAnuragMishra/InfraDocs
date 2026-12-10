import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from infradocs.api import AskRequest, ask, health
from infradocs.service import clear_api_knowledge_base_cache, get_api_knowledge_base


class InfraDocsApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        knowledge_dir = Path(self.temp_dir.name)
        (knowledge_dir / "storage.md").write_text(
            "Before expanding a storage pool, check capacity, health alerts, "
            "available physical capacity, backups, and redundancy.",
            encoding="utf-8",
        )
        self.env = patch.dict(os.environ, {
            "KNOWLEDGE_BASE_DIR": self.temp_dir.name,
            "RETRIEVAL_MODE": "tfidf",
            "MIN_RELEVANCE": "0.01",
            "LLM_API_KEY": "",
        })
        self.env.start()
        clear_api_knowledge_base_cache()

    def tearDown(self):
        clear_api_knowledge_base_cache()
        self.env.stop()
        self.temp_dir.cleanup()

    def test_health_reports_indexed_chunks(self):
        result = health()
        self.assertEqual(result["status"], "ok")
        self.assertGreater(result["indexed_chunks"], 0)

    def test_ask_returns_grounded_citation(self):
        result = ask(AskRequest(question="What should be checked before expanding a storage pool?"))
        self.assertFalse(result["abstained"])
        self.assertTrue(result["citations"])
        self.assertIn("storage.md", result["citations"][0])

    def test_ask_rejects_empty_knowledge_base(self):
        empty_dir = tempfile.TemporaryDirectory()
        try:
            clear_api_knowledge_base_cache()
            with patch.dict(os.environ, {"KNOWLEDGE_BASE_DIR": empty_dir.name}):
                with self.assertRaises(HTTPException) as raised:
                    ask(AskRequest(question="How do I expand a storage pool?"))
                self.assertEqual(raised.exception.status_code, 503)
        finally:
            empty_dir.cleanup()
            clear_api_knowledge_base_cache()

    def test_api_reuses_cached_knowledge_base(self):
        first = get_api_knowledge_base()
        second = get_api_knowledge_base()
        self.assertIs(first, second)

    def test_cache_clear_rebuilds_knowledge_base(self):
        first = get_api_knowledge_base()
        clear_api_knowledge_base_cache()
        second = get_api_knowledge_base()
        self.assertIsNot(first, second)


if __name__ == "__main__":
    unittest.main()
