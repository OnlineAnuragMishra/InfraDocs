import os
import unittest
from unittest.mock import patch

from infradocs.core import KnowledgeBase, chunk_text, grounded_answer


class InfraDocsTests(unittest.TestCase):
    def setUp(self):
        self.retrieval_mode = patch.dict(os.environ, {"RETRIEVAL_MODE": "tfidf"})
        self.retrieval_mode.start()
        self.kb = KnowledgeBase([
            ("storage.md", "Check pool capacity and health alerts before expanding a storage pool."),
            ("backup.md", "Verify recent backups and test restores before planned maintenance."),
        ], chunk_size=50, overlap=5)

    def tearDown(self):
        self.retrieval_mode.stop()

    def test_chunk_overlap(self):
        self.assertEqual(chunk_text("one two three four five six", 4, 1),
                         ["one two three four", "four five six"])

    def test_invalid_chunk_settings(self):
        with self.assertRaises(ValueError):
            chunk_text("words", 2, 2)

    def test_retrieval_finds_relevant_document(self):
        results = self.kb.search("storage pool capacity")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "storage.md")

    def test_answer_has_citation(self):
        result = grounded_answer(self.kb.search("storage pool capacity"), 0.01)
        self.assertFalse(result["abstained"])
        self.assertIn("storage.md", result["citations"][0])

    def test_abstains_without_evidence(self):
        result = grounded_answer(self.kb.search("quantum banana recipes"), 0.01)
        self.assertTrue(result["abstained"])

    def test_semantic_retrieval_returns_semantic_index_results(self):
        records = [{
            "text": "Check storage pool capacity before expansion.",
            "source": "storage.md",
            "chunk_id": 1,
            "score": 0.91,
        }]
        class FakeSemanticIndex:
            def __init__(self, *args, **kwargs):
                pass
            def search(self, question, top_k):
                return records[:top_k]

        with patch.dict(os.environ, {"RETRIEVAL_MODE": "semantic"}):
            with patch("infradocs.semantic.SemanticIndex", FakeSemanticIndex):
                kb = KnowledgeBase([
                    ("storage.md", "Check storage pool capacity before expansion.")
                ])
        results = kb.search("How much room is left in the storage pool?")
        self.assertEqual(results[0].chunk.source, "storage.md")
        self.assertEqual(results[0].score, 0.91)

    def test_semantic_search_failure_falls_back_to_tfidf(self):
        class BrokenSemanticIndex:
            def __init__(self, *args, **kwargs):
                pass
            def search(self, question, top_k):
                raise RuntimeError("simulated vector database outage")

        with patch.dict(os.environ, {"RETRIEVAL_MODE": "semantic"}):
            with patch("infradocs.semantic.SemanticIndex", BrokenSemanticIndex):
                kb = KnowledgeBase([
                    ("storage.md", "Check storage pool capacity before expansion.")
                ])
        results = kb.search("storage pool capacity")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "storage.md")

    def test_semantic_initialization_failure_falls_back_to_tfidf(self):
        with patch.dict(os.environ, {"RETRIEVAL_MODE": "semantic"}):
            with patch("infradocs.semantic.SemanticIndex",
                       side_effect=RuntimeError("simulated model unavailable")):
                kb = KnowledgeBase([
                    ("storage.md", "Check storage pool capacity before expansion.")
                ])
        self.assertEqual(kb.semantic, None)
        self.assertTrue(kb.search("storage pool capacity"))


if __name__ == "__main__":
    unittest.main()
