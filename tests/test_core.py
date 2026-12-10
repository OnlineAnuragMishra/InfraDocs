import unittest

from infradocs.core import KnowledgeBase, chunk_text, grounded_answer


class InfraDocsTests(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase([
            ("storage.md", "Check pool capacity and health alerts before expanding a storage pool."),
            ("backup.md", "Verify recent backups and test restores before planned maintenance."),
        ], chunk_size=50, overlap=5)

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


if __name__ == "__main__":
    unittest.main()
