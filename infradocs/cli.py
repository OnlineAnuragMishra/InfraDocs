import argparse
import json
import os

from .service import answer_question, build_knowledge_base


def main():
    parser = argparse.ArgumentParser(description="Ask the InfraDocs knowledge base.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=int(os.getenv("TOP_K", "4")))
    parser.add_argument("--llm", action="store_true", help="Use optional configured LLM generation")
    args = parser.parse_args()
    kb = build_knowledge_base()
    if not kb.chunks:
        parser.error("No documents found in KNOWLEDGE_BASE_DIR (default: data/knowledge_base).")
    result = answer_question(args.question, kb, args.top_k,
                             float(os.getenv("MIN_RELEVANCE", "0.08")), args.llm)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
