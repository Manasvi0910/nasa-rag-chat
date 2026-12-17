#!/usr/bin/env python3
"""
Batch evaluation runner for the NASA RAG Chat system.

Loads questions (and reference answers) from evaluation_dataset.txt, runs each
one through the full pipeline (rag_client -> llm_client -> ragas_evaluator),
and prints a per-question summary plus an aggregate (mean) for each RAGAS
metric. Also rewrites evaluation_dataset.txt in place, filling in the
"System answer" / "RAGAS scores" lines with the real output of this run.
"""

import argparse
import os
import re
import statistics
from pathlib import Path
from typing import Dict, List

import rag_client
import llm_client
import ragas_evaluator


def parse_dataset(path: Path) -> List[Dict[str, str]]:
    """Parse evaluation_dataset.txt into a list of question blocks."""
    text = path.read_text(encoding="utf-8")
    blocks = []
    current = {}
    category = None

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## Category:"):
            category = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("Q:"):
            if current:
                blocks.append(current)
            current = {"category": category, "question": stripped[2:].strip()}
        elif stripped.startswith("Expected answer:") and current:
            current["expected_answer"] = stripped.split(":", 1)[1].strip()

    if current:
        blocks.append(current)

    return blocks


def run_pipeline(question: str, openai_key: str, collection, n_results: int, model: str):
    docs_result = rag_client.retrieve_documents(collection, question, n_results=n_results)

    documents, metadatas = [], []
    if docs_result and docs_result.get("documents"):
        documents = docs_result["documents"][0]
        metadatas = docs_result["metadatas"][0]

    context = rag_client.format_context(documents, metadatas)
    answer = llm_client.generate_response(openai_key, question, context, [], model=model)

    return answer, documents


def rewrite_dataset_with_results(path: Path, results: List[Dict]):
    """Rewrite evaluation_dataset.txt, filling in System answer / RAGAS scores lines."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    out_lines = []
    result_iter = iter(results)
    current_result = None

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Q:"):
            current_result = next(result_iter, None)
            out_lines.append(line)
        elif stripped.startswith("System answer:") and current_result:
            out_lines.append(f"System answer: {current_result['answer']}")
        elif stripped.startswith("RAGAS scores:") and current_result:
            scores_str = ", ".join(
                f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in current_result["scores"].items()
            )
            out_lines.append(f"RAGAS scores: {scores_str}")
        else:
            out_lines.append(line)

    path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Batch-evaluate the NASA RAG chat system")
    parser.add_argument("--dataset", default="evaluation_dataset.txt")
    parser.add_argument("--chroma-dir", default="./chroma_db_openai")
    parser.add_argument("--collection-name", default="nasa_space_missions_text")
    parser.add_argument("--n-results", type=int, default=3)
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--openai-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--write-back", action="store_true",
                        help="Rewrite evaluation_dataset.txt with real system answers/scores")
    args = parser.parse_args()

    if not args.openai_key:
        raise SystemExit("OPENAI_API_KEY not set and --openai-key not provided")

    os.environ["CHROMA_OPENAI_API_KEY"] = args.openai_key

    dataset_path = Path(args.dataset)
    questions = parse_dataset(dataset_path)
    if not questions:
        raise SystemExit(f"No questions found in {dataset_path}")

    collection, success, error = rag_client.initialize_rag_system(
        args.chroma_dir, args.collection_name
    )
    if not success:
        raise SystemExit(f"Failed to initialize RAG system: {error}")

    results = []
    metric_values: Dict[str, List[float]] = {}

    for item in questions:
        question = item["question"]
        reference = item.get("expected_answer")

        answer, documents = run_pipeline(
            question, args.openai_key, collection, args.n_results, args.model
        )
        scores = ragas_evaluator.evaluate_response_quality(
            question, answer, documents, reference=reference
        )

        results.append({"question": question, "category": item.get("category"),
                        "answer": answer, "scores": scores})

        print(f"\n=== [{item.get('category')}] {question}")
        print(f"Answer: {answer}")
        print(f"Scores: {scores}")

        for k, v in scores.items():
            if isinstance(v, (int, float)):
                metric_values.setdefault(k, []).append(v)

    print("\n" + "=" * 60)
    print("AGGREGATE (mean across all questions)")
    print("=" * 60)
    for metric, values in metric_values.items():
        print(f"{metric}: mean={statistics.mean(values):.3f}  n={len(values)}")

    if args.write_back:
        rewrite_dataset_with_results(dataset_path, results)
        print(f"\nWrote system answers/scores back into {dataset_path}")


if __name__ == "__main__":
    main()
