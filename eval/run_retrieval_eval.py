"""Evaluate retrieval quality against eval/questions.json.

For every answerable question, checks whether each expected source
(doc + clause) appears among the top config.RERANK_TOP_N results and
reports recall@N per question and overall, plus every miss. For every
question (answerable and unanswerable), prints the top rerank score, so
the two populations' score distributions can be compared when choosing
config.RELEVANCE_THRESHOLD.
"""

import json
import re
from pathlib import Path

from src import config
from src.retrieval.search import search

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"


def _normalize_clause(clause: str) -> str:
    return re.sub(r"\s+", " ", clause.replace(",", "").strip().lower())


def _source_in_results(source: dict, results: list[dict]) -> bool:
    target_clause = _normalize_clause(source["clause"])
    for chunk in results:
        if chunk["doc_name"] != source["doc"]:
            continue
        if _normalize_clause(chunk.get("clause") or "") == target_clause:
            return True
    return False


def run_eval(questions: list[dict]) -> dict:
    per_question_recall = []
    misses = []
    total_hits = 0
    total_expected = 0
    per_question_scores = []
    answerable_scores = []
    unanswerable_scores = []

    for q in questions:
        results = search(q["question"])
        top_score = results[0]["rerank_score"] if results else float("-inf")
        per_question_scores.append(
            {"question_id": q["id"], "answerable": q["answerable"], "top_score": top_score}
        )

        if not q["answerable"]:
            unanswerable_scores.append(top_score)
            continue

        answerable_scores.append(top_score)
        sources = q["sources"]
        hits = 0
        for source in sources:
            if _source_in_results(source, results):
                hits += 1
            else:
                misses.append(
                    {
                        "question_id": q["id"],
                        "question": q["question"],
                        "doc": source["doc"],
                        "clause": source["clause"],
                    }
                )
        recall = hits / len(sources) if sources else 0.0
        per_question_recall.append(
            {"question_id": q["id"], "hits": hits, "expected": len(sources), "recall": recall}
        )
        total_hits += hits
        total_expected += len(sources)

    overall_micro_recall = total_hits / total_expected if total_expected else 0.0
    overall_macro_recall = (
        sum(p["recall"] for p in per_question_recall) / len(per_question_recall)
        if per_question_recall
        else 0.0
    )

    return {
        "per_question_recall": per_question_recall,
        "misses": misses,
        "overall_micro_recall": overall_micro_recall,
        "overall_macro_recall": overall_macro_recall,
        "per_question_scores": per_question_scores,
        "answerable_scores": answerable_scores,
        "unanswerable_scores": unanswerable_scores,
    }


def _stats(scores: list[float]) -> dict:
    if not scores:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan")}
    return {"min": min(scores), "max": max(scores), "mean": sum(scores) / len(scores)}


def main() -> None:
    data = json.loads(QUESTIONS_PATH.read_text())
    questions = data["questions"]
    n = config.RERANK_TOP_N

    results = run_eval(questions)

    print(f"=== Recall@{n} (answerable questions) ===")
    for p in results["per_question_recall"]:
        print(f"  {p['question_id']}: {p['hits']}/{p['expected']} ({p['recall']:.2f})")

    print()
    print(f"Overall recall@{n} (micro, hits / total expected sources): {results['overall_micro_recall']:.3f}")
    print(f"Overall recall@{n} (macro, mean of per-question recall):   {results['overall_macro_recall']:.3f}")

    print()
    if results["misses"]:
        print("Misses:")
        for m in results["misses"]:
            print(f"  [{m['question_id']}] {m['doc']}  clause {m['clause']!r}  -- {m['question']}")
    else:
        print("No misses.")

    print()
    print("=== Top rerank score per question ===")
    for p in results["per_question_scores"]:
        label = "answerable  " if p["answerable"] else "unanswerable"
        print(f"  {p['question_id']} ({label}): top_score={p['top_score']:.4f}")

    a_stats = _stats(results["answerable_scores"])
    u_stats = _stats(results["unanswerable_scores"])
    print()
    print(
        f"Answerable   top scores: min={a_stats['min']:.4f} max={a_stats['max']:.4f} mean={a_stats['mean']:.4f}"
    )
    print(
        f"Unanswerable top scores: min={u_stats['min']:.4f} max={u_stats['max']:.4f} mean={u_stats['mean']:.4f}"
    )


if __name__ == "__main__":
    main()
