"""Run the full answer pipeline (retrieval + Claude + quote verification)
against every question in eval/questions.json and report auto metrics.
"""

import json
from pathlib import Path

from src.generation.answer import answer

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"


def _refused(result: dict) -> bool:
    return result["found"] is False


def _answered_with_expected_doc(result: dict, question: dict) -> bool:
    if result["found"] is not True or not result["quotes"]:
        return False
    expected_docs = {s["doc"] for s in question["sources"]}
    return any(q["doc_name"] in expected_docs for q in result["quotes"])


def run_eval(questions: list[dict]) -> list[dict]:
    return [{"question": q, "result": answer(q["question"])} for q in questions]


def _format_pages(obj: dict) -> str:
    return f"{obj['page_start']}" if obj["page_start"] == obj["page_end"] else f"{obj['page_start']}-{obj['page_end']}"


def _print_question_block(q: dict, result: dict) -> None:
    label = "answerable" if q["answerable"] else "unanswerable"
    print(f"[{q['id']}] ({label}) {q['question']}")
    print(f"  Our answer: {result['answer']}")
    if result.get("quotes"):
        print("  Quotes:")
        for quote in result["quotes"]:
            pages = _format_pages(quote)
            print(
                f"    - [{quote['chunk_id']}] {quote['doc_name']} | {quote['clause']} | "
                f"pages {pages}: \"{quote['text']}\""
            )
    else:
        print("  Quotes: (none)")
    print(f"  Expected answer: {q['expected_answer']}")
    flags = []
    if result.get("verification_failed"):
        flags.append("verification_failed")
    if result.get("reason"):
        flags.append(result["reason"])
    print(f"  Flags: {', '.join(flags) if flags else '(none)'}")
    print()


def main() -> None:
    data = json.loads(QUESTIONS_PATH.read_text())
    questions = data["questions"]

    records = run_eval(questions)

    print("=== Full output, all 30 questions ===\n")
    for rec in records:
        _print_question_block(rec["question"], rec["result"])

    unanswerable = [r for r in records if not r["question"]["answerable"]]
    answerable = [r for r in records if r["question"]["answerable"]]

    correct_refusals = sum(1 for r in unanswerable if _refused(r["result"]))
    correct_answers = sum(
        1 for r in answerable if _answered_with_expected_doc(r["result"], r["question"])
    )
    verification_failures = sum(1 for r in records if r["result"].get("verification_failed"))

    print("=== Auto metrics ===")
    print(f"Unanswerable questions refused correctly: {correct_refusals}/{len(unanswerable)}")
    print(
        "Answerable questions answered with verified quotes from an expected doc: "
        f"{correct_answers}/{len(answerable)}"
    )
    print(f"Verification failures (any question): {verification_failures}/{len(records)}")


if __name__ == "__main__":
    main()
