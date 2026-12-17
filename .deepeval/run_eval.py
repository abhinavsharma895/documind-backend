"""Evaluate DocuMind with DeepEval, using Groq as the judge.

Run from the project root:   uv run python .deepeval/run_eval.py
One metric only:             uv run python .deepeval/run_eval.py faithfulness
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent))  # so `api` and `database` can be imported

# These imports also load .env (database/connection.py does it)
from api.chat_service import NOT_FOUND_ANSWER, _ask_model, retrieve
from database.models import Document, User
from database.session import SessionLocal

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from judge import GroqJudge

EMAIL = os.getenv("EVAL_EMAIL", "")
DOCUMENT = os.getenv("EVAL_DOCUMENT", "Greenfield_Student_Handbook.pdf")
MODE = os.getenv("EVAL_MODE", "hybrid")          # vector / keyword / hybrid
LIMIT = int(os.getenv("EVAL_LIMIT", "5"))        # 0 = all questions

METRICS = {
    "answer_relevancy": AnswerRelevancyMetric,
    "faithfulness": FaithfulnessMetric,
    "contextual_precision": ContextualPrecisionMetric,
    "contextual_recall": ContextualRecallMetric,
}


def find_user_and_document(db):
    user = db.query(User).filter(User.email == EMAIL).first()
    if user is None:
        sys.exit(f"No user with email '{EMAIL}'. Set EVAL_EMAIL.")
    document = (
        db.query(Document)
        .filter(Document.user_id == user.id, Document.filename == DOCUMENT)
        .first()
    )
    if document is None:
        sys.exit(f"'{DOCUMENT}' is not uploaded for {EMAIL}. Upload it first.")
    return user.id, document.id


def ask_documind(db, user_id, document_id, question):
    """Same retrieval and prompt as the app, but with the FULL chunk text."""
    docs = retrieve(db, user_id, question, [document_id], MODE)
    answer = _ask_model(question, docs, []) if docs else NOT_FOUND_ANSWER
    context = [
        f"Source: {d.metadata.get('source')}, page {d.metadata.get('page')}\n{d.page_content}"
        for d in docs
    ]
    return answer, context


def main():
    chosen = sys.argv[1:] or list(METRICS)
    unknown = [name for name in chosen if name not in METRICS]
    if unknown:
        sys.exit(f"Unknown metric(s): {unknown}. Choose from {list(METRICS)}")

    thresholds = json.loads((EVAL_DIR / "thresholds.json").read_text(encoding="utf-8"))
    data = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    questions = data["questions"][:LIMIT or None]

    judge = GroqJudge()
    metrics = {
        name: METRICS[name](
            threshold=thresholds[name], model=judge, include_reason=True, async_mode=False
        )
        for name in chosen
    }

    results, errors = [], 0

    with SessionLocal() as db:
        user_id, document_id = find_user_and_document(db)

        for number, row in enumerate(questions, start=1):
            question = row["input"]
            print(f"\n[{number}/{len(questions)}] {question}")

            try:
                answer, context = ask_documind(db, user_id, document_id, question)
            except Exception as error:
                print("  DocuMind failed:", error)
                errors += 1
                continue
            print("  ANSWER:", answer[:200])

            case = LLMTestCase(
                input=question,
                actual_output=answer,
                expected_output=row["expected_output"],
                retrieval_context=context,
            )

            for name, metric in metrics.items():
                try:
                    metric.measure(case)
                except Exception as error:
                    print(f"  {name}: ERROR {error}")
                    errors += 1
                    continue
                print(f"  {name}: {metric.score:.2f}")
                results.append(
                    {
                        "question": question,
                        "answer": answer,
                        "metric": name,
                        "score": metric.score,
                        "passed": metric.score >= thresholds[name],
                        "reason": metric.reason,
                    }
                )
                time.sleep(2)

            # save after every question, so a rate limit does not lose earlier scores
            (EVAL_DIR / "results_detail.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    averages = {}
    for name in chosen:
        scores = [r["score"] for r in results if r["metric"] == name]
        averages[name] = round(statistics.mean(scores), 3) if scores else None

    (EVAL_DIR / "results.json").write_text(json.dumps(averages, indent=2), encoding="utf-8")
    print("\n========== FINAL RESULTS ==========")
    print(json.dumps(averages, indent=2))

    failed = [n for n, v in averages.items() if v is None or v < thresholds[n]]
    if failed or errors:
        print(f"\nFAILED metrics: {failed}   errors: {errors}")
        sys.exit(1)
    print("\nALL METRICS PASSED!")


if __name__ == "__main__":
    main()
