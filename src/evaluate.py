"""Combine deterministic and LLM-as-a-judge scores for HERB predictions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from em_f1_score import (
    evidence_counts,
    f1_from_counts,
    prediction_values_for_f1,
    set_f1_counts,
)
from llm_as_a_judge import (
    DEFAULT_JUDGE_MODEL,
    ContentJudge,
    ContentJudgeProtocol,
    is_content_row,
    judge_content_answers,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
HERB_DIR = ROOT_DIR / "data" / "herb"


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate_predictions(
    dataset: list[dict],
    predictions: list[dict],
    content_judge: ContentJudgeProtocol | None = None,
    judge_workers: int = 1,
) -> dict:
    predictions_by_id = {row["id"]: row for row in predictions}
    has_content = any(
        is_content_row(row)
        and row["id"] in predictions_by_id
        for row in dataset
    )
    if has_content and content_judge is None:
        raise ValueError("A content judge is required to evaluate content answers")

    content_judgements_by_id = (
        judge_content_answers(
            dataset,
            predictions_by_id,
            content_judge,
            workers=judge_workers,
        )
        if content_judge is not None
        else {}
    )

    evaluated = 0
    list_count = 0
    list_counts = [0, 0, 0]
    structured_count = 0
    structured_counts = [0, 0, 0]
    list_counts_by_type: dict[str, list[int]] = {}
    list_count_by_type: dict[str, int] = {}
    content_scores: list[float] = []
    content_judgements: list[dict] = []
    missing: list[str] = []
    evidence_total = [0, 0, 0]
    evidence_by_type: dict[str, list[int]] = {}
    abstention = {
        "answerable_rows": 0,
        "answerable_refused": 0,
        "unanswerable_rows": 0,
        "unanswerable_answered": 0,
    }
    refused_by_type: dict[str, list[int]] = {}

    for row in dataset:
        prediction = predictions_by_id.get(row["id"])
        if prediction is None:
            missing.append(row["id"])
            continue
        evaluated += 1

        row_evidence = evidence_counts(row["citations"], prediction["evidence_ids"])
        type_evidence = evidence_by_type.setdefault(row["type"], [0, 0, 0])
        for index, count in enumerate(row_evidence):
            evidence_total[index] += count
            type_evidence[index] += count

        if row["answerable"]:
            abstention["answerable_rows"] += 1
            refused = not prediction["predicted_answerable"]
            abstention["answerable_refused"] += int(refused)
            type_refused = refused_by_type.setdefault(row["type"], [0, 0])
            type_refused[0] += 1
            type_refused[1] += int(refused)
        else:
            abstention["unanswerable_rows"] += 1
            abstention["unanswerable_answered"] += int(prediction["predicted_answerable"])

        if is_content_row(row):
            judgement = content_judgements_by_id[row["id"]]
            score = judgement.score
            content_scores.append(score)
            content_judgements.append(
                {
                    "id": row["id"],
                    "score": score,
                    "reason": judgement.reason,
                }
            )
        else:
            predicted_values = prediction_values_for_f1(prediction)
            counts = set_f1_counts(
                row["ground_truth"],
                predicted_values,
            )
            list_count += 1
            for index, count in enumerate(counts):
                list_counts[index] += count
            type_counts = list_counts_by_type.setdefault(row["type"], [0, 0, 0])
            for index, count in enumerate(counts):
                type_counts[index] += count
            list_count_by_type[row["type"]] = (
                list_count_by_type.get(row["type"], 0) + 1
            )

            if row["answerable"]:
                structured_count += 1
                for index, count in enumerate(counts):
                    structured_counts[index] += count

    def percent(value: float) -> float:
        return 100 * value

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    structured_micro_f1 = (
        f1_from_counts(*structured_counts)
        if structured_count
        else 0.0
    )
    list_micro_f1 = (
        f1_from_counts(*list_counts)
        if list_count
        else 0.0
    )
    content_score = mean(content_scores)
    answerable_count = structured_count + len(content_scores)
    answerable_score = (
        (
            structured_micro_f1 * structured_count
            + sum(content_scores)
        )
        / answerable_count
        if answerable_count
        else 0.0
    )
    overall_score = (
        (
            list_micro_f1 * list_count
            + sum(content_scores)
        )
        / evaluated
        if evaluated
        else 0.0
    )

    by_type = {
        answer_type: {
            "count": list_count_by_type[answer_type],
            "score": round(percent(f1_from_counts(*counts)), 2),
            "metric": "micro_f1",
        }
        for answer_type, counts in list_counts_by_type.items()
    }
    if content_scores:
        by_type["content"] = {
            "count": len(content_scores),
            "score": round(percent(content_score), 2),
            "metric": "llm_judge",
        }
    evidence_micro_f1 = f1_from_counts(*evidence_total) if evaluated else 0.0
    evidence_hits = evidence_total[0]
    return {
        "evaluated": evaluated,
        "missing": len(missing),
        "overall_score": round(percent(overall_score), 2),
        "answerable_score": round(percent(answerable_score), 2),
        "evidence_micro_f1": round(percent(evidence_micro_f1), 2),
        "evidence_micro_counts": {
            "true_positives": evidence_total[0],
            "false_positives": evidence_total[1],
            "false_negatives": evidence_total[2],
        },
        "evidence_precision": round(
            percent(evidence_hits / max(evidence_hits + evidence_total[1], 1)), 2
        ),
        "evidence_recall": round(
            percent(evidence_hits / max(evidence_hits + evidence_total[2], 1)), 2
        ),
        "evidence_by_type": {
            answer_type: {
                "true_positives": counts[0],
                "false_positives": counts[1],
                "false_negatives": counts[2],
                "f1": round(percent(f1_from_counts(*counts)), 2),
            }
            for answer_type, counts in sorted(evidence_by_type.items())
        },
        "abstention": {
            **abstention,
            "answerable_refused_by_type": {
                answer_type: {"rows": counts[0], "refused": counts[1]}
                for answer_type, counts in sorted(refused_by_type.items())
            },
        },
        "list_micro_f1": round(percent(list_micro_f1), 2),
        "list_micro_counts": {
            "true_positives": list_counts[0],
            "false_positives": list_counts[1],
            "false_negatives": list_counts[2],
        },
        "structured_micro_f1": round(percent(structured_micro_f1), 2),
        "structured_micro_counts": {
            "true_positives": structured_counts[0],
            "false_positives": structured_counts[1],
            "false_negatives": structured_counts[2],
        },
        "content_llm_judge_score": round(content_score, 4),
        "content_llm_judge_percent": round(percent(content_score), 2),
        "content_judge_model": getattr(content_judge, "model", None),
        "by_type": dict(sorted(by_type.items())),
        "content_judgements": content_judgements,
        "missing_ids": missing,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate HERB prediction files")
    parser.add_argument(
        "--split",
        choices=("development", "public", "private"),
        default="development",
    )
    parser.add_argument("--predictions", type=Path)
    parser.add_argument(
        "--judge-model",
        default=os.getenv("OPENAI_JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--evaluation-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = HERB_DIR / f"{args.split}.jsonl"
    dataset = load_jsonl(dataset_path)
    if args.limit is not None:
        dataset = dataset[: args.limit]

    predictions_path = args.predictions or HERB_DIR / "results" / f"{args.split}.jsonl"
    predictions = load_jsonl(predictions_path)
    has_content = any(
        isinstance(row["ground_truth"], str)
        for row in dataset
    )
    content_judge = ContentJudge(args.judge_model) if has_content else None
    report = evaluate_predictions(
        dataset,
        predictions,
        content_judge=content_judge,
        judge_workers=max(1, args.workers),
    )

    evaluation_output = args.evaluation_output or predictions_path.with_name(
        f"{predictions_path.stem}_evaluation.json"
    )
    evaluation_output.parent.mkdir(parents=True, exist_ok=True)
    evaluation_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Evaluation report: {evaluation_output}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
