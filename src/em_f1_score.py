"""Deterministic exact-match and set-F1 scoring."""

from __future__ import annotations

from typing import Iterable
import unicodedata


F1Counts = tuple[int, int, int]
UNANSWERABLE_VALUE = "unanswerable"


def normalize_value(value: object) -> str:
    """Lowercase, drop punctuation, and collapse whitespace (the server's value rule)."""
    text = "".join(
        char for char in str(value).lower() if not unicodedata.category(char).startswith("P")
    )
    return " ".join(text.split())


def prediction_values_for_f1(prediction: dict) -> list[str]:
    """Convert a prediction into the value list used by deterministic F1."""
    if not prediction["predicted_answerable"]:
        return [UNANSWERABLE_VALUE]

    values = prediction["predicted_values"]
    if values:
        return values

    answer = prediction.get("predicted_answer", "").strip()
    return [answer] if answer else []


def exact_match(reference: Iterable[str], prediction: Iterable[str]) -> float:
    """Return 1 when the two normalized value sets match, otherwise 0."""
    true_set = {normalize_value(value) for value in reference}
    predicted_set = {normalize_value(value) for value in prediction}
    return float(true_set == predicted_set)


def set_f1(reference: Iterable[str], prediction: Iterable[str]) -> float:
    """Compute set F1 over normalized values."""
    return f1_from_counts(*set_f1_counts(reference, prediction))


def set_f1_counts(
    reference: Iterable[str],
    prediction: Iterable[str],
) -> F1Counts:
    """Return true-positive, false-positive, and false-negative counts."""
    true_set = {normalize_value(value) for value in reference}
    predicted_set = {normalize_value(value) for value in prediction}
    return _set_counts(true_set, predicted_set)


def evidence_counts(
    reference: Iterable[str],
    prediction: Iterable[str],
) -> F1Counts:
    """Return counts over exact, case-sensitive record IDs (no normalization)."""
    return _set_counts({str(value) for value in reference}, {str(value) for value in prediction})


def _set_counts(true_set: set[str], predicted_set: set[str]) -> F1Counts:
    true_positives = len(true_set & predicted_set)
    false_positives = len(predicted_set - true_set)
    false_negatives = len(true_set - predicted_set)
    return true_positives, false_positives, false_negatives


def f1_from_counts(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> float:
    """Compute F1 from aggregated confusion counts."""
    denominator = 2 * true_positives + false_positives + false_negatives
    return 2 * true_positives / denominator if denominator else 1.0


def micro_set_f1(
    answer_pairs: Iterable[tuple[Iterable[str], Iterable[str]]],
) -> float:
    """Compute micro F1 by aggregating counts across answer pairs."""
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    for reference, prediction in answer_pairs:
        counts = set_f1_counts(reference, prediction)
        true_positives += counts[0]
        false_positives += counts[1]
        false_negatives += counts[2]
    return f1_from_counts(true_positives, false_positives, false_negatives)
