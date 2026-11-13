"""Functional BM25 retrieval over preprocessed HERB product records."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
from typing import Callable

from data_preprocess import (
    Artifact,
    PREPROCESSED_DIR,
    load_preprocessed_artifacts,
)


TOKEN_PATTERN = re.compile(r"\w+")
TOP_K = 10

BM25Index = tuple[
    list[Artifact],
    list[Counter[str]],
    Counter[str],
    list[int],
    float,
]
SearchResult = tuple[float, Artifact]
Retriever = Callable[[str, str], tuple[str, list[str]]]
Expander = Callable[[str, list[str]], list[str]]


def build_bm25_index(artifacts: list[Artifact]) -> BM25Index:
    term_frequencies: list[Counter[str]] = []
    document_frequencies: Counter[str] = Counter()
    document_lengths: list[int] = []

    for artifact in artifacts:
        terms = TOKEN_PATTERN.findall(artifact["text"].lower())
        frequencies = Counter(terms)
        term_frequencies.append(frequencies)
        document_lengths.append(len(terms))
        document_frequencies.update(frequencies.keys())

    average_length = sum(document_lengths) / max(len(document_lengths), 1)
    return (
        artifacts,
        term_frequencies,
        document_frequencies,
        document_lengths,
        average_length,
    )


def search_bm25(
    index: BM25Index,
    query: str,
) -> list[SearchResult]:
    query_terms = set(TOKEN_PATTERN.findall(query.lower()))
    if not query_terms:
        return []

    artifacts, term_frequencies, document_frequencies, lengths, average_length = index
    total_documents = len(artifacts)
    k1 = 1.5
    b = 0.75
    scored: list[SearchResult] = []

    for position, artifact in enumerate(artifacts):
        frequencies = term_frequencies[position]
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            document_frequency = document_frequencies[term]
            inverse_frequency = math.log(
                1
                + (total_documents - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            denominator = frequency + k1 * (
                1 - b + b * lengths[position] / max(average_length, 1)
            )
            score += inverse_frequency * frequency * (k1 + 1) / denominator

        if score > 0:
            scored.append((score, artifact))

    scored.sort(key=lambda result: (-result[0], result[1]["key"]))
    return scored[:TOP_K]


def format_retrieved_context(results: list[SearchResult]) -> tuple[str, list[str]]:
    context_blocks = [
        (
            f"[Evidence ID: {artifact['evidence_id']} | {artifact['source']}]\n"
            f"{artifact['text']}"
        )
        for _, artifact in results
    ]
    evidence_ids = [artifact["evidence_id"] for _, artifact in results]
    return "\n\n---\n\n".join(context_blocks), evidence_ids


def retrieve_bm25(
    index: BM25Index,
    question: str,
) -> tuple[str, list[str]]:
    results = search_bm25(index, question)
    return format_retrieved_context(results)


def create_retriever(
    data_dir: Path = PREPROCESSED_DIR,
) -> Retriever:
    index_cache: dict[str, BM25Index] = {}

    def retrieve_product(product: str, question: str) -> tuple[str, list[str]]:
        if product not in index_cache:
            artifacts = load_preprocessed_artifacts(
                product,
                data_dir=data_dir,
            )
            index_cache[product] = build_bm25_index(artifacts)
        return retrieve_bm25(index_cache[product], question)

    return retrieve_product


def create_expander(
    data_dir: Path = PREPROCESSED_DIR,
) -> Expander:
    """Expand evidence IDs to every record in the same group (e.g. Slack channel-day)."""
    group_cache: dict[str, tuple[dict[str, str], dict[str, list[str]]]] = {}

    def expand_product(product: str, evidence_ids: list[str]) -> list[str]:
        if product not in group_cache:
            artifacts = load_preprocessed_artifacts(
                product,
                data_dir=data_dir,
            )
            group_of: dict[str, str] = {}
            members: dict[str, list[str]] = {}
            for artifact in artifacts:
                group = artifact.get("group", artifact["key"])
                group_of[artifact["evidence_id"]] = group
                members.setdefault(group, []).append(artifact["evidence_id"])
            group_cache[product] = (group_of, members)

        group_of, members = group_cache[product]
        expanded: list[str] = []
        for evidence_id in evidence_ids:
            expanded.extend(members.get(group_of.get(evidence_id, ""), [evidence_id]))
        return list(dict.fromkeys(expanded))

    return expand_product
