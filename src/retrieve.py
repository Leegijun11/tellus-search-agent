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
TypedRetriever = Callable[..., tuple[str, list[str]]]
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
    top_k: int | None = None,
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
    return scored[: TOP_K if top_k is None else top_k]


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
    top_k: int | None = None,
) -> tuple[str, list[str]]:
    results = search_bm25(index, question, top_k=top_k)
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


PR_TOP_K = 30
PERSON_PR_TOP_K = 20


def pr_matches(artifact: Artifact, pr_filter: dict[str, str]) -> bool:
    """Check a PR record's status fields (not its topic) against a status filter."""
    text = artifact["text"]
    state = re.search(r"^State: (\w+)", text, flags=re.MULTILINE)
    merged = re.search(r"^Merged: (\w+)", text, flags=re.MULTILINE)
    approved = re.search(r"^- APPROVED by", text, flags=re.MULTILINE) is not None
    if pr_filter.get("state", "any") != "any":
        if (state.group(1).lower() if state else "") != pr_filter["state"]:
            return False
    if pr_filter.get("merged", "any") != "any":
        if (merged is not None and merged.group(1).lower() == "true") != (
            pr_filter["merged"] == "yes"
        ):
            return False
    if pr_filter.get("approved", "any") != "any":
        if approved != (pr_filter["approved"] == "yes"):
            return False
    return True


def document_table(documents: list[Artifact], grouped: bool = False) -> tuple[str, list[str]]:
    """List every document of a product with its type and author, for role lookups."""
    rows = []
    for document in documents:
        fields = dict(
            re.findall(r"^(Type|Date|Author): (.*)$", document["text"], flags=re.MULTILINE)
        )
        rows.append(
            (
                fields.get("Type", ""),
                document["evidence_id"],
                fields.get("Author", ""),
                fields.get("Date", ""),
            )
        )
    document_ids = [document["evidence_id"] for document in documents]
    if grouped:
        lines = ["[Documents of this product, grouped by type: Evidence ID | author | date]"]
        for document_type in sorted({row[0] for row in rows}):
            lines.append(f"## {document_type}")
            lines.extend(
                f"- {evidence_id} | {author} | {date}"
                for type_, evidence_id, author, date in rows
                if type_ == document_type
            )
        return "\n".join(lines), document_ids
    lines = ["[Documents of this product: Evidence ID | type | author | date]"]
    lines.extend(
        f"- {evidence_id} | {type_} | {author} | {date}" for type_, evidence_id, author, date in rows
    )
    return "\n".join(lines), document_ids


def create_typed_retriever(
    data_dir: Path = PREPROCESSED_DIR,
    route_pr: bool = False,
    person_docs: bool = False,
    group_docs: bool = False,
    route_url: bool = False,
) -> TypedRetriever:
    """Retrieve per answer type: PR questions search PR records only; person questions
    also get the product's document table and PR records."""
    cache: dict[str, tuple[BM25Index, BM25Index, list[Artifact], tuple[str, list[str]]]] = {}

    def retrieve_typed(
        product: str,
        question: str,
        answer_type: str,
        pr_filter: dict[str, str] | None = None,
    ) -> tuple[str, list[str]]:
        if product not in cache:
            artifacts = load_preprocessed_artifacts(
                product,
                data_dir=data_dir,
            )
            prs = [a for a in artifacts if a["source"] == "prs"]
            cache[product] = (
                build_bm25_index(artifacts),
                build_bm25_index(prs),
                prs,
                document_table([a for a in artifacts if a["source"] == "documents"], group_docs),
            )
        index, pr_index, prs, table = cache[product]

        if route_url and answer_type == "url":
            # A product has few URL records (about 20-30); show all of them as candidates.
            urls = [a for a in load_preprocessed_artifacts(product, data_dir=data_dir) if a["source"] == "urls"]
            return format_retrieved_context([(0.0, a) for a in urls])
        if route_pr and answer_type == "pr":
            if pr_filter:
                # Filter by status fields first, then rank the survivors by topic.
                matching = [a for a in prs if pr_matches(a, pr_filter)]
                if matching:
                    return retrieve_bm25(build_bm25_index(matching), question, top_k=PR_TOP_K)
            return retrieve_bm25(pr_index, question, top_k=PR_TOP_K)
        if person_docs and answer_type == "person":
            merged = {
                artifact["evidence_id"]: (score, artifact)
                for score, artifact in (
                    search_bm25(index, question) + search_bm25(pr_index, question, PERSON_PR_TOP_K)
                )
            }
            context, evidence_ids = format_retrieved_context(list(merged.values()))
            table_text, document_ids = table
            return (
                f"{table_text}\n\n---\n\n{context}",
                list(dict.fromkeys(document_ids + evidence_ids)),
            )
        return retrieve_bm25(index, question)

    return retrieve_typed


def create_author_lookup(
    data_dir: Path = PREPROCESSED_DIR,
) -> Callable[[str, str], str | None]:
    """Return the author's employee ID of a record (document, PR, Slack message), if any."""
    cache: dict[str, dict[str, str]] = {}

    def author_of(product: str, evidence_id: str) -> str | None:
        if product not in cache:
            authors: dict[str, str] = {}
            for artifact in load_preprocessed_artifacts(product, data_dir=data_dir):
                match = re.search(
                    r"^Author: (eid_[0-9a-f]+)", artifact["text"], flags=re.MULTILINE
                )
                if match:
                    authors[artifact["evidence_id"]] = match.group(1)
            cache[product] = authors
        return cache[product].get(evidence_id)

    return author_of


def create_document_lookup(
    data_dir: Path = PREPROCESSED_DIR,
) -> Callable[[str], list[dict[str, str]]]:
    """Return a product's documents as {id, type, date, author} dicts."""
    cache: dict[str, list[dict[str, str]]] = {}

    def documents_of(product: str) -> list[dict[str, str]]:
        if product not in cache:
            documents = []
            for artifact in load_preprocessed_artifacts(product, data_dir=data_dir):
                if artifact["source"] != "documents":
                    continue
                fields = dict(
                    re.findall(r"^(Type|Date|Author): (.*)$", artifact["text"], flags=re.MULTILINE)
                )
                documents.append(
                    {
                        "id": artifact["evidence_id"],
                        "type": fields.get("Type", "").strip(),
                        "date": fields.get("Date", "").strip(),
                        "author": fields.get("Author", "").strip(),
                    }
                )
            cache[product] = documents
        return cache[product]

    return documents_of


GROUP_SEARCH_K = 30
GROUP_CHANNELS = 5
GROUP_MAX_CANDIDATES = 110


def group_digest(members: list[Artifact]) -> str:
    """A short text for one group: the channel-day of Slack messages, or the start of a record."""
    first = members[0]["text"]
    if members[0]["source"] != "slack":
        return f"{members[0]['source']} :: " + first.replace("\n", " ")[:500]
    channel = re.search(r"Channel: (.*)", first)
    day = re.search(r"Timestamp: (\S+)", first)
    messages = []
    for member in members:
        author = re.search(r"Author: (\S+)", member["text"])
        body = member["text"].split("Message:", 1)[-1].strip().replace("\n", " ")
        messages.append(f"{author.group(1) if author else ''}: {body[:140]}")
    head = f"Slack #{channel.group(1) if channel else ''} {day.group(1)[:10] if day else ''}"
    return f"{head} :: " + " || ".join(messages)[:700]


def create_group_candidates(
    data_dir: Path = PREPROCESSED_DIR,
) -> Callable[[str, str], list[tuple[str, str, list[str]]]]:
    """Candidate groups for a question: every channel-day of the channels that hold the best
    BM25 hits, plus the best hits that are not Slack. Returns (group, digest, record IDs)."""
    cache: dict[str, tuple[BM25Index, BM25Index, dict[str, list[Artifact]], dict[str, set[str]], dict[str, str | None], dict[str, str]]] = {}

    def candidates_of(product: str, question: str) -> list[tuple[str, str, list[str]]]:
        if product not in cache:
            artifacts = load_preprocessed_artifacts(product, data_dir=data_dir)
            group_of: dict[str, str] = {}
            channel_of: dict[str, str | None] = {}
            groups: dict[str, list[Artifact]] = {}
            channel_groups: dict[str, set[str]] = {}
            for artifact in artifacts:
                group = artifact.get("group", artifact["key"])
                channel = re.search(r"^Channel ID: (\S+)", artifact["text"], flags=re.MULTILINE)
                group_of[artifact["evidence_id"]] = group
                channel_of[artifact["evidence_id"]] = channel.group(1) if channel else None
                groups.setdefault(group, []).append(artifact)
                if channel:
                    channel_groups.setdefault(channel.group(1), set()).add(group)
            group_index = build_bm25_index(
                [
                    {
                        "key": group,
                        "evidence_id": group,
                        "source": members[0]["source"],
                        "text": "\n".join(member["text"] for member in members),
                    }
                    for group, members in groups.items()
                ]
            )
            cache[product] = (
                build_bm25_index(artifacts),
                group_index,
                groups,
                channel_groups,
                channel_of,
                group_of,
            )
        index, group_index, groups, channel_groups, channel_of, group_of = cache[product]

        channel_scores: Counter[str] = Counter()
        chosen: set[str] = set()
        hits = search_bm25(index, question, GROUP_SEARCH_K)
        for score, artifact in hits:
            channel = channel_of[artifact["evidence_id"]]
            if channel:
                channel_scores[channel] += score
            else:
                chosen.add(group_of[artifact["evidence_id"]])
        for channel, _ in channel_scores.most_common(GROUP_CHANNELS):
            chosen |= channel_groups[channel]

        group_scores = {
            artifact["key"]: score
            for score, artifact in search_bm25(group_index, question, top_k=len(groups))
        }
        ranked = sorted(chosen, key=lambda group: (-group_scores.get(group, 0.0), group))
        return [
            (group, group_digest(groups[group]), [m["evidence_id"] for m in groups[group]])
            for group in ranked[:GROUP_MAX_CANDIDATES]
        ]

    return candidates_of


def create_url_tools(
    data_dir: Path = PREPROCESSED_DIR,
) -> tuple[Callable[[str], tuple[str, list[str]]], Callable[[str, str], list[tuple[str, str]]]]:
    """Return (url_context, sharers): a product's URL records as candidates, and the Slack
    messages (record ID, author) that contain a given URL."""
    cache: dict[str, tuple[list[Artifact], list[Artifact]]] = {}

    def load(product: str) -> tuple[list[Artifact], list[Artifact]]:
        if product not in cache:
            artifacts = load_preprocessed_artifacts(product, data_dir=data_dir)
            cache[product] = (
                [a for a in artifacts if a["source"] == "urls"],
                [a for a in artifacts if a["source"] == "slack"],
            )
        return cache[product]

    def url_context(product: str) -> tuple[str, list[str]]:
        return format_retrieved_context([(0.0, a) for a in load(product)[0]])

    def sharers(product: str, url: str) -> list[tuple[str, str]]:
        tail = url.split("/archives/", 1)[-1] if "/archives/" in url else url
        found = []
        for message in load(product)[1]:
            if url in message["text"] or tail in message["text"]:
                author = re.search(r"^Author: (eid_[0-9a-f]+)", message["text"], flags=re.MULTILINE)
                if author:
                    found.append((message["evidence_id"], author.group(1)))
        return found

    return url_context, sharers


def create_record_text(
    data_dir: Path = PREPROCESSED_DIR,
) -> Callable[[str, str], str]:
    """Return the full text of a record by its evidence ID."""
    cache: dict[str, dict[str, str]] = {}

    def text_of(product: str, evidence_id: str) -> str:
        if product not in cache:
            cache[product] = {
                a["evidence_id"]: a["text"]
                for a in load_preprocessed_artifacts(product, data_dir=data_dir)
            }
        return cache[product].get(evidence_id, "")

    return text_of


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
