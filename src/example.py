import argparse
import json
import os
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from retrieve import (
    Expander,
    Retriever,
    TypedRetriever,
    create_expander,
    create_author_lookup,
    create_document_lookup,
    create_group_candidates,
    create_record_text,
    create_url_tools,
    create_retriever,
    create_typed_retriever,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
HERB_DIR = ROOT_DIR / "data" / "herb"
DATA_DIR = HERB_DIR / "preprocessed"
DEFAULT_MODEL = "gpt-5.6-luna"
OUTPUT_PATHS = {
    "development": HERB_DIR / "results" / "development.jsonl",
    "public": HERB_DIR / "results" / "public.jsonl",
    "private": HERB_DIR / "results" / "private.jsonl",
    "challenge": HERB_DIR / "results" / "challenge.jsonl",
}
DATASET_PATHS = {"challenge": HERB_DIR / "challenge_template.jsonl"}
UNANSWERABLE_VALUE = "unanswerable"

CONTEXT_SEPARATOR = "\n\n---\n\n"
URL_PATTERN = re.compile(r"https?://[^\s)\]}>\"']+")
EMPLOYEE_PATTERN = re.compile(r"\beid_[0-9a-f]+\b", re.IGNORECASE)

GraphState = TypedDict(
    "GraphState",
    {
        "question": str,
        "product": str,
        "answer_type": str,
        "context": str,
        "retrieved_ids": list[str],
        "predicted_answerable": bool,
        "predicted_values": list[str],
        "predicted_answer": str,
        "evidence_ids": list[str],
        "raw_response": dict[str, Any],
        "pr_filter": dict[str, str] | None,
        "evidence_seed_ids": list[str],
    },
    total=False,
)


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answerable: bool = Field(description="Whether the evidence directly supports an answer.")
    values: list[str] = Field(
        description=(
            'Structured answer values; use ["unanswerable"] when answerable=false, '
            "and leave empty for answerable content answers."
        )
    )
    answer: str = Field(description="Prose answer; empty for structured answers.")
    evidence_ids: list[str] = Field(description="IDs of records that directly support the answer.")


class ConditionCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    condition: str = Field(description="One condition that the question imposes.")
    kind: Literal["target", "output", "qualifier"] = Field(
        description=(
            "target: where the answer must come from (the product, the document or artifact "
            "type, a named company or customer, or the named role or party that made a "
            "specific statement or report). output: what the answer should consist of (the "
            "kind of items requested, such as employee IDs, links, or names), including any "
            "description of the people or items being asked for. qualifier: any other "
            "restriction (time frame, status, count, superlative)."
        )
    )
    supported: bool = Field(
        description="True only if a retrieved record explicitly matches this exact condition."
    )
    evidence_id: str = Field(
        description="ID of the record that matches the condition; empty when unsupported."
    )


class CheckedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conditions: list[ConditionCheck] = Field(
        description="Every condition the question imposes, each checked against the records."
    )
    answerable: bool = Field(
        description="Your overall judgement of whether the records answer the question."
    )
    values: list[str] = Field(
        description=(
            "Best candidate answer values from the records, even if a condition is unsupported; "
            "empty only if no record is relevant or for content answers."
        )
    )
    answer: str = Field(description="Best candidate prose answer; empty for structured answers.")
    evidence_ids: list[str] = Field(description="IDs of records that directly support the answer.")


class PRFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: Literal["open", "closed", "any"] = Field(
        description="Required PR state, or any if the question does not state one."
    )
    merged: Literal["yes", "no", "any"] = Field(
        description="yes if the PRs must be merged, no if they must not be, otherwise any."
    )
    approved: Literal["yes", "no", "any"] = Field(
        description="yes if the PRs must have an approving review, no if not, otherwise any."
    )


class PRScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(description="Evidence ID of a candidate PR, exactly as given.")
    score: int = Field(description="Topic relevance from 0 (unrelated) to 10 (clearly on topic).")


class PRScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scores: list[PRScore] = Field(description="One score for every candidate PR.")


class PersonCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    condition: str = Field(description="One condition that the question imposes.")
    kind: Literal["scope", "description", "time", "count", "status", "topic"] = Field(
        description=(
            "scope: where the people come from (product, document type, named party). "
            "description: how the requested people are described, such as a role. "
            "time: a time frame or release. count: a superlative or number (most, maximum). "
            "status: a state, property or reason of issues, bugs or PRs (reopened, fixed, "
            "needing no fix). topic: what the issues or work are about."
        )
    )
    supported: bool = Field(description="True only if the records confirm this condition.")


class PersonPick(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conditions: list[PersonCondition] = Field(
        description="Every condition the question imposes, each checked against the records."
    )
    selected_ids: list[str] = Field(
        description=(
            "Evidence IDs of the documents or PRs whose authors answer the question, exactly "
            "as given; empty if no record answers it."
        )
    )


class GroupScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    number: int = Field(description="Candidate number, exactly as given.")
    score: int = Field(description="Relevance from 0 (unrelated) to 10 (directly on point).")


class GroupScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scores: list[GroupScore] = Field(description="One score for every candidate.")


@dataclass(frozen=True)
class ExperimentOptions:
    clear_evidence_on_refusal: bool = False
    expand_evidence: bool = False
    check_conditions: bool = False
    condition_rule: str = "target"
    route_pr: bool = False
    person_docs: bool = False
    pr_status_filter: bool = False
    pr_search_evidence: bool = False
    pr_score_select: bool = False
    pr_score_threshold: int = 7
    pr_score_max: int = 5
    pr_score_runs: int = 1
    pr_qualifier_check: bool = False
    group_docs: bool = False
    person_select: bool = False
    person_max: int = 6
    person_expand_docs: bool = False
    person_topic_kind: bool = False
    refuse_company: bool = False
    group_select: bool = False
    group_threshold: int = 6
    company_evidence: bool = False
    group_context: bool = False
    person_groups: bool = False
    url_select: bool = False
    content_exhaustive: bool = False
    url_threshold: int = 7
    url_max: int = 6


PERSON_GROUPS_SUFFIX = """
The records are now whole Slack conversations (each message has an Author) and other records. Pick
the records in which a person does what the question asks about, for example shares a demo or works
on the named release or topic; the authors of the picked records are the answer. If no record shows
anyone doing it, pick nothing.
"""

GROUP_SCORE_PROMPT = """You are given a question about a company's product and candidate conversation
groups (a Slack channel-day, a meeting transcript, a document, a PR or a URL record). Score every
candidate from 0 to 10 for how likely it is to be part of the evidence needed to answer the
question: 10 = directly discusses what the question asks, 5 = related background on the same topic,
0 = unrelated. The wording may differ from the question, so judge by meaning. Return one score for
every candidate number."""

SYSTEM_PROMPT = """Answer the question using only the retrieved evidence.
If the evidence does not support an answer, set answerable=false, values=["unanswerable"],
and leave answer empty.

For person, company, PR, and URL questions, put the answer items in values and leave answer empty.
For content questions, put the response in answer and leave values empty.
Only include IDs shown in [Evidence ID: ...] headers in evidence_ids.
"""

PR_PROMPT = """
The retrieved records for this question are pull requests. Use each PR's State, Merged,
Mergeable and Reviews fields to check any status condition in the question (for example approved,
merged, or still open), and its title and summary to check the topic. Put the URL of every PR that
matches both the topic and the status conditions in values.
"""

PR_FILTER_PROMPT = """Extract the status conditions that a question about pull requests (PRs) places
on them. Ignore the topic; look only at status.
- state: open or closed if the question requires it, otherwise any.
- merged: yes if the PRs must already be merged, no if they must not be merged yet, otherwise any.
- approved: yes if the PRs must have at least one approving review, no if they must not, otherwise
  any.
The conditions describe each PR's current status. A PR that "needs to be" merged or closed has not
reached that state yet, so it is still open (and not merged). Use any for anything the question
does not state.
"""

PR_SCORE_PROMPT = """You are given a question about pull requests (PRs) and candidate PR records that
already satisfy the question's status conditions. Score every candidate from 0 to 10 for how well
it matches the topic of the question: 10 means clearly about the topic, 0 means unrelated.
Judge topical relevance only. The topic may be described in different words than the PR title, so
read the title and the summary. Return one score for every candidate, using its Evidence ID exactly
as given.
"""

CONTENT_EXHAUSTIVE_PROMPT = """
The answer to a content question is graded against a reference that lists every relevant item (for
example every feature, issue, strength or suggested change). Cover every relevant item that the
evidence supports, grouped by the product, customer or topic the question names, instead of
summarizing. Do not add items the evidence does not support.
"""

URL_SCORE_PROMPT = """You are given a question that asks for URLs (for example demo links) or for the people who
shared them, and all of the
product's URL records as candidates. Score every candidate from 0 to 10 for whether it is one of the
URLs the question asks for: 10 means clearly one of them, 0 means not. Read each record's URL and
description. The question may be about the product itself, about its competitors' products, or
about its previous version. A competitor's product is on the competitor's own website; the previous
version of the product is listed under a different internal product name than the product itself in
the internal archive links. Links under sf-internal.slack.com belong to the company itself (the
product or its previous versions), never to a competitor. Never substitute one kind for another: if the question asks for one kind
and no candidate is of that kind, give every candidate a low score. Return one score for every
candidate, using its Evidence ID exactly as given."""

PERSON_PROMPT = """
A table of the product's documents (type and author) is included before the records. A document is
written by the people who own that kind of work, so when the question asks for people in a role,
the authors of the matching document types are strong candidates. Otherwise use the authors of the
matching PRs and Slack messages. Answer with employee IDs (eid_...), never names.
"""

PERSON_GROUPED_PROMPT = """
A table of the product's documents, grouped by document type, is included before the records (each
line: Evidence ID, author, date). A document is written by the people who own that kind of work,
so when the question asks for people in a role, choose the document type that matches that role and
answer with the authors listed under it. Otherwise use the authors of the matching PRs and Slack
messages. Answer with employee IDs (eid_...), never names.
"""

PERSON_SELECT_PROMPT = """The question asks for people (employee IDs). The records include a table of
the product's documents (grouped by type, with author and date) and candidate records such as pull
requests and Slack messages, each with an Evidence ID and an Author.

The people to return are the authors of the records that answer the question. Choose those records
and return their Evidence IDs exactly as given; never write employee IDs yourself.
- For people described by a role, choose the documents of the type that role writes. When the
  question is about the previous release, use the earlier documents and leave out the newest ones.
- For people who worked on, fixed, or resolved something, choose the pull requests about that topic.
- For a superlative (most, maximum), choose only the records of the one person who has the most
  matching records.
- Choose nothing if no record answers the question.

Also list every condition the question imposes and label its kind:
- scope: where the people come from (product, document type, named party)
- description: how the requested people are described, such as a role; it cannot be verified, so
  mark it supported
- time: a time frame or release
- count: a superlative or a number, such as most or maximum
- status: a state, property, or reason of issues, bugs, or PRs (for example reopened, fixed,
  needing no fix)
Mark a condition supported only when the records confirm it.
"""

PERSON_SELECT_PROMPT_TOPIC = PERSON_SELECT_PROMPT.replace(
    "- status: a state, property, or reason of issues, bugs, or PRs (for example reopened, fixed,\n"
    "  needing no fix)\n",
    "- status: a lifecycle state of issues, bugs, or PRs (for example reopened, unresolved,\n"
    "  resolved, dismissed, approved) or a reason such as needing no fix\n"
    "- topic: what the issues or work are about (their nature or subject area); it cannot be\n"
    "  verified from authorship, so mark it supported\n",
)

CHECKED_SYSTEM_PROMPT = """Answer the question using only the retrieved evidence.

First list every condition the question imposes and verify each one against the records. Label
each condition with its kind:
- target: where the answer must come from, i.e. the product, the document or artifact type, a
  named company or customer, or the named role or party that made a specific statement or report
  (for example "feedback given by the Finance Lead" or "issues reported by Acme Corp").
- output: what the answer should consist of, i.e. the kind of items requested (for example
  employee IDs, links, or names), including any description of the people or items being asked
  for (for example "engineers who fixed the bug" describes the people to return; it is not
  something to verify, so label it output).
- qualifier: any other restriction, such as a time frame or release, a status, a count, or a
  superlative like "most" or "maximum".

A condition is supported only when a retrieved record explicitly matches that exact condition.
Information about a different role, document type, product, company, or time frame does not
support it, even when the topic is similar. For each condition give the Evidence ID of the
matching record; leave the ID empty when the condition is unsupported.

Then give your best candidate answer from the records in values or answer, even if some condition
is unsupported (leave them empty only when no retrieved record is relevant), and set answerable
to your overall judgement of whether the records answer the question.

For person, company, PR, and URL questions, put the answer items in values and leave answer empty.
For content questions, put the response in answer and leave values empty.
Only include IDs shown in [Evidence ID: ...] headers in evidence_ids.
"""


def infer_answer_type(question: str) -> str:
    lower = question.lower()
    if "employee id" in lower or "employee ids" in lower:
        return "person"
    if "company" in lower or "companies" in lower:
        return "company"
    if re.search(r"\bprs?\b", lower) or "pull request" in lower:
        return "pr"
    if "url" in lower or ("link" in lower and "demo" in lower):
        return "url"
    return "content"


def clean_values(values: Iterable[str], answer_type: str) -> list[str]:
    combined = "\n".join(str(value) for value in values)
    if answer_type in {"pr", "url"}:
        candidates = URL_PATTERN.findall(combined)
    elif answer_type == "person":
        candidates = EMPLOYEE_PATTERN.findall(combined)
    else:
        candidates = [str(value).strip(" \t\n-*•.;") for value in values]

    cleaned: list[str] = []
    seen: set[str] = set()
    for value in candidates:
        value = value.rstrip(".,;:")
        normalized = value.lower()
        if value and normalized not in seen:
            seen.add(normalized)
            cleaned.append(value)
    return cleaned


CONDITION_RULES = ("all", "target", "model", "target_or_model")


def answerable_by_rule(response: CheckedAnswer, retrieved_ids: set[str], rule: str) -> bool:
    """Decide in code whether to answer, from the model's condition checks and judgement."""
    unsupported = [
        condition
        for condition in response.conditions
        if not (condition.supported and condition.evidence_id in retrieved_ids)
    ]
    target_unsupported = any(condition.kind == "target" for condition in unsupported)
    if rule == "all":
        return not unsupported
    if rule == "target":
        return not target_unsupported
    if rule == "model":
        return response.answerable
    return response.answerable and not target_unsupported


def create_structured_client(model: str, schema: type[BaseModel] = GeneratedAnswer) -> Any:
    load_dotenv(ROOT_DIR / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY must be set")

    client = ChatOpenAI(
        model=model,
        api_key=api_key,
        temperature=0,
        seed=42,
        frequency_penalty=0,
        presence_penalty=0,
        n=1,
        max_retries=4,
        request_timeout=180,
    )
    return client.with_structured_output(
        schema,
        method="json_schema",
        strict=True,
    )


def retrieve_state(
    state: GraphState,
    retriever: TypedRetriever,
    seed_retriever: Retriever | None = None,
    pr_filter_client: Any = None,
) -> GraphState:
    answer_type = infer_answer_type(state["question"])
    pr_filter = None
    if pr_filter_client is not None and answer_type == "pr":
        pr_filter = pr_filter_client.invoke(
            [
                {"role": "system", "content": PR_FILTER_PROMPT},
                {"role": "user", "content": f"Question: {state['question']}"},
            ]
        ).model_dump()
    context, evidence_ids = retriever(state["product"], state["question"], answer_type, pr_filter)
    result: GraphState = {
        "answer_type": answer_type,
        "context": context,
        "retrieved_ids": evidence_ids,
        "pr_filter": pr_filter,
    }
    if seed_retriever is not None and answer_type == "pr":
        # The answer is picked from PR records, but gold evidence is mostly Slack and meetings.
        result["evidence_seed_ids"] = seed_retriever(state["product"], state["question"])[1]
    return result


def candidate_urls(context: str) -> dict[str, str]:
    """Map each candidate PR's Evidence ID to its URL, from the formatted context."""
    urls: dict[str, str] = {}
    for block in context.split("\n\n---\n\n"):
        evidence_id = re.match(r"\[Evidence ID: (\S+) \|", block)
        url = re.search(r"^URL: (\S+)$", block, flags=re.MULTILINE)
        if evidence_id and url:
            urls[evidence_id.group(1)] = url.group(1)
    return urls


def pr_scored_answer(
    state: GraphState,
    score_client: Any,
    expander: Expander | None,
    options: ExperimentOptions,
    qualifier_unmet: bool = False,
    check: dict[str, Any] | None = None,
    prompt: str = PR_SCORE_PROMPT,
    threshold: int | None = None,
    maximum: int | None = None,
    reject_url: Any = None,
) -> GraphState:
    """Answer a PR question by scoring every candidate and keeping those above a threshold.

    A qualifier (a reason, time frame, count, ...) that the candidate records cannot confirm
    means the question has no answer, however well the candidates match the topic."""
    if qualifier_unmet:
        return {
            "predicted_answerable": False,
            "predicted_values": [UNANSWERABLE_VALUE],
            "predicted_answer": "",
            "evidence_ids": [],
            "raw_response": {"scores": {}, "check": check, "qualifier_unmet": True},
        }
    urls = candidate_urls(state["context"])
    if reject_url is not None:
        urls = {e: u for e, u in urls.items() if not reject_url(u)}
    blocks = state["context"].split(CONTEXT_SEPARATOR)
    totals: dict[str, float] = {}
    runs = max(1, options.pr_score_runs)
    for run in range(runs):
        # Several independent scorings with the candidates in a different order each time;
        # the mean score smooths out the run-to-run noise of a single call.
        order = blocks[:] if run == 0 else random.Random(run).sample(blocks, len(blocks))
        response: PRScores = score_client.invoke(
            [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": (
                        f"Question: {state['question']}\n\nCandidate PRs:\n"
                        + CONTEXT_SEPARATOR.join(order)
                    ),
                },
            ]
        )
        for item in response.scores:
            if item.evidence_id in urls:
                totals[item.evidence_id] = totals.get(item.evidence_id, 0) + item.score
    scores = {e: total / runs for e, total in totals.items()}
    ranked = sorted(scores, key=lambda evidence_id: -scores[evidence_id])
    threshold = options.pr_score_threshold if threshold is None else threshold
    maximum = options.pr_score_max if maximum is None else maximum
    selected = [e for e in ranked if scores[e] >= threshold][:maximum]
    answerable = bool(selected)

    evidence_ids: list[str] = []
    if answerable:
        seed_ids = state.get("evidence_seed_ids")
        if options.expand_evidence and seed_ids:
            evidence_ids = list(dict.fromkeys(expander(state["product"], seed_ids) + selected))
        else:
            evidence_ids = selected
    return {
        "predicted_answerable": answerable,
        "predicted_values": [urls[e] for e in selected] if answerable else [UNANSWERABLE_VALUE],
        "predicted_answer": "",
        "evidence_ids": evidence_ids,
        "raw_response": {"scores": scores, "check": check, "qualifier_unmet": False},
    }


def url_reject(question: str) -> Any:
    """A competitor's links are on the competitor's own site, never the company's archive."""
    if "competitor" in question.lower():
        return lambda url: "sf-internal.slack.com" in url
    return None


def demo_sharers_answer(
    state: GraphState,
    score_client: Any,
    options: ExperimentOptions,
    url_tools: Any,
) -> GraphState:
    """Who shared the demos: pick the demo URL records, find the Slack messages that contain
    those URLs, and answer with the messages' authors."""
    url_context, sharers = url_tools
    context, record_ids = url_context(state["product"])
    scored = pr_scored_answer(
        {**state, "context": context, "retrieved_ids": record_ids},
        score_client,
        None,
        options,
        prompt=URL_SCORE_PROMPT,
        threshold=options.url_threshold,
        maximum=options.url_max,
        reject_url=url_reject(state["question"]),
    )
    if not scored["predicted_answerable"]:
        return scored
    messages = [m for url in scored["predicted_values"] for m in sharers(state["product"], url)]
    authors = list(dict.fromkeys(author for _, author in messages))[: options.person_max]
    if not authors:
        return {**scored, "predicted_answerable": False, "predicted_values": [UNANSWERABLE_VALUE], "evidence_ids": []}
    return {
        **scored,
        "predicted_values": authors,
        "evidence_ids": list(dict.fromkeys(scored["evidence_ids"] + [m for m, _ in messages])),
    }


def previous_release_documents(selected: list[str], documents: list[dict[str, str]]) -> list[str]:
    """Previous release = every document of a type except its newest one.

    Applied only to types with three or more documents; other selected records are kept."""
    by_id = {document["id"]: document for document in documents}
    result = [evidence_id for evidence_id in selected if evidence_id not in by_id]
    for document_type in {by_id[e]["type"] for e in selected if e in by_id}:
        same = sorted((d for d in documents if d["type"] == document_type), key=lambda d: d["date"])
        if len(same) >= 3:
            result += [document["id"] for document in same[:-1]]
        else:
            result += [e for e in selected if e in by_id and by_id[e]["type"] == document_type]
    return list(dict.fromkeys(result))


def person_selected_answer(
    state: GraphState,
    pick_client: Any,
    author_lookup: Any,
    expander: Expander | None,
    options: ExperimentOptions,
    doc_lookup: Any = None,
    prompt_suffix: str = "",
) -> GraphState:
    """Answer a person question: the model picks the records, code reads their authors.

    A status condition (a property of issues or bugs) that the records cannot confirm means the
    question has no answer; roles and time frames are not verified."""
    prompt = (
        PERSON_SELECT_PROMPT_TOPIC if options.person_topic_kind else PERSON_SELECT_PROMPT
    ) + prompt_suffix
    response: PersonPick = pick_client.invoke(
        [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": (
                    f"Product: {state['product']}\n"
                    f"Question: {state['question']}\n\n"
                    f"Retrieved evidence:\n{state['context']}"
                ),
            },
        ]
    )
    retrieved_ids = set(state["retrieved_ids"])
    selected = [e for e in dict.fromkeys(response.selected_ids) if e in retrieved_ids]
    # The model sometimes names an author listed in the document table instead of a record ID;
    # accept it when that employee ID really appears in the retrieved context.
    context_eids = set(EMPLOYEE_PATTERN.findall(state["context"]))
    named = [
        e
        for e in dict.fromkeys(response.selected_ids)
        if EMPLOYEE_PATTERN.fullmatch(e) and e in context_eids
    ]
    if options.person_expand_docs and doc_lookup is not None:
        documents = doc_lookup(state["product"])
        documents_by_author: dict[str, list[str]] = {}
        for document in documents:
            documents_by_author.setdefault(document["author"], []).append(document["id"])
        # A named author who wrote documents stands for those documents; then, for the previous
        # release, every earlier document of the chosen types counts, not just the one picked.
        selected = list(
            dict.fromkeys(selected + [d for e in named for d in documents_by_author.get(e, [])])
        )
        named = [e for e in named if e not in documents_by_author]
        if "previous" in state["question"].lower():
            selected = previous_release_documents(selected, documents)
    authors = list(
        dict.fromkeys(
            author
            for author in (author_lookup(state["product"], evidence_id) for evidence_id in selected)
            if author
        )
    )
    authors = list(dict.fromkeys(authors + named))[: options.person_max]
    status_unmet = any(c.kind == "status" and not c.supported for c in response.conditions)
    answerable = bool(authors) and not status_unmet

    evidence_ids: list[str] = []
    if answerable:
        if options.expand_evidence:
            evidence_ids = list(
                dict.fromkeys(expander(state["product"], state["retrieved_ids"]) + selected)
            )
        else:
            evidence_ids = selected
    return {
        "predicted_answerable": answerable,
        "predicted_values": authors if answerable else [UNANSWERABLE_VALUE],
        "predicted_answer": "",
        "evidence_ids": evidence_ids,
        "raw_response": {**response.model_dump(), "authors": authors, "status_unmet": status_unmet},
    }


def answer_state(
    state: GraphState,
    structured_client: Any,
    expander: Expander | None = None,
    options: ExperimentOptions = ExperimentOptions(),
    pr_score_client: Any = None,
    person_client: Any = None,
    author_lookup: Any = None,
    doc_lookup: Any = None,
    url_tools: Any = None,
) -> GraphState:
    if options.refuse_company and state["answer_type"] == "company":
        # Company names appear nowhere in the corpus (only CUST-xxxx numbers), so any value
        # would be a guess; refuse without calling the model.
        return {
            "predicted_answerable": False,
            "predicted_values": [UNANSWERABLE_VALUE],
            "predicted_answer": "",
            "evidence_ids": [],
            "raw_response": {"refused": "company names are not in the corpus"},
        }
    if (
        options.url_select
        and state["answer_type"] == "person"
        and "demo" in state["question"].lower()
    ):
        return demo_sharers_answer(state, pr_score_client, options, url_tools)
    if options.person_select and state["answer_type"] == "person":
        return person_selected_answer(
            state, person_client, author_lookup, expander, options, doc_lookup
        )
    if options.url_select and state["answer_type"] == "url":
        return pr_scored_answer(
            state,
            pr_score_client,
            expander,
            options,
            prompt=URL_SCORE_PROMPT,
            threshold=options.url_threshold,
            maximum=options.url_max,
            # A competitor's links are on the competitor's own site, never the company's archive.
            reject_url=url_reject(state["question"]),
        )
    scored = options.pr_score_select and state["answer_type"] == "pr"
    if scored and not options.pr_qualifier_check:
        return pr_scored_answer(state, pr_score_client, expander, options)
    system_prompt = CHECKED_SYSTEM_PROMPT if options.check_conditions else SYSTEM_PROMPT
    if options.content_exhaustive and state["answer_type"] == "content":
        system_prompt += CONTENT_EXHAUSTIVE_PROMPT
    if options.route_pr and state["answer_type"] == "pr":
        system_prompt += PR_PROMPT
    if options.person_docs and state["answer_type"] == "person":
        system_prompt += PERSON_GROUPED_PROMPT if options.group_docs else PERSON_PROMPT
    response: GeneratedAnswer | CheckedAnswer = structured_client.invoke(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Product: {state['product']}\n"
                    f"Requested answer type: {state['answer_type']}\n"
                    f"Question: {state['question']}\n\n"
                    f"Retrieved evidence:\n{state['context']}"
                ),
            },
        ]
    )

    if scored:
        # Only the condition check is used from this call; the values come from the scoring.
        unmet = any(
            condition.kind == "qualifier" and not condition.supported
            for condition in getattr(response, "conditions", [])
        )
        return pr_scored_answer(
            state, pr_score_client, expander, options, unmet, response.model_dump()
        )
    retrieved_ids = set(state["retrieved_ids"])
    if options.check_conditions:
        answerable = answerable_by_rule(response, retrieved_ids, options.condition_rule)
    else:
        answerable = response.answerable
    values = clean_values(response.values, state["answer_type"]) if answerable else []
    answer = response.answer.strip() if answerable else ""
    if state["answer_type"] != "content":
        answer = ""
        answerable = answerable and bool(values)
    elif not answer:
        answerable = False
    if not answerable:
        values = [UNANSWERABLE_VALUE]
        answer = ""

    evidence_ids = list(
        dict.fromkeys(
            evidence_id for evidence_id in response.evidence_ids if evidence_id in retrieved_ids
        )
    )
    if answerable and options.expand_evidence:
        seed_ids = state.get("evidence_seed_ids")
        if seed_ids:
            expanded = expander(state["product"], seed_ids)
            evidence_ids = list(dict.fromkeys(expanded + evidence_ids))
        else:
            evidence_ids = expander(state["product"], state["retrieved_ids"])
    elif not answerable and options.clear_evidence_on_refusal:
        evidence_ids = []
    return {
        "predicted_answerable": answerable,
        "predicted_values": values,
        "predicted_answer": answer,
        "evidence_ids": evidence_ids,
        "raw_response": response.model_dump(),
    }


MAX_CONTEXT_RECORDS = 400
SLACK_ID_PATTERN = re.compile(r"^\d{8}-\d+-")


GroupScoring = tuple[list[tuple[str, str, list[str]]], dict[int, int]]


def score_groups(
    state: GraphState, group_client: Any, candidates_of: Any
) -> GroupScoring:
    """Candidate conversation groups of a question and the model's 0-10 score for each."""
    candidates = candidates_of(state["product"], state["question"])
    if not candidates:
        return candidates, {}
    listing = "\n".join(f"[{number}] {digest}" for number, (_, digest, _) in enumerate(candidates))
    response: GroupScores = group_client.invoke(
        [
            {"role": "system", "content": GROUP_SCORE_PROMPT},
            {
                "role": "user",
                "content": f"Question: {state['question']}\n\nCandidates:\n{listing}",
            },
        ]
    )
    scores = {item.number: item.score for item in response.scores if 0 <= item.number < len(candidates)}
    return candidates, scores


def selected_group_ids(scoring: GroupScoring, threshold: int) -> list[str]:
    candidates, scores = scoring
    return [
        record_id
        for number, (_, _, record_ids) in enumerate(candidates)
        if scores.get(number, 0) >= threshold
        for record_id in record_ids
    ]


def group_selected_evidence(
    result: GraphState, scoring: GroupScoring, options: ExperimentOptions
) -> GraphState:
    """Replace the Slack evidence of a row with the candidate conversation groups scored at or
    above the threshold. Non-Slack records already chosen (PRs, documents, transcripts) are kept."""
    candidates, scores = scoring
    selected = selected_group_ids(scoring, options.group_threshold)
    kept = [e for e in result.get("evidence_ids", []) if not SLACK_ID_PATTERN.match(e)]
    return {
        **result,
        "evidence_ids": list(dict.fromkeys(selected + kept)),
        "raw_response": {
            **result.get("raw_response", {}),
            "group_scores": {candidates[n][0]: s for n, s in scores.items()},
        },
    }


def group_context_state(
    state: GraphState, scoring: GroupScoring, record_text: Any, options: ExperimentOptions
) -> GraphState:
    """Answer from the full text of the selected groups instead of the top-10 records."""
    selected = selected_group_ids(scoring, options.group_threshold)[:MAX_CONTEXT_RECORDS]
    if not selected:
        return state
    blocks = [f"[Evidence ID: {e}]\n{record_text(state['product'], e)}" for e in selected]
    return {
        **state,
        "context": "\n\n---\n\n".join(blocks),
        "retrieved_ids": list(dict.fromkeys(selected + state["retrieved_ids"])),
    }


def build_graph(
    model: str = DEFAULT_MODEL,
    options: ExperimentOptions = ExperimentOptions(),
) -> Any:
    if options.route_pr or options.person_docs or options.url_select:
        retriever = create_typed_retriever(
            data_dir=DATA_DIR,
            route_pr=options.route_pr,
            person_docs=options.person_docs,
            group_docs=options.group_docs,
            route_url=options.url_select,
        )
    else:
        base_retriever = create_retriever(
            data_dir=DATA_DIR,
        )

        def retriever(
            product: str,
            question: str,
            answer_type: str,
            pr_filter: dict[str, str] | None = None,
        ) -> tuple[str, list[str]]:
            return base_retriever(product, question)

    seed_retriever = (
        create_retriever(data_dir=DATA_DIR) if options.route_pr and options.pr_search_evidence else None
    )
    pr_filter_client = (
        create_structured_client(model, PRFilter)
        if options.route_pr and options.pr_status_filter
        else None
    )
    pr_score_client = (
        create_structured_client(model, PRScores)
        if (options.route_pr and options.pr_score_select) or options.url_select
        else None
    )
    person_client = (
        create_structured_client(model, PersonPick)
        if options.person_docs and options.person_select
        else None
    )
    author_lookup = (
        create_author_lookup(data_dir=DATA_DIR)
        if options.person_docs and options.person_select
        else None
    )
    doc_lookup = (
        create_document_lookup(data_dir=DATA_DIR)
        if options.person_docs and options.person_select and options.person_expand_docs
        else None
    )
    group_client = create_structured_client(model, GroupScores) if options.group_select else None
    candidates_of = create_group_candidates(data_dir=DATA_DIR) if options.group_select else None
    url_tools = create_url_tools(data_dir=DATA_DIR) if options.url_select else None
    record_text = (
        create_record_text(data_dir=DATA_DIR)
        if options.group_context or options.person_groups
        else None
    )
    expander = create_expander(data_dir=DATA_DIR)
    structured_client = create_structured_client(
        model,
        CheckedAnswer if options.check_conditions else GeneratedAnswer,
    )

    graph = StateGraph(GraphState)
    graph.add_node(
        "retrieve",
        lambda state: retrieve_state(state, retriever, seed_retriever, pr_filter_client),
    )
    def answer_node(state: GraphState) -> GraphState:
        scoring: GroupScoring | None = None
        if (
            options.group_select
            and options.group_context
            and state["answer_type"] == "content"
        ):
            # Read the selected conversations in full, then answer from them.
            scoring = score_groups(state, group_client, candidates_of)
            state = group_context_state(state, scoring, record_text, options)
        result = answer_state(
            state,
            structured_client,
            expander,
            options,
            pr_score_client,
            person_client,
            author_lookup,
            doc_lookup,
            url_tools,
        )
        if (
            options.group_select
            and options.person_groups
            and state["answer_type"] == "person"
            and not result["predicted_answerable"]
            and not result["raw_response"].get("status_unmet")
        ):
            # No record was picked from the top results: read the selected conversations instead.
            scoring = score_groups(state, group_client, candidates_of)
            group_state = group_context_state(state, scoring, record_text, options)
            if group_state is not state:
                again = person_selected_answer(
                    group_state, person_client, author_lookup, expander, options, doc_lookup,
                    PERSON_GROUPS_SUFFIX,
                )
                if again["predicted_answerable"]:
                    result = {
                        **again,
                        "raw_response": {**again["raw_response"], "from_groups": True},
                    }
        if options.group_select and (
            result["predicted_answerable"]
            or (options.company_evidence and state["answer_type"] == "company")
        ):
            if scoring is None:
                scoring = score_groups(state, group_client, candidates_of)
            return group_selected_evidence(result, scoring, options)
        return result

    graph.add_node("answer", answer_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def prediction_row(dataset_row: dict[str, Any], state: GraphState) -> dict[str, Any]:
    return {
        "id": dataset_row["id"],
        "product": dataset_row["product"],
        "question": dataset_row["question"],
        "inferred_type": state["answer_type"],
        "predicted_answerable": state["predicted_answerable"],
        "predicted_values": state["predicted_values"],
        "predicted_answer": state["predicted_answer"],
        "evidence_ids": state["evidence_ids"],
    }


def read_finished_rows(path: Path) -> list[dict[str, Any]]:
    """Read the rows already written by an interrupted run, dropping a half-written last line."""
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    return rows


def inference(
    graph: Any,
    dataset: list[dict[str, Any]],
    output_path: Path,
    trace_path: Path | None = None,
    resume: bool = False,
) -> list[dict[str, Any]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions: list[dict[str, Any]] = []
    finished = (
        {row["id"] for row in read_finished_rows(output_path)}
        if resume and output_path.exists()
        else set()
    )
    mode = "a" if finished else "w"

    with output_path.open(mode, encoding="utf-8") as output_file:
        trace_file = trace_path.open(mode, encoding="utf-8") if trace_path else None
        for completed_count, dataset_row in enumerate(dataset, start=1):
            if dataset_row["id"] in finished:
                continue
            state = graph.invoke(
                {
                    "question": dataset_row["question"],
                    "product": dataset_row["product"],
                }
            )
            row = prediction_row(dataset_row, state)
            predictions.append(row)
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            output_file.flush()
            if trace_file:
                trace = {
                    "id": row["id"],
                    "raw_response": state["raw_response"],
                    "pr_filter": state.get("pr_filter"),
                }
                trace_file.write(json.dumps(trace, ensure_ascii=False) + "\n")
                trace_file.flush()
            print(f"[{completed_count}/{len(dataset)}] {row['id']}", flush=True)
        if trace_file:
            trace_file.close()

    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local HERB search with LangGraph")
    parser.add_argument(
        "--split",
        choices=("development", "public", "private", "challenge"),
        default="development",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted run: keep the rows already in --output and skip their IDs.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--clear-evidence-on-refusal",
        action="store_true",
        help="Submit no evidence when the answer is refused.",
    )
    parser.add_argument(
        "--expand-evidence",
        action="store_true",
        help="Submit the whole channel-day conversation of every retrieved record as evidence.",
    )
    parser.add_argument(
        "--check-conditions",
        action="store_true",
        help="Make the model verify every condition of the question before answering.",
    )
    parser.add_argument(
        "--condition-rule",
        choices=CONDITION_RULES,
        default="target",
        help="all: refuse if any condition is unsupported; target: only target conditions; "
        "model: the model's own judgement; target_or_model: either.",
    )
    parser.add_argument(
        "--route-pr",
        action="store_true",
        help="PR questions: search PR records only (top 50) with a PR-specific prompt.",
    )
    parser.add_argument(
        "--pr-status-filter",
        action="store_true",
        help="With --route-pr: the model extracts the status conditions, code filters PRs by them.",
    )
    parser.add_argument(
        "--pr-search-evidence",
        action="store_true",
        help="With --route-pr: take evidence from the regular search (plus cited PRs), not PRs only.",
    )
    parser.add_argument(
        "--pr-score-select",
        action="store_true",
        help="With --route-pr: the model scores every candidate PR by topic; code keeps those "
        "at or above --pr-score-threshold (at most --pr-score-max) as the answer.",
    )
    parser.add_argument("--pr-score-threshold", type=int, default=7)
    parser.add_argument("--pr-score-max", type=int, default=5)
    parser.add_argument(
        "--pr-score-runs",
        type=int,
        default=1,
        help="Score the PR candidates this many times (order shuffled) and use the mean score.",
    )
    parser.add_argument(
        "--group-docs",
        action="store_true",
        help="With --person-docs: list the documents grouped by type, with a matching prompt.",
    )
    parser.add_argument(
        "--person-select",
        action="store_true",
        help="With --person-docs: the model picks the documents/PRs that answer a person "
        "question and code returns their authors; unconfirmed status conditions refuse.",
    )
    parser.add_argument(
        "--person-expand-docs",
        action="store_true",
        help="With --person-select: for 'previous release' questions use every earlier document "
        "of the chosen type (all but the newest), and treat a named author as that author's "
        "documents.",
    )
    parser.add_argument(
        "--person-topic-kind",
        action="store_true",
        help="With --person-select: a condition about what the issues are about is a topic "
        "and never causes a refusal; only lifecycle status conditions do.",
    )
    parser.add_argument(
        "--refuse-company",
        action="store_true",
        help="Refuse questions that ask for company names (they are not in the corpus), "
        "without calling the model and without evidence.",
    )
    parser.add_argument(
        "--only-types",
        nargs="+",
        choices=("person", "company", "pr", "url", "content"),
        help="Run only questions whose inferred answer type is one of these (focused runs).",
    )
    parser.add_argument(
        "--pr-qualifier-check",
        action="store_true",
        help="With --pr-score-select and --check-conditions: refuse a PR question when a "
        "qualifier (reason, time frame, count, ...) is unsupported by the candidates.",
    )
    parser.add_argument(
        "--person-docs",
        action="store_true",
        help="Person questions: add the document table and PR records, with a role prompt.",
    )
    parser.add_argument(
        "--group-select",
        action="store_true",
        help="Answered rows: the model scores candidate conversation groups and the Slack "
        "evidence is the groups at or above --group-threshold.",
    )
    parser.add_argument("--group-threshold", type=int, default=6)
    parser.add_argument(
        "--group-context",
        action="store_true",
        help="With --group-select, content questions are answered from the full text of the "
        "selected groups instead of the top-10 records.",
    )
    parser.add_argument(
        "--person-groups",
        action="store_true",
        help="With --group-select --person-select, a person question that found no record is "
        "retried on the full text of the selected conversation groups.",
    )
    parser.add_argument(
        "--url-select",
        action="store_true",
        help="URL questions: every URL record of the product is a candidate, the model scores "
        "them 0-10 and code keeps those at or above --url-threshold (up to --url-max).",
    )
    parser.add_argument("--url-threshold", type=int, default=7)
    parser.add_argument("--url-max", type=int, default=6)
    parser.add_argument(
        "--content-exhaustive",
        action="store_true",
        help="Content questions: ask for every relevant item the evidence supports.",
    )
    parser.add_argument(
        "--company-evidence",
        action="store_true",
        help="With --group-select, also attach scored evidence to refused company questions.",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        help="Write the model's raw structured responses (for offline decision-rule replay).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_jsonl(DATASET_PATHS.get(args.split, HERB_DIR / f"{args.split}.jsonl"))
    if args.only_types:
        dataset = [
            row for row in dataset if infer_answer_type(row["question"]) in args.only_types
        ]
    if args.limit is not None:
        dataset = dataset[: args.limit]
    graph = build_graph(
        model=args.model,
        options=ExperimentOptions(
            clear_evidence_on_refusal=args.clear_evidence_on_refusal,
            expand_evidence=args.expand_evidence,
            check_conditions=args.check_conditions,
            condition_rule=args.condition_rule,
            route_pr=args.route_pr,
            person_docs=args.person_docs,
            pr_status_filter=args.pr_status_filter,
            pr_search_evidence=args.pr_search_evidence,
            pr_score_select=args.pr_score_select,
            pr_score_threshold=args.pr_score_threshold,
            pr_score_max=args.pr_score_max,
            pr_score_runs=args.pr_score_runs,
            pr_qualifier_check=args.pr_qualifier_check,
            group_docs=args.group_docs,
            person_select=args.person_select,
            refuse_company=args.refuse_company,
            person_expand_docs=args.person_expand_docs,
            person_topic_kind=args.person_topic_kind,
            group_select=args.group_select,
            group_threshold=args.group_threshold,
            company_evidence=args.company_evidence,
            group_context=args.group_context,
            person_groups=args.person_groups,
            url_select=args.url_select,
            content_exhaustive=args.content_exhaustive,
            url_threshold=args.url_threshold,
            url_max=args.url_max,
        ),
    )
    inference(
        graph,
        dataset,
        args.output or OUTPUT_PATHS[args.split],
        args.trace,
        args.resume,
    )


if __name__ == "__main__":
    main()
