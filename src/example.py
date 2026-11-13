import argparse
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from retrieve import Expander, Retriever, create_expander, create_retriever

ROOT_DIR = Path(__file__).resolve().parents[1]
HERB_DIR = ROOT_DIR / "data" / "herb"
DATA_DIR = HERB_DIR / "preprocessed"
DEFAULT_MODEL = "gpt-5.6-luna"
OUTPUT_PATHS = {
    "development": HERB_DIR / "results" / "development.jsonl",
    "public": HERB_DIR / "results" / "public.jsonl",
    "private": HERB_DIR / "results" / "private.jsonl",
}
UNANSWERABLE_VALUE = "unanswerable"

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
    answerable: bool = Field(description="True only if every condition is supported.")
    values: list[str] = Field(
        description=(
            'Structured answer values; use ["unanswerable"] when answerable=false, '
            "and leave empty for answerable content answers."
        )
    )
    answer: str = Field(description="Prose answer; empty for structured answers.")
    evidence_ids: list[str] = Field(description="IDs of records that directly support the answer.")


@dataclass(frozen=True)
class ExperimentOptions:
    clear_evidence_on_refusal: bool = False
    expand_evidence: bool = False
    check_conditions: bool = False


SYSTEM_PROMPT = """Answer the question using only the retrieved evidence.
If the evidence does not support an answer, set answerable=false, values=["unanswerable"],
and leave answer empty.

For person, company, PR, and URL questions, put the answer items in values and leave answer empty.
For content questions, put the response in answer and leave values empty.
Only include IDs shown in [Evidence ID: ...] headers in evidence_ids.
"""

CHECKED_SYSTEM_PROMPT = """Answer the question using only the retrieved evidence.

First list every condition the question imposes, then verify each one against the records:
- Conditions include the subject or role, the document or artifact type, the product, the company
  or customer, the time frame or release, and any status or qualifier (for example a PR state, or
  a superlative such as "most" or "maximum").
- A condition is supported only when a retrieved record explicitly matches that exact condition.
  Information about a different role, document type, product, company, or time frame does not
  support it, even when the topic is similar.
- For each condition set supported and give the Evidence ID of the matching record; leave the ID
  empty when the condition is unsupported.

Set answerable=true only if every condition is supported. If any condition is unsupported, set
answerable=false, values=["unanswerable"], and leave answer empty.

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


def conditions_supported(conditions: list[ConditionCheck], retrieved_ids: set[str]) -> bool:
    return all(
        condition.supported and condition.evidence_id in retrieved_ids for condition in conditions
    )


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


def retrieve_state(state: GraphState, retriever: Retriever) -> GraphState:
    answer_type = infer_answer_type(state["question"])
    context, evidence_ids = retriever(state["product"], state["question"])
    return {
        "answer_type": answer_type,
        "context": context,
        "retrieved_ids": evidence_ids,
    }


def answer_state(
    state: GraphState,
    structured_client: Any,
    expander: Expander | None = None,
    options: ExperimentOptions = ExperimentOptions(),
) -> GraphState:
    system_prompt = CHECKED_SYSTEM_PROMPT if options.check_conditions else SYSTEM_PROMPT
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

    retrieved_ids = set(state["retrieved_ids"])
    answerable = response.answerable
    if options.check_conditions:
        answerable = answerable and conditions_supported(response.conditions, retrieved_ids)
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
        evidence_ids = expander(state["product"], state["retrieved_ids"])
    elif not answerable and options.clear_evidence_on_refusal:
        evidence_ids = []
    return {
        "predicted_answerable": answerable,
        "predicted_values": values,
        "predicted_answer": answer,
        "evidence_ids": evidence_ids,
    }


def build_graph(
    model: str = DEFAULT_MODEL,
    options: ExperimentOptions = ExperimentOptions(),
) -> Any:
    retriever = create_retriever(
        data_dir=DATA_DIR,
    )
    expander = create_expander(data_dir=DATA_DIR)
    structured_client = create_structured_client(
        model,
        CheckedAnswer if options.check_conditions else GeneratedAnswer,
    )

    graph = StateGraph(GraphState)
    graph.add_node("retrieve", lambda state: retrieve_state(state, retriever))
    graph.add_node(
        "answer",
        lambda state: answer_state(state, structured_client, expander, options),
    )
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


def inference(
    graph: Any,
    dataset: list[dict[str, Any]],
    output_path: Path,
) -> list[dict[str, Any]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions: list[dict[str, Any]] = []

    with output_path.open("w", encoding="utf-8") as output_file:
        for completed_count, dataset_row in enumerate(dataset, start=1):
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
            print(f"[{completed_count}/{len(dataset)}] {row['id']}", flush=True)

    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local HERB search with LangGraph")
    parser.add_argument(
        "--split",
        choices=("development", "public", "private"),
        default="development",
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_jsonl(HERB_DIR / f"{args.split}.jsonl")
    if args.limit is not None:
        dataset = dataset[: args.limit]
    graph = build_graph(
        model=args.model,
        options=ExperimentOptions(
            clear_evidence_on_refusal=args.clear_evidence_on_refusal,
            expand_evidence=args.expand_evidence,
            check_conditions=args.check_conditions,
        ),
    )
    inference(
        graph,
        dataset,
        args.output or OUTPUT_PATHS[args.split],
    )


if __name__ == "__main__":
    main()
