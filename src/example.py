import argparse
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from retrieve import Retriever, create_retriever

ROOT_DIR = Path(__file__).resolve().parents[1]
HERB_DIR = ROOT_DIR / "data" / "herb"
DATA_DIR = HERB_DIR / "preprocessed"
DEFAULT_MODEL = "GPT-5.6-luna"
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


SYSTEM_PROMPT = """Answer the question using only the retrieved evidence.
If the evidence does not support an answer, set answerable=false, values=["unanswerable"],
and leave answer empty.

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


def create_structured_client(model: str) -> Any:
    load_dotenv(ROOT_DIR / ".env")
    endpoint = os.getenv("AZURE_BASE_URL")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    if not endpoint or not api_key:
        raise RuntimeError("AZURE_BASE_URL and AZURE_OPENAI_API_KEY must be set")

    client = AzureChatOpenAI(
        model=model,
        azure_deployment=model,
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version="2024-12-01-preview",
        temperature=0,
        seed=42,
        frequency_penalty=0,
        presence_penalty=0,
        n=1,
        max_retries=4,
        request_timeout=180,
    )
    return client.with_structured_output(
        GeneratedAnswer,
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


def answer_state(state: GraphState, structured_client: Any) -> GraphState:
    response: GeneratedAnswer = structured_client.invoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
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

    retrieved_ids = set(state["retrieved_ids"])
    evidence_ids = list(
        dict.fromkeys(
            evidence_id for evidence_id in response.evidence_ids if evidence_id in retrieved_ids
        )
    )
    return {
        "predicted_answerable": answerable,
        "predicted_values": values,
        "predicted_answer": answer,
        "evidence_ids": evidence_ids,
    }


def build_graph(
    model: str = DEFAULT_MODEL,
) -> Any:
    retriever = create_retriever(
        data_dir=DATA_DIR,
    )
    structured_client = create_structured_client(model)

    graph = StateGraph(GraphState)
    graph.add_node("retrieve", lambda state: retrieve_state(state, retriever))
    graph.add_node("answer", lambda state: answer_state(state, structured_client))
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
        default=os.getenv("AZURE_OPENAI_DEPLOYMENT", DEFAULT_MODEL),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_jsonl(HERB_DIR / f"{args.split}.jsonl")
    graph = build_graph(
        model=args.model,
    )
    inference(
        graph,
        dataset,
        OUTPUT_PATHS[args.split],
    )


if __name__ == "__main__":
    main()
