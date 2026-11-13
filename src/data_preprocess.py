"""Convert HERB product records into readable retrieval documents."""

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT_DIR = Path(__file__).resolve().parents[1]
TARGET_DIR = ROOT_DIR / "data" / "herb" / "targets"
PREPROCESSED_DIR = ROOT_DIR / "data" / "herb" / "preprocessed"

Artifact = dict[str, str]


def make_artifact(
    source: str,
    item: dict[str, Any],
    text: str,
    group: str | None = None,
) -> Artifact:
    evidence_id = str(item.get("id", "")).strip()
    return {
        "key": f"{source}:{evidence_id}",
        "evidence_id": evidence_id,
        "source": source,
        "group": group or f"{source}:{evidence_id}",
        "text": text,
    }


def preprocess_slack(item: dict[str, Any]) -> Artifact:
    channel = item.get("Channel", {})
    message = item.get("Message", {})
    user = message.get("User", {})
    lines = [
        "Source: Slack",
        f"Evidence ID: {item.get('id', '')}",
        f"Channel: {channel.get('name', '')}",
        f"Channel ID: {channel.get('channelID', '')}",
        f"Timestamp: {user.get('timestamp', '')}",
        f"Author: {user.get('userId', '')}",
        "Message:",
        str(user.get("text", "")),
    ]

    reactions = message.get("Reactions", [])
    if reactions:
        lines.extend(("Reactions:", json.dumps(reactions, ensure_ascii=False)))

    replies = item.get("ThreadReplies", [])
    if replies:
        lines.extend(("Thread replies:", json.dumps(replies, ensure_ascii=False)))

    # Gold evidence comes in whole channel-day conversations; the id prefix is the date.
    conversation = f"slack:{channel.get('channelID', '')}:{str(item.get('id', '')).split('-')[0]}"
    return make_artifact("slack", item, "\n".join(lines), group=conversation)


def preprocess_document(item: dict[str, Any]) -> Artifact:
    lines = [
        "Source: Document",
        f"Evidence ID: {item.get('id', '')}",
        f"Type: {item.get('type', '')}",
        f"Date: {item.get('date', '')}",
        f"Author: {item.get('author', '')}",
        f"Link: {item.get('document_link', '')}",
    ]
    if item.get("feedback"):
        lines.extend(("Feedback:", str(item["feedback"])))
    lines.extend(("Content:", str(item.get("content", ""))))
    return make_artifact("documents", item, "\n".join(lines))


def preprocess_meeting_transcript(item: dict[str, Any]) -> Artifact:
    participants = ", ".join(str(value) for value in item.get("participants", []))
    lines = [
        "Source: Meeting transcript",
        f"Evidence ID: {item.get('id', '')}",
        f"Type: {item.get('document_type', '')}",
        f"Date: {item.get('date', '')}",
        f"Participants: {participants}",
        "Transcript:",
        str(item.get("transcript", "")),
    ]
    return make_artifact("meeting_transcripts", item, "\n".join(lines))


def preprocess_meeting_chat(item: dict[str, Any]) -> Artifact:
    lines = [
        "Source: Meeting chat",
        f"Evidence ID: {item.get('id', '')}",
        json.dumps(item, ensure_ascii=False, indent=2),
    ]
    return make_artifact("meeting_chats", item, "\n".join(lines))


def preprocess_url(item: dict[str, Any]) -> Artifact:
    lines = [
        "Source: URL",
        f"Evidence ID: {item.get('id', '')}",
        f"URL: {item.get('link', '')}",
        f"Description: {item.get('description', '')}",
    ]
    return make_artifact("urls", item, "\n".join(lines))


def preprocess_pr(item: dict[str, Any]) -> Artifact:
    author = item.get("user", {}).get("login", "")
    lines = [
        "Source: Pull request",
        f"Evidence ID: {item.get('id', '')}",
        f"Number: {item.get('number', '')}",
        f"Title: {item.get('title', '')}",
        f"URL: {item.get('link', '')}",
        f"Author: {author}",
        f"Created at: {item.get('created_at', '')}",
        f"State: {item.get('state', '')}",
        f"Mergeable: {item.get('mergeable', '')}",
        f"Merged: {item.get('merged', '')}",
        "Summary:",
        str(item.get("summary", "")),
    ]

    reviews = item.get("reviews", [])
    if reviews:
        lines.append("Reviews:")
        for review in reviews:
            reviewer = review.get("user", {}).get("login", "")
            lines.append(
                f"- {review.get('state', '')} by {reviewer} "
                f"at {review.get('submitted_at', '')}: {review.get('comment', '')}"
            )

    return make_artifact("prs", item, "\n".join(lines))


PREPROCESSORS: dict[str, Callable[[dict[str, Any]], Artifact]] = {
    "slack": preprocess_slack,
    "documents": preprocess_document,
    "meeting_transcripts": preprocess_meeting_transcript,
    "meeting_chats": preprocess_meeting_chat,
    "urls": preprocess_url,
    "prs": preprocess_pr,
}


def preprocess_product_data(data: dict[str, Any]) -> list[Artifact]:
    artifacts: list[Artifact] = []
    for source, preprocess in PREPROCESSORS.items():
        for item in data.get(source, []):
            if item.get("id"):
                artifacts.append(preprocess(item))
    return artifacts


def preprocess_product_file(
    product: str,
    target_dir: Path = TARGET_DIR,
) -> list[Artifact]:
    path = target_dir / f"{product}.json"
    if not path.exists():
        raise FileNotFoundError(f"Unknown HERB product target: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return preprocess_product_data(data)


def save_preprocessed_product(
    product: str,
    target_dir: Path = TARGET_DIR,
    output_dir: Path = PREPROCESSED_DIR,
) -> Path:
    artifacts = preprocess_product_file(product, target_dir=target_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{product}.jsonl"
    with output_path.open("w", encoding="utf-8") as output_file:
        for artifact in artifacts:
            output_file.write(json.dumps(artifact, ensure_ascii=False) + "\n")
    return output_path


def load_preprocessed_artifacts(
    product: str,
    data_dir: Path = PREPROCESSED_DIR,
) -> list[Artifact]:
    path = data_dir / f"{product}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Preprocessed HERB product not found: {path}. "
            f"Run `python src/data_preprocess.py {product}` first."
        )
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def preprocess_dataset(
    products: Iterable[str] | None = None,
    target_dir: Path = TARGET_DIR,
    output_dir: Path = PREPROCESSED_DIR,
) -> list[Path]:
    product_names = (
        list(products) if products else sorted(path.stem for path in target_dir.glob("*.json"))
    )
    return [
        save_preprocessed_product(
            product,
            target_dir=target_dir,
            output_dir=output_dir,
        )
        for product in product_names
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess HERB product records")
    parser.add_argument("products", nargs="*")
    parser.add_argument("--target-dir", type=Path, default=TARGET_DIR)
    parser.add_argument("--output-dir", type=Path, default=PREPROCESSED_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_paths = preprocess_dataset(
        products=args.products or None,
        target_dir=args.target_dir,
        output_dir=args.output_dir,
    )
    for path in output_paths:
        print(path)


if __name__ == "__main__":
    main()
