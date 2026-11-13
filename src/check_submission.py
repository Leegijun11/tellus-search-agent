"""Check a prediction JSONL against the submission rules before uploading it."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = ROOT_DIR / "data" / "herb" / "challenge_template.jsonl"

ALLOWED_FIELDS = {
    "id",
    "predicted_answerable",
    "predicted_values",
    "predicted_answer",
    "evidence_ids",
    "product",
    "question",
    "inferred_type",
}
REQUIRED_FIELDS = {"id", "predicted_answerable", "evidence_ids"}
INFERRED_TYPES = {"company", "content", "person", "pr", "unanswerable", "url"}
MAX_FILE_BYTES = int(4.5 * 1024 * 1024)
MAX_VALUES = 100
MAX_VALUE_CHARS = 2000
MAX_ANSWER_CHARS = 20000
MAX_ID_CHARS = 200


def load_template(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["id"]: row for row in rows}


def check_string_list(row_id: str, field: str, value: object, errors: list[str]) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        errors.append(f"{row_id}: {field} must be a list of strings")
        return []
    return value


def check_row(row_id: str, row: dict, template: dict[str, dict], errors: list[str]) -> None:
    unknown = set(row) - ALLOWED_FIELDS
    if unknown:
        errors.append(f"{row_id}: unknown fields {sorted(unknown)}")
    missing = REQUIRED_FIELDS - set(row)
    if missing:
        errors.append(f"{row_id}: missing required fields {sorted(missing)}")

    if not isinstance(row.get("predicted_answerable"), bool):
        errors.append(f"{row_id}: predicted_answerable must be true or false")

    if "predicted_values" in row:
        values = check_string_list(row_id, "predicted_values", row["predicted_values"], errors)
        if len(values) > MAX_VALUES:
            errors.append(f"{row_id}: more than {MAX_VALUES} predicted_values")
        for value in values:
            if not 1 <= len(value) <= MAX_VALUE_CHARS:
                errors.append(f"{row_id}: a predicted value is empty or longer than {MAX_VALUE_CHARS}")
                break

    answer = row.get("predicted_answer", "")
    if not isinstance(answer, str):
        errors.append(f"{row_id}: predicted_answer must be a string")
    elif len(answer) > MAX_ANSWER_CHARS:
        errors.append(f"{row_id}: predicted_answer is longer than {MAX_ANSWER_CHARS}")
    elif row.get("predicted_answerable") is False and answer != "":
        errors.append(f"{row_id}: predicted_answerable is false but predicted_answer is not empty")

    if "evidence_ids" in row:
        evidence = check_string_list(row_id, "evidence_ids", row["evidence_ids"], errors)
        if any(not item for item in evidence):
            errors.append(f"{row_id}: evidence_ids contains an empty ID")

    if "inferred_type" in row and row["inferred_type"] not in INFERRED_TYPES:
        errors.append(f"{row_id}: inferred_type must be one of {sorted(INFERRED_TYPES)}")

    expected = template.get(row_id)
    if expected:
        for field in ("product", "question"):
            if field in row and row[field] != expected.get(field):
                errors.append(f"{row_id}: {field} differs from the challenge row")


def check_submission(path: Path, template_path: Path, allow_partial: bool) -> int:
    errors: list[str] = []
    warnings: list[str] = []
    template = load_template(template_path)

    raw = path.read_bytes()
    if len(raw) > MAX_FILE_BYTES:
        errors.append(f"file is {len(raw)} bytes, over the {MAX_FILE_BYTES} byte limit")
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append("file starts with a UTF-8 BOM")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        print(f"ERROR: not valid UTF-8 ({error})")
        return 1

    rows: list[dict] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            errors.append(f"line {number}: blank line")
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            errors.append(f"line {number}: invalid JSON ({error})")
            continue
        if not isinstance(row, dict):
            errors.append(f"line {number}: not a JSON object")
            continue
        rows.append(row)

    seen = Counter()
    for row in rows:
        row_id = row.get("id")
        if not isinstance(row_id, str) or not 1 <= len(row_id) <= MAX_ID_CHARS or row_id != row_id.strip():
            errors.append(f"invalid id {row_id!r}")
            continue
        seen[row_id] += 1
        check_row(row_id, row, template, errors)
        if row.get("predicted_answerable") is True and not row.get("predicted_values") and not row.get("predicted_answer"):
            warnings.append(f"{row_id}: answerable but both predicted_values and predicted_answer are empty")
        if len(set(row.get("evidence_ids", []))) != len(row.get("evidence_ids", [])):
            warnings.append(f"{row_id}: evidence_ids has duplicates")

    duplicated = sorted(row_id for row_id, count in seen.items() if count > 1)
    unknown_ids = sorted(set(seen) - set(template))
    missing_ids = sorted(set(template) - set(seen))
    if duplicated:
        errors.append(f"{len(duplicated)} duplicated IDs, e.g. {duplicated[:3]}")
    if unknown_ids:
        errors.append(f"{len(unknown_ids)} IDs are not in the challenge file, e.g. {unknown_ids[:3]}")
    if missing_ids:
        message = f"{len(missing_ids)} challenge IDs are missing, e.g. {missing_ids[:3]}"
        (warnings if allow_partial else errors).append(message)

    answerable = sum(1 for row in rows if row.get("predicted_answerable") is True)
    types = Counter(row.get("inferred_type", "-") for row in rows)
    lengths = [len(row.get("evidence_ids", [])) for row in rows if isinstance(row.get("evidence_ids"), list)]
    print(f"file: {path} ({len(raw)} bytes of {MAX_FILE_BYTES})")
    print(f"rows: {len(rows)} of {len(template)} challenge IDs | answerable {answerable} | refused {len(rows) - answerable}")
    print(f"inferred_type: {dict(types)}")
    if lengths:
        print(f"evidence_ids per row: mean {sum(lengths) / len(lengths):.1f}, max {max(lengths)}")
    for warning in warnings[:10]:
        print(f"WARNING: {warning}")
    if len(warnings) > 10:
        print(f"WARNING: ... and {len(warnings) - 10} more warnings")
    for error in errors[:20]:
        print(f"ERROR: {error}")
    if len(errors) > 20:
        print(f"ERROR: ... and {len(errors) - 20} more errors")
    print("RESULT: " + ("INVALID, the server would reject this file" if errors else "OK"))
    return 1 if errors else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a challenge prediction JSONL")
    parser.add_argument("path", type=Path)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Report missing challenge IDs as warnings (for checking a partial run).",
    )
    args = parser.parse_args()
    sys.exit(check_submission(args.path, args.template, args.allow_partial))


if __name__ == "__main__":
    main()
