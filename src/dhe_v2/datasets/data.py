from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import json
from pathlib import Path
from typing import Iterable, Iterator


SUPPORTED_SUFFIXES = {".txt", ".md", ".json", ".jsonl", ".csv", ".tsv"}
TEXT_FIELDS = ("text", "content", "body")
TITLE_FIELDS = ("title", "heading", "section")
QUESTION_FIELDS = ("question", "prompt")
ANSWER_FIELDS = ("answer", "response", "output", "completion")
INSTRUCTION_FIELDS = ("instruction",)


@dataclass(slots=True)
class TrainingRecord:
    source_path: str
    record_index: int
    record_type: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)

    def as_training_text(self) -> str:
        return self.text


@dataclass(slots=True)
class ValidationIssue:
    severity: str
    source_path: str
    message: str
    record_index: int | None = None


@dataclass(slots=True)
class ValidationSummary:
    root: str
    files_scanned: int = 0
    records_loaded: int = 0
    errors: int = 0
    warnings: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)

    def add_issue(
        self,
        severity: str,
        source_path: str,
        message: str,
        record_index: int | None = None,
    ) -> None:
        issue = ValidationIssue(
            severity=severity,
            source_path=source_path,
            message=message,
            record_index=record_index,
        )
        self.issues.append(issue)
        if severity == "error":
            self.errors += 1
        else:
            self.warnings += 1

    def to_dict(self) -> dict:
        return {
            "root": self.root,
            "files_scanned": self.files_scanned,
            "records_loaded": self.records_loaded,
            "errors": self.errors,
            "warnings": self.warnings,
            "issues": [asdict(issue) for issue in self.issues],
        }


def iter_supported_files(root: str | Path) -> Iterator[Path]:
    base = Path(root)
    if not base.exists():
        return
    for path in sorted(base.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def load_records_from_file(path: str | Path) -> list[TrainingRecord]:
    return list(iter_records_from_file(path))


def iter_records_from_file(path: str | Path) -> Iterator[TrainingRecord]:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        yield from _iter_text_records(file_path)
        return
    if suffix == ".json":
        yield from _iter_json_records(file_path)
        return
    if suffix == ".jsonl":
        yield from _iter_jsonl_records(file_path)
        return
    if suffix in {".csv", ".tsv"}:
        yield from _iter_delimited_records(file_path, delimiter="\t" if suffix == ".tsv" else ",")
        return
    raise ValueError(f"Unsupported file suffix: {suffix}")


def iter_training_records(root: str | Path) -> Iterator[TrainingRecord]:
    for path in iter_supported_files(root):
        yield from iter_records_from_file(path)


def validate_dataset(root: str | Path) -> ValidationSummary:
    summary = ValidationSummary(root=str(Path(root)))
    loaded_any = False
    for path in iter_supported_files(root):
        loaded_any = True
        summary.files_scanned += 1
        try:
            records = load_records_from_file(path)
        except Exception as exc:
            summary.add_issue("error", str(path), str(exc))
            continue

        if not records:
            summary.add_issue("error", str(path), "No usable records found in file.")
            continue

        summary.records_loaded += len(records)
        for record in records:
            text = record.text.strip()
            if not text:
                summary.add_issue("error", record.source_path, "Empty record text.", record.record_index)
            elif len(text) < 24:
                summary.add_issue("warning", record.source_path, "Record text is very short.", record.record_index)

    if not loaded_any:
        summary.add_issue("warning", str(Path(root)), "No supported files were found under the dataset root.")

    return summary


def _read_utf8_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"File is not valid UTF-8: {path}") from exc


def _load_text_records(path: Path) -> list[TrainingRecord]:
    return list(_iter_text_records(path))


def _iter_text_records(path: Path) -> Iterator[TrainingRecord]:
    content = _read_utf8_text(path)
    blocks = [block.strip() for block in content.replace("\r\n", "\n").split("\n\n")]
    for index, block in enumerate(blocks):
        if block:
            yield TrainingRecord(
                source_path=str(path),
                record_index=index,
                record_type="textbook",
                text=block,
                metadata={"format": path.suffix.lower()},
            )


def _load_json_records(path: Path) -> list[TrainingRecord]:
    return list(_iter_json_records(path))


def _iter_json_records(path: Path) -> Iterator[TrainingRecord]:
    payload = json.loads(_read_utf8_text(path))
    if isinstance(payload, dict) and "records" in payload:
        raw_records = payload["records"]
    elif isinstance(payload, list):
        raw_records = payload
    else:
        raw_records = [payload]
    yield from _iter_normalize_mapping_records(path, raw_records)


def _load_jsonl_records(path: Path) -> list[TrainingRecord]:
    return list(_iter_jsonl_records(path))


def _iter_jsonl_records(path: Path) -> Iterator[TrainingRecord]:
    for index, line in enumerate(_read_utf8_text(path).splitlines()):
        line = line.strip()
        if not line:
            continue
        payload = json.loads(line)
        yield from _iter_normalize_mapping_records(path, [payload], start_index=index)


def _load_delimited_records(path: Path, delimiter: str) -> list[TrainingRecord]:
    return list(_iter_delimited_records(path, delimiter))


def _iter_delimited_records(path: Path, delimiter: str) -> Iterator[TrainingRecord]:
    text = _read_utf8_text(path)
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    if reader.fieldnames is None:
        raise ValueError(f"Delimited file is missing a header row: {path}")
    yield from _iter_normalize_mapping_records(path, reader)


def _normalize_mapping_records(
    path: Path,
    rows: Iterable[object],
    start_index: int = 0,
) -> list[TrainingRecord]:
    return list(_iter_normalize_mapping_records(path, rows, start_index))


def _iter_normalize_mapping_records(
    path: Path,
    rows: Iterable[object],
    start_index: int = 0,
) -> Iterator[TrainingRecord]:
    for offset, row in enumerate(rows, start=start_index):
        if not isinstance(row, dict):
            raise ValueError(f"Unsupported record at index {offset} in {path}: expected an object.")
        yield _normalize_record(path, offset, row)


def _normalize_record(path: Path, index: int, row: dict) -> TrainingRecord:
    normalized = {str(key).lower(): _stringify(value) for key, value in row.items()}

    question = _first_non_empty(normalized, QUESTION_FIELDS)
    answer = _first_non_empty(normalized, ANSWER_FIELDS)
    instruction = _first_non_empty(normalized, INSTRUCTION_FIELDS)
    text = _first_non_empty(normalized, TEXT_FIELDS)
    title = _first_non_empty(normalized, TITLE_FIELDS)

    if question and answer:
        record_type = "qa"
        payload = f"Question: {question}\nAnswer: {answer}"
    elif instruction and answer:
        record_type = "instruction"
        payload = f"Instruction: {instruction}\nOutput: {answer}"
    elif text and title:
        record_type = "textbook"
        payload = f"{title}\n\n{text}"
    elif text:
        record_type = "textbook"
        payload = text
    else:
        raise ValueError(
            f"Record {index} in {path} does not match a supported schema. "
            "Expected text/content/body, question+answer, or instruction+output."
        )

    return TrainingRecord(
        source_path=str(path),
        record_index=index,
        record_type=record_type,
        text=payload.strip(),
        metadata={"format": path.suffix.lower()},
    )


def _first_non_empty(mapping: dict[str, str], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = mapping.get(key, "").strip()
        if value:
            return value
    return ""


def _stringify(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)
