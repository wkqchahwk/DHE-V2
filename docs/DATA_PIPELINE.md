# Data Pipeline

## Purpose

This project now includes a dataset workspace so you can drop training files into one place and validate them before running experiments.

## Directory layout

- `data/inbox/textbook/`: plain documents such as textbooks, notes, or chapters
- `data/inbox/qa/`: question-answer corpora
- `data/inbox/mixed/`: mixed instruction, dialogue, or generic text records
- `data/reports/`: validation summaries written by the validator

## Supported file formats

The validator and loader currently support:

- `.txt`
- `.md`
- `.json`
- `.jsonl`
- `.csv`
- `.tsv`

## Accepted record schemas

### Plain text and markdown

Use for textbook-like sources. Files are split into paragraph records on blank lines.

### JSON and JSONL

Accepted object shapes:

- `{"text": "..."}`
- `{"content": "..."}`
- `{"body": "..."}`
- `{"title": "...", "text": "..."}`
- `{"question": "...", "answer": "..."}`
- `{"instruction": "...", "output": "..."}`

If a file is JSON, it may contain:

- one record object
- a list of record objects
- an object with a `records` list

### CSV and TSV

Accepted headers include:

- `text`
- `content`
- `body`
- `question`, `answer`
- `instruction`, `output`

## Validation checks

The validator checks:

- UTF-8 readability
- supported extension
- non-empty records
- recognized schema
- missing question or answer pairs
- overly short records

## Typical workflow

1. Drop source files into `data/inbox/...`
2. Run `python -m dhe_v2.cli.validate_data --root data\inbox`
3. Inspect the summary in `data/reports/latest_validation.json`
4. Run `python -m dhe_v2.cli.train_text --root data\inbox`
