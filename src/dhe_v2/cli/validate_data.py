from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..datasets.data import validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate DHE-v2 training corpora.")
    parser.add_argument("--root", default="data\\inbox", help="Dataset root directory.")
    parser.add_argument(
        "--report",
        default="data\\reports\\latest_validation.json",
        help="Path to write the JSON validation report.",
    )
    args = parser.parse_args()

    summary = validate_dataset(args.root)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")

    print(
        f"files={summary.files_scanned} records={summary.records_loaded} "
        f"errors={summary.errors} warnings={summary.warnings}"
    )
    for issue in summary.issues[:20]:
        location = f"{issue.source_path}"
        if issue.record_index is not None:
            location = f"{location}#{issue.record_index}"
        print(f"[{issue.severity}] {location}: {issue.message}")
    print(f"report={report_path}")


if __name__ == "__main__":
    main()
