from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..core.config import DHEConfig
from ..datasets.data import validate_dataset
from ..runtime.answering_stack import AnsweringStack


DEFAULT_QUESTION = "What does the thalamic workspace do in DHE-v2?"


def run_colab_pipeline(
    root: str | Path,
    limit: int = 0,
    question: str = DEFAULT_QUESTION,
    run_sleep: bool = True,
    require_llama32: bool = False,
) -> dict:
    dataset_root = Path(root)
    config = DHEConfig()
    stack = AnsweringStack(config)
    probe_text = "thalamic workspace predictive routing"
    probe_vector = stack.vectorizer.encode(probe_text)

    if require_llama32 and stack.vectorizer.backend_name != "llama32":
        raise RuntimeError(
            "LLaMA 3.2 backend was required, but the text adapter fell back to "
            f"'{stack.vectorizer.backend_name}'. Check HF_TOKEN, gated access, and network reachability."
        )

    validation = validate_dataset(dataset_root)
    ingested = stack.ingest_dataset(dataset_root, limit=limit)
    replay = stack.engine.replay_summary()
    sleep_metrics = None
    if run_sleep and ingested:
        sleep_metrics = stack.engine.sleep_cycle()

    answer_trace = stack.answer(question) if ingested else None
    summary = {
        "dataset_root": str(dataset_root),
        "adapter_backend": stack.vectorizer.backend_name,
        "adapter_output_dim": int(stack.vectorizer.output_dim),
        "adapter_probe_text": probe_text,
        "adapter_probe_vector_dim": len(probe_vector),
        "adapter_backend_verified": stack.vectorizer.backend_name == "llama32",
        "records_ingested": ingested,
        "validation": validation.to_dict(),
        "replay": replay,
        "sleep": asdict(sleep_metrics) if sleep_metrics is not None else None,
        "question": question if answer_trace is not None else "",
        "answer": answer_trace.output_text if answer_trace is not None else "",
        "retrieved_ticks": list(answer_trace.retrieved_ticks) if answer_trace is not None else [],
        "retrieved_sources": list(answer_trace.retrieved_texts[:3]) if answer_trace is not None else [],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Colab-friendly DHE-v2 ingest and QA pipeline.")
    parser.add_argument("--root", default="data/inbox", help="Dataset root directory.")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of records to process.")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="Sample question to ask after ingestion.")
    parser.add_argument(
        "--report-out",
        default="data/reports/colab_run_summary.json",
        help="Path to write a machine-readable run summary.",
    )
    parser.add_argument(
        "--skip-sleep",
        action="store_true",
        help="Skip the post-ingest sleep consolidation pass.",
    )
    parser.add_argument(
        "--require-llama32",
        action="store_true",
        help="Fail immediately unless the real llama32 backend is active.",
    )
    args = parser.parse_args()

    summary = run_colab_pipeline(
        root=args.root,
        limit=args.limit,
        question=args.question,
        run_sleep=not args.skip_sleep,
        require_llama32=args.require_llama32,
    )

    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("DHE-v2 Colab pipeline")
    print(f"dataset_root={summary['dataset_root']}")
    print(f"adapter_backend={summary['adapter_backend']}")
    print(
        "adapter_probe="
        f"vector_dim:{summary['adapter_probe_vector_dim']} "
        f"verified:{summary['adapter_backend_verified']}"
    )
    print(
        "validation="
        f"files:{summary['validation']['files_scanned']} "
        f"records:{summary['validation']['records_loaded']} "
        f"errors:{summary['validation']['errors']} "
        f"warnings:{summary['validation']['warnings']}"
    )
    print(f"records_ingested={summary['records_ingested']}")
    print(
        "replay="
        f"events:{int(summary['replay']['events'])} "
        f"mean_surprise:{summary['replay']['mean_surprise']:.3f}"
    )
    if summary["sleep"] is not None:
        print(
            "sleep="
            f"replay_sequences:{summary['sleep']['replay_sequences']} "
            f"replay_transitions:{summary['sleep']['replay_transitions']} "
            f"strengthened_edges:{summary['sleep']['strengthened_edges']}"
        )
    if summary["answer"]:
        print(f"question={summary['question']}")
        print(f"answer={summary['answer']}")
    print(f"report_out={report_path}")


if __name__ == "__main__":
    main()
