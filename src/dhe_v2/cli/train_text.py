from __future__ import annotations

import argparse
from pathlib import Path

from ..core.config import DHEConfig
from ..datasets.data import iter_training_records
from ..runtime.scheduler import DHEEngine
from ..adapters.text_adapter import build_text_adapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream text files into the DHE-v2 MVP engine.")
    parser.add_argument("--root", default="data\\inbox", help="Dataset root directory.")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of records to process.")
    args = parser.parse_args()

    dataset_root = Path(args.root)
    config = DHEConfig()
    vectorizer = build_text_adapter(config)
    engine = DHEEngine(config)

    processed = 0
    for tick, record in enumerate(iter_training_records(dataset_root)):
        if args.limit and processed >= args.limit:
            break
        vector = vectorizer.encode(record.as_training_text())
        metrics = engine.step(vector, tick)
        processed += 1
        print(
            f"tick={metrics.tick:04d} type={record.record_type:11s} "
            f"source={Path(record.source_path).name} surprise={metrics.surprise_mean:.3f} "
            f"workspace={metrics.workspace_bits:02d}"
        )
        if metrics.auto_sleep_triggered:
            print(f"  notice={metrics.sleep_notification}")

    replay = engine.replay_summary()
    print("-" * 72)
    print(f"processed={processed} replay_events={int(replay['events'])} mean_surprise={replay['mean_surprise']:.3f}")


if __name__ == "__main__":
    main()
