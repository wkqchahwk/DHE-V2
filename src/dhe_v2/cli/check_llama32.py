from __future__ import annotations

import argparse
import json

from ..adapters.text_adapter import _load_env_value, build_text_adapter
from ..core.config import DHEConfig


DEFAULT_TEXT = "thalamic workspace predictive routing"


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether the LLaMA 3.2 text backend is active.")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Probe text to embed.")
    parser.add_argument(
        "--require-live-backend",
        action="store_true",
        help="Exit with an error unless the llama32 backend is active.",
    )
    args = parser.parse_args()

    config = DHEConfig()
    adapter = build_text_adapter(config)
    vector = adapter.encode(args.text)
    summary = {
        "requested_backend": config.text_adapter.backend,
        "actual_backend": adapter.backend_name,
        "output_dim": int(adapter.output_dim),
        "vector_dim": len(vector),
        "hf_token_present": bool(_load_env_value("HF_TOKEN") or _load_env_value("HUGGING_FACE_HUB_TOKEN")),
        "probe_text": args.text,
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.require_live_backend and adapter.backend_name != "llama32":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
