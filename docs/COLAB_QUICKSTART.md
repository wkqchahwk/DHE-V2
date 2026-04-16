# DHE-v2 Colab Quickstart

This guide is for the "upload to Colab and start training immediately" path.

## What this path does

The Colab pipeline runs the following sequence:

1. install package dependencies
2. configure the LLaMA 3.2 embedding backend
3. validate the dataset under `data/inbox`
4. ingest the records into the DHE-v2 memory architecture
5. optionally run one sleep consolidation pass
6. run one sample question through the answering stack
7. save a JSON summary report under `data/reports/colab_run_summary.json`

## Recommended Colab runtime

- Python 3.10+
- GPU runtime enabled
- A100 preferred for future scaling

## Repo setup

```bash
git clone <your-repo-url>
cd "New project"
pip install -e .[llama32]
```

## Hugging Face token

Set the token before loading the text adapter:

```python
import os
from getpass import getpass

os.environ["HF_TOKEN"] = getpass("HF token: ")
```

## Upload or mount data

Expected dataset root:

```text
data/inbox/
  textbook/
  qa/
  mixed/
```

You can either:

- upload files directly into those folders
- upload one zip file and extract it into `data/inbox`
- mount Google Drive and point the pipeline at a Drive folder

The starter notebook now supports both:

- one `zip` dataset archive
- individual files uploaded directly from Colab

When individual files are uploaded, the notebook places them automatically:

- `.md`, `.txt` -> `data/inbox/textbook`
- `.jsonl` or filenames containing `qa` -> `data/inbox/qa`
- `.json`, `.csv`, `.tsv` -> `data/inbox/mixed`

## One-command run

```bash
PYTHONPATH=src python -m dhe_v2.cli.colab_run --root data/inbox
```

Optional arguments:

```bash
PYTHONPATH=src python -m dhe_v2.cli.colab_run \
  --root data/inbox \
  --limit 100 \
  --question "Why does DHE-v2 use a sparse global workspace?" \
  --report-out data/reports/colab_run_summary.json
```

## Verify the real LLaMA 3.2 backend first

Before training, verify that the notebook is not silently falling back to the hashed adapter:

```bash
PYTHONPATH=src python -m dhe_v2.cli.check_llama32 --require-live-backend
```

If this command exits successfully, the actual `llama32` backend is active.

You can also force the main pipeline to stop unless `llama32` is active:

```bash
PYTHONPATH=src python -m dhe_v2.cli.colab_run --root data/inbox --require-llama32
```

## Output artifacts

- console summary
- `data/reports/colab_run_summary.json`

The JSON report includes:

- adapter backend used
- adapter verification status
- dataset validation counts
- ingestion count
- replay summary
- sleep consolidation summary
- sample answer output

## If LLaMA 3.2 still falls back

If the reported backend is `hashed` instead of `llama32`, check:

1. `HF_TOKEN` is set in the notebook session
2. the runtime can reach `huggingface.co`
3. the token belongs to the same account that has gated access
4. the model can be loaded directly from `meta-llama/Llama-3.2-1B`

If network access is unstable, you can also pre-download the model and point
`config.text_adapter.local_model_path` at the local directory.
