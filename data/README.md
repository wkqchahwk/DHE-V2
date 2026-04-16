# Dataset Workspace

Place training corpora under `data/inbox/`.

- `textbook/`: chapters, articles, notes, and long-form explanatory text
- `qa/`: question-answer corpora
- `mixed/`: instruction tuning style or heterogeneous text files

Validation reports are written into `data/reports/`.

Run:

```powershell
python -m dhe_v2.validate_data --root data\inbox
python -m dhe_v2.train_text --root data\inbox
```
