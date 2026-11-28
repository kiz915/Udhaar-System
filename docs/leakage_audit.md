# Data Leakage Audit

Audited training sources against `app/tests/sentences.csv` (34 non-empty rows) and `app/tests/heldout.csv` (0 filled rows) using lowercased, whitespace-normalized exact matching and `<NAME>` / `<AMT>` skeleton near-duplicate matching.

| Training Source | Total Before | Exact Duplicates Found & Removed | Near-Duplicates Found & Removed | Total After |
|---|---:|---:|---:|---:|
| `app/engine/lexicon/training_utterances.json` | 102 | 0 | 0 | 102 |
| `nlp/dataset_udhaar.jsonl` | 1434 | 0 | 12 | 1422 |
| Live corrections (`data/udhaar.db`) | 0 | 0 | 0 | 0 |

## Post-Removal Verification
- Exact duplicates remaining across all sources: 0
- Near-duplicates remaining across all sources: 0
- IndicBERT v2 (`models/indicbert-udhaar`) retrained on the cleaned 1422-row dataset (`nlp/dataset_udhaar.jsonl`).
