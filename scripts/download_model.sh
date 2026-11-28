#!/usr/bin/env bash
# On-demand setup/download script for models/indicbert-udhaar/ (> 90 MB, excluded from Git & default Docker image).
# Base model: https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only
set -euo pipefail

MODEL_DIR="${INDICBERT_MODEL_DIR:-models/indicbert-udhaar}"
BASE_URL="https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only"

mkdir -p "$MODEL_DIR"

if [ -n "${INDICBERT_ARCHIVE_URL:-}" ]; then
  echo "Downloading fine-tuned IndicBERT checkpoint from $INDICBERT_ARCHIVE_URL ..."
  curl -fsSL "$INDICBERT_ARCHIVE_URL" -o /tmp/indicbert-udhaar.tar.gz
  tar -xzf /tmp/indicbert-udhaar.tar.gz -C "$MODEL_DIR" --strip-components=1
  rm -f /tmp/indicbert-udhaar.tar.gz
  echo "Done. Model extracted to $MODEL_DIR"
else
  echo "No INDICBERT_ARCHIVE_URL set."
  echo "To build $MODEL_DIR from the base model ($BASE_URL), install nlp/requirements.txt and run:"
  echo "  python nlp/train_indicbert.py --dataset nlp/dataset_udhaar.jsonl --output-dir $MODEL_DIR"
fi
