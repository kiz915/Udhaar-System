"""Compare ASR text and a corrected transcript through the ledger API on a disposable DB."""
import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from app.main import app


def score(client, rows):
    ids = {c["name"]: c["id"] for c in client.get("/api/ledger").json()["customers"]}
    results = {"asr_text": Counter(), "corrected_text": Counter()}
    for row in rows:
        name = row["customer"].strip()
        if name not in ids:
            response = client.post("/api/customers", json={"name": name})
            response.raise_for_status()
            ids[name] = response.json()["id"]
        for field, counts in results.items():
            response = client.post("/api/ingest", json={"text": row[field], "lang": "ta"})
            response.raise_for_status()
            preview = response.json()
            expected = (ids[name], row["intent"], float(row["amount"]))
            predicted = (preview.get("customer_id"), preview.get("intent"), preview.get("amount"))
            if preview.get("needs_question"):
                counts["clarification"] += 1
            elif predicted == expected:
                counts["correct"] += 1
            else:
                counts["wrong"] += 1
    return results


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("csv_file", type=Path)
    with args.parse_args().csv_file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        args.error("The trial file has no recordings")
    with TemporaryDirectory() as folder:
        os.environ["DB_PATH"] = str(Path(folder) / "trial.db")
        os.environ.pop("LLM_API_KEY", None)
        with TestClient(app) as client:
            results = score(client, rows)
    print(f"{len(rows)} commands from {len({row['speaker'] for row in rows})} speakers")
    for field, counts in results.items():
        print(f"{field}: {counts['correct']}/{len(rows)} exact previews; "
              f"{counts['wrong']} wrong previews; {counts['clarification']} clarifications")
