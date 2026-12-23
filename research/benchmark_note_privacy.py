"""Aggregate-only offline evaluation; synthetic by default, local gated test file optional."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import sys
from research.note_privacy import audit_partitions, evaluate, paper_row

# Fabricated examples, artificial names only, reserved email domain. No data from PetEVAL.
# Distinct clinic/patient IDs by construction, no training or clinical claims.
# Markers represent expected half-open offsets, not detector patterns.
FIXTURES = {
    "development": [
        "Pet: <PER:Nimble Star>. Owner: <PER:Testa Example>. Contact <MISC:user1@example.invalid>.",
        "Clinic: <ORG:Imaginary Vets>. Next visit <TIME:15/04/2022>. No identifier here after that.",
        "Town: <LOC:Mockville>. Policy: <MISC:ZZ-00001>. Records checked.",
        "Cat drinking more water; follow up planned. No stated owner details.",
    ],
    "holdout": [
        "Owner: <PER:Fable North>. Pet: <PER:Amber Dash>. Mail <MISC:sample2@example.invalid>.",
        "Clinic: <ORG:Fictional Oaks Hospital>. Visit <TIME:20/09/2023> at <TIME:09:10>.",
        "Address: <LOC:24 Fable Lane>. Record: <MISC:ID-Z0002>. Follow-up planned.",
        "Referred to <ORG:Imaginary Hill Referrals>. Cat: <PER:Cloud Ember>. No other details.",
        "Policy: <MISC:TEST-00045>; chip: <MISC:000000000000001>.",
        "Town: <LOC:Sampleton>. Vet: <PER:Mock Person>. Date <TIME:3 March 2024>.",
        "<PER:Invented Robin> brought dog in today. Nothing else recorded.",
        "Consulted <ORG:Paper Lake Animal Centre>; parking near <LOC:Test Gardens>.",
        "The animal is called <PER:Blue Fiction>. Recheck in two weeks.",
        "Owner: <PER:Mock O'Fable>. Passport: <MISC:ZZ-000023>.",
        "Routine check. No identifiers. Food intake noted.",
        "Owner reports scratching; hydration noted. Weight 4.2 kg; pulse 120.",
    ],
}
MARKUP = re.compile(r"<([A-Z]+):([^>]+)>")


def synthetic():
    parts = {}
    for split, rows in FIXTURES.items():
        parsed = []
        for i, template in enumerate(rows):
            text, spans, end = "", [], 0
            for match in MARKUP.finditer(template):
                text += template[end:match.start()]
                start = len(text)
                text += match[2]
                spans.append([start, len(text), match[1]])
                end = match.end()
            text += template[end:]
            note = paper_row({"text": text, "anonymisation_ner_entities": spans,
                              "savsnet_id": f"synthetic-{split}-{i}"})
            parsed.append(replace(note, clinic=f"synthetic-clinic-{split}",
                                  patient=f"synthetic-patient-{split}-{i}"))
        parts[split] = parsed
    return parts


def read_local_peteval(path: Path, expected_sha: str):
    """Only a manually authorised local copy. No downloader, network, token or training."""
    if path.name != "test-00000-of-00001.parquet" or not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("unexpected test file")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha.lower():
        raise ValueError("test file digest mismatch")
    import pyarrow.parquet as pq  # optional, not part of working model requirements
    file = pq.ParquetFile(path)
    columns = ["savsnet_id", "text", "anonymisation_ner_entities"]
    if file.metadata.num_rows > 6000 or not set(columns) <= set(file.schema_arrow.names):
        raise ValueError("unexpected parquet schema")
    return [paper_row(row) for batch in file.iter_batches(batch_size=64, columns=columns)
            for row in batch.to_pylist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peteval-test", type=Path, help="already authorised, local PetEVAL test file")
    parser.add_argument("--sha256", help="expected SHA-256 for pinned local test snapshot")
    args = parser.parse_args()
    try:
        if args.peteval_test:
            if not args.sha256:
                raise ValueError("snapshot digest required")
            notes = read_local_peteval(args.peteval_test, args.sha256)
            result = {"source": "PetEVAL local test only", "partition_audit": audit_partitions([notes]),
                      "scope": "fixed rules; no clinical decisions; paper schema not yet verified against parquet",
                      "baseline": evaluate(notes, "basic"), "challenger": evaluate(notes, "context")}
        else:
            parts = synthetic()
            result = {"source": "synthetic fixtures only", "partition_audit": audit_partitions(parts.values()),
                      "fixture_counts": {k: len(v) for k, v in parts.items()},
                      "holdout_baseline": evaluate(parts["holdout"], "basic"),
                      "holdout_challenger": evaluate(parts["holdout"], "context")}
        print(json.dumps(result, indent=2))
    except Exception:
        # Some parser exceptions may contain a sensitive value. No raw detail or traceback.
        print("Evaluation stopped: local file, dependency, schema, span or partition check failed.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
