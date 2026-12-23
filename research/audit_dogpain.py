"""Audit subject leakage in public Dog Pain Database v2 (aggregate output only)."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

EXPECTED = "9a72e1532f5c8b0c8200f75135a11bcae9bb60cf7f25e1565483f0136329e82a"
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def split_audit(groups, seed):
    rng = random.Random(seed)
    indices = list(range(len(groups)))
    rng.shuffle(indices)
    split = int(len(indices) * .8)
    row_train = {groups[i] for i in indices[:split]}
    row_test = {groups[i] for i in indices[split:]}
    distinct = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(distinct)
    split = int(len(distinct) * .8)
    group_train, group_test = set(distinct[:split]), set(distinct[split:])
    assert not group_train & group_test
    return {"seed": seed, "row_split_test_subjects": len(row_test),
            "row_split_subject_overlap": len(row_train & row_test),
            "group_split_train_subjects": len(group_train),
            "group_split_test_subjects": len(group_test),
            "group_split_test_rows": sum(g in group_test for g in groups),
            "group_split_subject_overlap": len(group_train & group_test)}


def audit(path):
    if path.stat().st_size != 251320 or hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("unexpected snapshot: use Zenodo 15304081, workbook V2")
    with ZipFile(path) as book:
        strings = ["".join(t.text or "" for t in s.iter("{" + NS["s"] + "}t"))
                   for s in ET.fromstring(book.read("xl/sharedStrings.xml")).findall("s:si", NS)]
        rows = ET.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(".//s:sheetData/s:row", NS)

    def vals(row):
        out = {}
        for cell in row.findall("s:c", NS):
            column = re.sub(r"[0-9]+", "", cell.attrib["r"])
            if column not in ("A", "B", "I"):
                continue
            value = cell.find("s:v", NS)
            if value is not None and value.text is not None:
                out[column] = strings[int(value.text)] if cell.attrib.get("t") == "s" else value.text
        return out

    hdr = vals(rows[0])
    assert [hdr[k] for k in ("A", "B", "I")] == ["Dog ID Database", "Number of observation", "Primary diagnosis"]
    records = [vals(r) for r in rows[1:]]
    if any(r and not r.get("A", "").strip() for r in records):
        raise ValueError("records with incomplete subject IDs cannot be split safely")
    records = [r for r in records if r]
    groups = [r["A"] for r in records]
    counts = Counter(groups)
    pairs = Counter((r["A"], r.get("B")) for r in records)
    return {"source": "https://zenodo.org/records/15304081", "sha256": EXPECTED,
            "observations": len(records), "distinct_subject_ids": len(counts),
            "repeated_subject_ids": sum(n > 1 for n in counts.values()),
            "duplicate_subject_observation_pairs": sum(n-1 for n in pairs.values()),
            "primary_diagnosis_populated": sum(bool(r.get("I")) for r in records),
            "distinct_diagnosis_strings": len({r.get("I") for r in records if r.get("I")}),
            "split_audits": [split_audit(groups, seed) for seed in range(5)],
            "clinical_model_quality_assessed": False, "independent_clinic_holdout": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    print(json.dumps(audit(parser.parse_args().workbook), indent=2))
