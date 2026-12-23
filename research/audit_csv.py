"""Offline aggregate CSV audit for two documented public Kaggle inputs (no row output)."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

SOURCES = {
    "clinical": ("lolhaterbro/veteriary-clinical-dataset", "veterinary_clinical_data.csv"),
    "prediction": ("shijo96john/animal-disease-prediction", "cleaned_animal_disease_prediction.csv"),
}


def audit(source, path):
    ref, filename = SOURCES[source]
    with ZipFile(path) as archive:
        info = archive.getinfo(filename)
        if info.file_size > 8 * 1024 * 1024:
            raise ValueError("unexpected CSV size for this snapshot")
        data = archive.read(info)
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    header = next(reader)
    seen, n = set(), 0
    for row in reader:
        if len(row) != len(header):
            raise ValueError("unexpected row width")
        n += 1
        seen.add(hashlib.sha256(json.dumps(row, ensure_ascii=False).encode()).digest())
    return {"source": ref, "csv_sha256": hashlib.sha256(data).hexdigest(),
            "columns": header, "rows": n, "exact_duplicate_rows_beyond_first": n - len(seen)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("zip", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.zip), ensure_ascii=False, indent=2))
