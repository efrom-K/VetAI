"""Frozen offline research experiment; no individual predictions, diagnosis or advice."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from research import benchmark_dogpain as bern

SHA = "6213d28b9038d22d2f5262b1e3925fd85d6795f977c7aa0d8245cf784594af7f"
HEADERS = {"A": "ID #", "C": "Sex 1=M, 2=F, 3=MN, 4=FS", "E": "Weight kg",
           "AE": "Pre-op pain scale", "AF": "Day 1 pain scale"}
TIMES = {"AE": "preoperative", "AF": "postoperative"}


def parse_subject(row):
    if not row.get("A"):
        raise ValueError("missing subject group")
    sx = {"1": "male", "3": "male", "2": "female", "4": "female"}.get(row.get("C"), "unknown")
    mass = bern.weight((row.get("E") or "") + " kg")
    result = []
    for key, visit in TIMES.items():
        value = row.get(key)
        if value is None or value.strip().lower() in {"", "na", "n/a", "nd"}:
            continue
        score = float(value)
        if not np.isfinite(score) or not 0 <= score <= 10:
            raise ValueError("unknown scale")
        result.append(("ohio:" + row["A"], mass, sx, visit, 10 * score))
    return result


def ohio_rows(path):
    if path.stat().st_size > 1_000_000 or hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("unexpected Ohio snapshot")
    ns = bern.NS
    with ZipFile(path) as book:
        strings = ["".join(t.text or "" for t in s.iter("{" + ns["s"] + "}t"))
                   for s in ET.fromstring(book.read("xl/sharedStrings.xml")).findall("s:si", ns)]
        records = ET.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(".//s:sheetData/s:row", ns)

    def cells(row):
        out = {}
        for cell in row.findall("s:c", ns):
            col = re.sub(r"[0-9]+", "", cell.attrib["r"])
            value = cell.findtext("s:v", namespaces=ns)
            if col in HEADERS and value is not None:
                out[col] = strings[int(value)] if cell.get("t") == "s" else value
        return out

    if cells(records[1]) != HEADERS:
        raise ValueError("unrecognized field names")
    people = [r for r in map(cells, records[2:]) if r]
    if len(people) != 20 or len({r.get("A") for r in people}) != 20:
        raise ValueError("duplicated or missing subjects")
    return [obs for r in people for obs in parse_subject(r)]


def run(bern_path, ohio_path):
    _, rows = bern.load(bern_path)
    train, calibration, _ = bern.partitions(rows)
    _, xt, yt, wt = bern.arrays(train)
    gc, xc, yc, _ = bern.arrays(calibration)
    g, x, y, _ = bern.arrays(ohio_rows(ohio_path))
    model = bern.fit_fixed_ridge(xt, yt, wt)
    p = np.clip(model.predict(x), 0., 100.)
    baseline = np.full(y.shape, bern.weighted_median(yt, wt))
    radius = bern.interval_radius(gc, yc, np.clip(model.predict(xc), 0., 100.))
    delta = bern.subject_errors(g, y, p) - bern.subject_errors(g, y, baseline)
    matched = np.abs(y-p) <= radius
    return {"research_only": True, "fit_on_external": False, "source_sha256": SHA,
            "fit_dogs": len({r[0] for r in train}), "interval_calibration_dogs": len(set(gc)),
            "eligible_external_dogs": len(set(g)), "external_observations": len(y),
            "missing_external_outcomes_of_40": 40-len(y),
            "rows_with_missing_demographics": sum(not np.isfinite(r[0]) or r[1]=="unknown" for r in x),
            "dog_mean_mae_baseline": float(np.mean(bern.subject_errors(g,y,baseline))),
            "dog_mean_mae_ridge": float(np.mean(bern.subject_errors(g,y,p))),
            "paired_delta": float(delta.mean()), "dog_bootstrap_ci95": bern.boot_ci(delta),
            "improved_tied_worse": [int((delta < -1e-10).sum()), int((abs(delta)<=1e-10).sum()), int((delta>1e-10).sum())],
            "visit": {name: {"n": len(y[m]), "baseline_mae": float(abs(baseline[m]-y[m]).mean()),
                      "ridge_mae": float(abs(p[m]-y[m]).mean()), "ridge_signed_bias": float((p[m]-y[m]).mean())}
                    for name in TIMES.values() if (m := x[:,2]==name).any()},
            "covered_all_observations_dogs": sum(bool(matched[g==dog].all()) for dog in set(g)),
            "radius": float(radius), "mean_width": float((np.minimum(100,p+radius)-np.maximum(0,p-radius)).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bern", type=Path)
    parser.add_argument("ohio", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.bern, args.ohio), indent=2, allow_nan=False))
    except Exception:
        print("Evaluation stopped: snapshot, schema, split or fit failed.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
