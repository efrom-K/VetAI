"""Research-only prediction of a recorded observer severity rating, not clinical advice.

Use a pinned public Dog Pain Database workbook locally. No clinical text, patient
IDs, fitted models, or per-row predictions are emitted.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from research.audit_dogpain import EXPECTED, NS

# Only contemporaneous observation context and basic demographics.
FIELDS = {"A": "Dog ID Database", "B": "Number of observation", "D": "Weight",
          "F": "Sex", "O": "Situation", "U": "Estimated severity"}
SEED = 20261223


def weight(value):
    m = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*kg\s*", value or "", re.I)
    if not m:
        return float("nan")
    n = float(m[1].replace(",", "."))
    return n if 0 < n <= 120 else float("nan")


def sex(value):
    return {"m": "male", "male": "male", "f": "female", "female": "female"}.get((value or "").strip().lower(), "unknown")


def context(value):
    s = re.sub(r"[-\s]+", " ", (value or "").strip().lower())
    return {"post surgery": "postoperative", "pre surgery": "preoperative",
            "hospitalized": "hospitalized", "hospitalised": "hospitalized",
            "emergency follow up": "emergency_followup", "emergency initial": "emergency_initial",
            "consultation": "consultation", "consultation first": "consultation",
            "consultation follow up": "consultation"}.get(s, "unknown")


def target(value):
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) and 0 <= n <= 100 else None


def load(path):
    if path.stat().st_size != 251320 or hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("unexpected source snapshot")
    with ZipFile(path) as book:
        strings = ["".join(t.text or "" for t in s.iter("{" + NS["s"] + "}t"))
                   for s in ET.fromstring(book.read("xl/sharedStrings.xml")).findall("s:si", NS)]
        rows = ET.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(".//s:sheetData/s:row", NS)

    def vals(row):
        out = {}
        for cell in row.findall("s:c", NS):
            col = re.sub(r"[0-9]+", "", cell.attrib["r"])
            if col not in FIELDS:
                continue
            v = cell.find("s:v", NS)
            if v is not None and v.text is not None:
                out[col] = strings[int(v.text)] if cell.attrib.get("t") == "s" else v.text
        return out

    if vals(rows[0]) != FIELDS:
        raise ValueError("unexpected columns")
    data = [vals(r) for r in rows[1:]]
    if any(r and not r.get("A") for r in data):
        raise ValueError("missing subject group")
    records = [r for r in data if r.get("A")]
    if len({(r["A"], r.get("B")) for r in records}) != len(records):
        raise ValueError("duplicate observation pair")
    result = []
    for r in records:
        score = target(r.get("U"))
        if score is not None:
            result.append((r["A"], weight(r.get("D")), sex(r.get("F")), context(r.get("O")), score))
    return len(records), result


def partitions(rows):
    groups = sorted({r[0] for r in rows})
    random.Random(SEED).shuffle(groups)
    n = len(groups)
    a, b = int(n*.6), int(n*.8)
    sets = [set(groups[:a]), set(groups[a:b]), set(groups[b:])]
    assert all(not x & y for i, x in enumerate(sets) for y in sets[i+1:])
    return [[r for r in rows if r[0] in g] for g in sets]


def arrays(rows):
    groups = np.array([r[0] for r in rows])
    features = np.array([r[1:4] for r in rows], dtype=object)
    labels = np.array([r[4] for r in rows], dtype=float)
    counts = Counter(groups)
    weights = np.array([1 / counts[g] for g in groups])
    return groups, features, labels, weights


def weighted_median(values, w):
    idx = np.argsort(values)
    return values[idx[np.searchsorted(np.cumsum(w[idx]), w.sum() / 2)]]


def subject_errors(g, y, p):
    return np.array([np.mean(np.abs(y[g == k] - p[g == k])) for k in sorted(set(g))])


def summary(g, y, p):
    error = subject_errors(g, y, p)
    return {"dog_mean_MAE": float(error.mean()), "row_MAE": float(np.mean(np.abs(y-p))),
            "row_RMSE": float(np.sqrt(np.mean((y-p)**2))), "dogs": len(error), "observations": len(y)}


def interval_radius(g, y, p, coverage=.9):
    # Subject maximum residual; calibration groups treated as units.
    errors = sorted(max(np.abs(y[g == k] - p[g == k])) for k in set(g))
    rank = math.ceil((len(errors)+1)*coverage)
    return errors[rank-1] if rank <= len(errors) else float("inf")


def boot_ci(delta):
    rng = np.random.default_rng(SEED)
    values = np.mean(rng.choice(delta, (2000, len(delta)), replace=True), axis=1)
    return [float(x) for x in np.quantile(values, [.025,.975])]


def fit_fixed_ridge(xt, yt, wt):
    pre = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), [0]),
        ("category", OneHotEncoder(handle_unknown="ignore"), [1,2]),
    ])
    model = make_pipeline(pre, Ridge(alpha=10.0))
    model.fit(xt, yt, ridge__sample_weight=wt)
    return model


def run(path):
    start = time.perf_counter()
    total, rows = load(path)
    tr, ca, te = map(arrays, partitions(rows))
    gt, xt, yt, wt = tr
    gc, xc, yc, wc = ca
    ge, xe, ye, we = te
    assert not (set(gt) & set(gc) or set(gt) & set(ge) or set(gc) & set(ge))
    median = weighted_median(yt, wt)
    model = fit_fixed_ridge(xt, yt, wt)
    predict = lambda x: np.clip(model.predict(x), 0, 100)
    base = np.full(len(ye), median)
    test = predict(xe)
    cal = predict(xc)
    radius = interval_radius(gc, yc, cal)
    within = np.abs(ye-test) <= radius
    accept = np.array([math.isfinite(r[0]) and r[1] != "unknown" and r[2] != "unknown" for r in xe])
    # Never present narrow outputs for practical use; interval is aggregate diagnostic.
    result = {
        "source_sha256": EXPECTED,
        "endpoint": "recorded Estimated severity field, observer rating, not a diagnosis",
        "total_observations": total, "eligible_observations": len(rows),
        "eligible_dogs": len({r[0] for r in rows}),
        "split": {name: {"dogs": len(set(g)), "observations": len(y)}
                  for name, (g, x, y, w) in zip(("train","calibration","holdout"), (tr,ca,te))},
        "subject_overlap": 0, "external_clinic_holdout": False,
        "calibration": {"baseline": summary(gc,yc,np.full(len(yc),median)), "challenger": summary(gc,yc,cal)},
        "holdout": {"baseline": summary(ge,ye,base), "challenger": summary(ge,ye,test),
                    "paired_subject_MAE_delta_percentile_CI_95": boot_ci(subject_errors(ge,ye,test)-subject_errors(ge,ye,base)),
                    "near_zero_recorded_rating_count": int(np.sum(ye <= 5)),
                    "near_zero_recorded_rating_mean_abs_error": float(np.mean(np.abs(ye[ye<=5]-test[ye<=5]))) if np.any(ye<=5) else None},
        "uncertainty": {"nominal_coverage": .9, "calibration_subject_max_radius": float(radius),
                        "observed_holdout_all_observations_per_dog_coverage": float(np.mean([within[ge==k].all() for k in set(ge)])),
                        "mean_clipped_interval_width": float(np.mean(np.minimum(100,test+radius)-np.maximum(0,test-radius)))},
        "input_review": {"rows_with_complete_allowed_features": int(accept.sum()), "total": len(accept),
                         "rows_flagged_missing_or_unknown": int((~accept).sum())},
        "clinical_use": False, "runtime_seconds": time.perf_counter()-start,
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    try:
        print(json.dumps(run(parser.parse_args().workbook), indent=2, allow_nan=False))
    except Exception:
        print("Research evaluation stopped: source, schema, split or fit failed.", file=sys.stderr)
        sys.exit(2)
