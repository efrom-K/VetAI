"""Exploratory grouped calibration analysis. Aggregate research outputs only."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from research import benchmark_dogpain as bern
from research.ohio_transfer import ohio_rows, TIMES

WIDTH_TARGET = 30.0
PHASES = tuple(TIMES.values())


def fold_masks(groups):
    dogs = sorted(set(groups))
    if len(dogs) != 20:
        raise ValueError("protocol requires 20 independent dogs")
    for idx, dog in enumerate(dogs):
        others = [x for x in dogs if x != dog]
        np.random.default_rng(bern.SEED + idx).shuffle(others)
        yield np.isin(groups, others[:10]), np.isin(groups, others[10:]), groups == dog


def phase_location(values, phase, fit):
    locations = {}
    for value in PHASES:
        eligible = fit & (phase == value)
        if not eligible.any():
            raise ValueError("missing fit phase")
        locations[value] = np.median(values[eligible])
    return np.array([locations[value] for value in phase])


def summarize(groups, phase, y, prediction, radius, complete):
    if not (np.isfinite(prediction).all() and np.isfinite(radius).all()):
        raise ValueError("missing predictions or calibration radius")
    error = prediction - y
    covered = abs(error) <= radius
    width = np.minimum(100, prediction + radius) - np.maximum(0, prediction - radius)
    accepted = complete & (width <= WIDTH_TARGET)
    def subgroup(m):
        return {"dogs": len(set(groups[m])), "observations": int(m.sum()),
                "dog_mean_mae": float(bern.subject_errors(groups[m], y[m], prediction[m]).mean()) if m.any() else None,
                "row_mae": float(abs(error[m]).mean()) if m.any() else None,
                "row_signed_bias": float(error[m].mean()) if m.any() else None,
                "row_interval_width_mean": float(width[m].mean()) if m.any() else None,
                "rows_covered": int(covered[m].sum())}
    return {**subgroup(np.ones(len(y), dtype=bool)),
            "dogs_all_visits_covered": sum(bool(covered[groups == dog].all()) for dog in set(groups)),
            "radius_range": [float(radius.min()), float(radius.max())],
            "phase": {name: subgroup(phase == name) for name in PHASES},
            "accepted": subgroup(accepted),
            "rejected_observations": int((~accepted).sum())}


def evaluate(groups, x, y, frozen, frozen_radius):
    phase = x[:, 2]
    complete = np.array([np.isfinite(r[0]) and r[1] != "unknown" and r[2] in PHASES for r in x])
    names = ("offset_ridge", "local_phase_median")
    held = {name: (np.full(y.shape, np.nan), np.full(y.shape, np.nan)) for name in names}
    seen = np.zeros(len(y), dtype=int)
    for fit, cal, test in fold_masks(groups):
        if (fit & cal).any() or (fit & test).any() or (cal & test).any():
            raise ValueError("split overlap")
        seen[test] += 1
        correction = phase_location(y-frozen, phase, fit)
        local = phase_location(y, phase, fit)
        preds = (np.clip(frozen + correction, 0, 100), local)
        for name, pred in zip(names, preds):
            r = bern.interval_radius(groups[cal], y[cal], pred[cal])
            estimates, radii = held[name]
            estimates[test] = pred[test]
            radii[test] = r
    if not np.all(seen == 1):
        raise ValueError("each observation must be held out once")
    held["frozen_ridge"] = (frozen, np.full(y.shape, frozen_radius))
    return {name: summarize(groups, phase, y, p, r, complete) for name, (p, r) in held.items()}


def run(bern_path, ohio_path):
    _, rows = bern.load(bern_path)
    train, calibration, _ = bern.partitions(rows)
    _, xt, yt, wt = bern.arrays(train)
    gc, xc, yc, _ = bern.arrays(calibration)
    groups, x, y, _ = bern.arrays(ohio_rows(ohio_path))
    model = bern.fit_fixed_ridge(xt, yt, wt)
    frozen = np.clip(model.predict(x), 0, 100)
    nominal = bern.interval_radius(gc, yc, np.clip(model.predict(xc), 0, 100))
    return {"research_only": True, "independent_external_test": False,
            "outer_dogs": len(set(groups)), "outer_observations": len(y),
            "per_fold_fit_dogs": 10, "per_fold_calibration_dogs": 9,
            "engineering_width_target": WIDTH_TARGET,
            "methods": evaluate(groups, x, y, frozen, nominal),
            "clinical_release": False}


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
