# Exploratory Ohio calibration: better averages, still not suitable for individual estimates

**Research only.** See the [fixed protocol](ohio-calibration-protocol.md), which was committed at `331bc8b` before this experiment's numerical results. The Ohio dataset is the **same previously inspected cohort**, not a new independent test. Source citation, licence, study definitions, pinned files and limitations are in the [Ohio transfer report](ohio-rating-transfer.md). No new data collection or human/animal intervention is implied. The VAS scale mapping between sites remains unverified.

All 20 Ohio dogs contribute to the outer evaluation once each. Within each fold, 10 *other* dogs fit the phase adjustment and 9 *other* dogs calibrate the interval. All visits of the held-out dog remain outside the two sets. The original Bern ridge is fixed (alpha 10, original 108 train dogs); original Bern interval calibration uses 36 dogs only. The original Bern test is not used. Neither Ohio surgery assignment nor ratings of the held-out dog enter its fitted estimate.

| Observed metrics (0–100 points) | Frozen Bern ridge | Ohio offset + ridge | Ohio phase-only median |
|---|---:|---:|---:|
| Equal-dog MAE (20 dogs) | 12.82 | 9.10 | 9.19 |
| Pre-op MAE (19 observations) | 11.87 | 11.89 | 12.00 |
| Day-1 MAE (20 observations) | 13.81 | 6.84 | 6.86 |
| Pre-op signed bias | −2.23 | −2.43 | −2.42 |
| Day-1 signed bias | +12.97 | −1.26 | −1.26 |
| Pre-op interval coverage | 17/19 | 16/19 | 17/19 |
| Day-1 interval coverage | 20/20 | 20/20 | 20/20 |
| All visits, dog coverage | 18/20 | 17/20 | 18/20 |
| Mean interval width, all observations | 58.06 | 54.21 | 54.56 |
| Mean interval width, pre-op | 57.08 | 59.41 | 59.74 |
| Mean interval width, day 1 | 59.00 | 49.28 | 49.64 |
| Accepted by 30-point width/feature review gate | 0/39 | 0/39 | 0/39 |

Signed bias = estimated score − recorded score. Nominal 90% simultaneous subject-level split-conformal calibration; local radii range from 17.72 to 51.93 (offset) and from 18.00 to 51.50 (phase-only median) in the 20 outer folds. Observed coverage and errors are descriptive; fold training/calibration sets overlap and observations on a dog are dependent. Coverage on this cohort cannot be guaranteed prospectively.

## Decision

The phase adjustment cut average dog-level error by 29% relative to the frozen Bern ridge and halved day-1 MAE. However, the phase-only median is almost indistinguishable from the adjusted model (difference only 0.083 points in dog-level MAE). The local averages explain almost all the improvement; no useful additional signal of demographics is demonstrated. Coverage did not improve, precision remained poor, and all 39 estimates in every method failed the predetermined 30-point engineering precision gate. This is not a clinical threshold. The accepted subset is empty, so accepted-subset error is undefined, not zero.

Stop optimizing these two cohorts. Further tuning on them would not validate a clinical prediction system. A new consecutive cohort with documented matching instruments, assessment times and independent patients, followed by a fixed external evaluation with a clinically justified target and abstention criteria, is required before reconsidering individualized estimates. Clinical deployment of this estimate is not warranted. Neither the broad VetAI v15 classifier nor any production interface changed.

## Reproduce

On the Mac (Python 3.10, NumPy/scikit-learn versions as in the [Bern report](dogpain-rating-research.md)):
```sh
python -m research.ohio_calibration /local/bern.xlsx /local/ohio.xlsx
VETAI_BERN_XLSX=/local/bern.xlsx VETAI_OHIO_XLSX=/local/ohio.xlsx python -m unittest discover -s tests -v
```
The pinned workbook loaders are reused. The script emits aggregate JSON only; raw data stays outside Git, no fitted models are saved, no resource outside this Mac is needed.
