# Does a Bern observer-rating model transfer to other dogs?

**Research only.** An independent US cohort gives the previously fixed model a small improvement over a constant, but it substantially overestimates postoperative ratings. Not a clinical pain measure, v15 validation, or reason to deploy.

**Source.** Hettlich BF, Cook L, London C, Fosgate GT (2017), [Ohio State trial](https://doi.org/10.1371/journal.pone.0172822), [S1 Data workbook](https://doi.org/10.1371/journal.pone.0172822.s005). Twenty client-owned dogs with thoracolumbar disc extrusion; no invasive intervention is part of this reanalysis. The authors report owner consent. The article is CC BY; [PLOS terms](https://plos.org/terms-of-use/) cover accompanying materials unless otherwise indicated. No workbook is redistributed. SHA-256: `6213d28b9038d22d2f5262b1e3925fd85d6795f977c7aa0d8245cf784594af7f`. The [Swiss source, licence, preprocessing and dependencies](dogpain-rating-research.md) are unchanged.

**Design.** The [protocol](ohio-rating-protocol.md) was locally committed before running the new comparison (after reading source metadata, headers, and published study, not blinded external preregistration). No Ohio-derived training, calibration, model selection or threshold. Bern: 108 dogs train / 36 calibrate, same split and same ridge fit, old holdout not scored. Ohio: one preoperative value missing, 19 pre-op and 20 day-1 readings from 20 dogs, zero missing demographics. Map Ohio's preoperative/day-1 VAS from 0–10 to 0–100; postoperative workbook ratings average two evaluators. The Bern 'Estimated severity' field has not been independently confirmed as identical to this VAS. This scale mapping is an exploratory stress test, **not an equivalence or validity finding**. Surgical group, prior ratings, diagnoses and later outcomes are not predictors. No causal inference or comparison of treatments.

| External comparison, points on 0–100 range | Bern constant | Bern fixed ridge |
|---|---:|---:|
| Equal weight per dog: absolute error, primary | 14.24 | 12.82 |
| Pre-op absolute error (19 dogs) | 13.05 | 11.87 |
| Day 1 absolute error (20 dogs) | 15.45 | 13.81 |

Difference −1.42 points; paired dog-bootstrap descriptive 95% interval [−2.30, −0.47]. Thirteen dogs improved and seven worsened. Mean signed error (prediction minus observed) was −2.23 pre-op and **+12.97** at day 1. Bern's frozen nominal 90% interval covered all observed visits for 18/20 dogs but averaged **58.06 points wide**; this fraction in 20 subjects does not establish reliable coverage. Diagnosis, treatment, other clinics, ages, breeds and injury types cannot be inferred. No patient-level predictions, clinical text, weights or personal data in output.

**Run locally** (default dashboard and prediction API unchanged):
```sh
python -m research.ohio_transfer /local/bern.xlsx /local/ohio.xlsx
VETAI_BERN_XLSX=/local/bern.xlsx VETAI_OHIO_XLSX=/local/ohio.xlsx python -m unittest discover -s tests -v
```
Only the two pinned source workbooks are accepted. Output is aggregate JSON. Model and all inputs stay on the Mac; no Kaggle job, external API or dedicated GPU required.
