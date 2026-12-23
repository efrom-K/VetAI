# VetAI · research checkpoint and handoff

23 December 2026 · **Research complete for this iteration; no clinical release.**

This branch is separate from the deployed main branch. The v15 model, packaged weights, feature and label assets, default inference logic and production configuration are unchanged. The optional schema-preflight API exists only in this research branch. It does not evaluate diagnostic sufficiency, and a response is not a diagnosis or treatment recommendation.

## What was completed

| Work | Evidence | Conclusion |
|---|---|---|
| External data audit | [Kaggle](kaggle-external-audit.md), [expanded survey](veterinary-data-survey.md) | 20 initial candidate sources considered across both passes. None establishes a clinically validated external test set for all v15 labels. |
| Group leakage | [Bern cohort survey](veterinary-data-survey.md) | 82–96% overlap of test dogs with training in random row splits; none after grouping. |
| Observer scoring, Bern | [Held-out dog study](dogpain-rating-research.md) | 557 observations/181 dogs; 37 held-out dogs; dog-average MAE 15.79 → 14.33 on the recorded 0–100 rating. Near-zero rating MAE 27.79; interval width 60.04. A single clinic. |
| Transfer, Ohio | [Frozen transfer](ohio-rating-transfer.md) | 39 observations/20 independent dogs; 14.24 → 12.82 MAE; first postoperative-day bias +12.97. Mapping between recorded instruments remains uncertain. |
| Corrected Ohio estimates | [Exploratory grouped calibration](ohio-calibration-results.md) | Same viewed Ohio cohort, leave-one-dog-out. Dog-average MAE 9.10, phase-only median 9.19, interval width 54.21; 17/20 dog-level coverage. All 39 estimates exceed the specified 30-point engineering precision threshold. No further tuning on these cohorts is warranted. |
| Note privacy | [Synthetic prototype](peteval-privacy-research.md) | Fabricated notes only; F1 0.250 → 0.842, five annotated identifiers still partly or fully missed. No anonymity guarantee, no real PetEVAL results. |
| Inference | [M2 engineering benchmark](kaggle-external-audit.md) | 2.51 ms median and 2.84 ms p95 on loopback with existing graph optimization; 42 synthetic parity examples. Not a clinical accuracy result. |

## Reproduce software checks

With the documented dependencies (Python 3.10, NumPy 1.24.4, scikit-learn 1.3.2), the pinned research data may be retrieved directly from the cited publishers where authorized. Keep all raw data in a restricted location outside the repository. No third-party data or trained-model artefact is distributed with this research branch; the repository's existing project license is unchanged. Bern source CC BY 4.0, Ohio source PLOS CC BY (accompanying data subject to publisher terms), and synthetic fixtures authored within the project. Dataset publisher licenses are separate from the code license.

```sh
python -m unittest discover -s tests -v
VETAI_BERN_XLSX=/local/bern.xlsx VETAI_OHIO_XLSX=/local/ohio.xlsx python -m unittest discover -s tests -v
```

Local final check: **28/28** tests including both real-workbook checks; six local schema-preflight requests passed and the existing synthetic /predict smoke returned 200 with three hypotheses. The temporary loopback service was stopped after testing. No clinical decision, remote deployment, or real case ingestion occurred. Without the workbooks the two optional real-data checks are skipped. The gated PetEVAL input format and its real benchmark remain unverified; do not fetch or request access as part of this checkpoint.

## Stop and restart conditions

Do not ship the observer-rating or masking prototype as a clinical feature. Stop model tuning on Bern/Ohio; Ohio is no longer untouched. Resume only when a separate, properly licensed clinical cohort has verified subject grouping, compatible outcomes, instrument and observation timing, and a veterinary-reviewed evaluation protocol. For v15, disease-level reference diagnoses and patient/clinic-disjoint test data are required before calling any score clinical accuracy. Until those conditions are met, classify the work as offline engineering research, not a medical product release.

The existing GitHub production workflow deploys on main pushes. Keep this checkpoint on its own branch and do not merge/deploy as part of this iteration.
