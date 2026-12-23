# Research experiment: recorded severity in the Dog Pain Database

23 December 2026 · offline Mac Apple Silicon · **Not a diagnosis, pain assessment tool, treatment recommendation, or v15 model update.**

## Source and target

The [Dog Pain Database V2](https://zenodo.org/records/15304081) is a real veterinary research dataset from the University of Bern's Vetsuisse small animal clinic, shared under CC BY 4.0. Citation: Bremhorst, A. and contributors (2025), Dog Pain Database, Zenodo record 15304081. The [peer-reviewed methodological study by Braghetti et al. (2025)](https://doi.org/10.3389/fvets.2025.1600619), sections 4.2 and 5, describes the clinical recruitment, owner consent, context-specific timing, and measurement of observer-rated pain intensity on a 0–100 visual analogue scale (VAS), alongside the separate CMPS-SF tool.

The actual workbook labels the numeric column U **Estimated severity**, rather than explicitly labeling it VAS. Its observed numeric range is 0–88 and matches the documented 0–100 range. We evaluate this recorded numeric observer assessment, not an independently measured pain state or confirmed disease. The exact column-to-instrument mapping needs author verification before calling these VAS accuracy metrics. Pain perception and observer ratings are imperfect and context-dependent.

Zenodo SHA-256 for the downloaded 251,320-byte workbook:
`9a72e1532f5c8b0c8200f75135a11bcae9bb60cf7f25e1565483f0136329e82a`. MD5 matches the repository. No case records, values tied to individual dogs, fitted model weights or clinical notes are saved in Git or uploaded anywhere.

## Design

Of 594 observations and 184 IDs in the workbook, 557 observations from 181 dogs have valid numeric severity in [0,100]; 37 missing or non-numeric observations excluded, never labeled zero.

Features deliberately restricted to D (body weight in explicitly stated kg), F (sex), O (contemporaneous situation: pre/post operation, hospitalized, emergency initial/follow-up, consultation; other strings unknown). This is a retrospective association task, **not an earlier-in-time prediction**. Per-record age could not be calculated from an observation date. Neuter status can change during the recorded care episode; breed and patient category are excluded to avoid unstable or future-state encoding. No treatment, primary diagnosis, identifier, medical text, pain subtype, pain duration, observer rating components, Glasgow items, or later measurements become features. The diagnostic v15 model is not used.

- Sort eligible distinct dog IDs; deterministic shuffle with seed 20261223; split 60/20/20 by dog. Train, calibration and holdout sets contain no shared IDs.
- Compare a constant **training weighted median** (each dog with equal overall weight) with a fixed **ridge regression**, alpha 10, using train-only median imputation/standardization and categorical encoding. Weight each observation inversely by its dog's observation count. Unknown categories remain explicit; missing numerical inputs are imputed using training only.
- Fit on train only, clip predictions to [0,100]. Calibration is reserved for uncertainty, holdout for evaluation. This is exploratory single-cohort comparison, not a pre-registered clinical trial.
- Primary metric is mean of dog-level MAE, so frequently observed dogs do not dominate. Compare the same 37 held-out dogs with 2,000 paired dog-cluster bootstrap draws; this gives a descriptive percentile interval for within-cohort comparison.
- As a conservative uncertainty diagnostic, take the empirical split-conformal quantile of each calibration dog's maximum absolute residual (nominal 90% simultaneous observation coverage within one dog). Single-visit prediction coverage is not the same target. Exchangeability and transfer across clinics are not established.
- Flag incomplete weight/sex/situation. Do not use any prediction as a clinical action; no confidence threshold indicates a safe clinical score. Report the lowest recorded rating subset (0–5, chosen purely as a scale-range check, **not** a treatment or clinical cut-off).

## Results

Native ARM64 Mac, Python 3.10, NumPy 1.24.4 / scikit-learn 1.3.2, CPU only, no Kaggle job.

| Split | Dogs | Observations |
| --- | ---: | ---: |
| Training | 108 | 327 |
| Calibration | 36 | 104 |
| Held out | 37 | 126 |
| Cross-partition dog overlap | 0 | — |

| Metric | Weighted-median baseline | Fixed ridge challenger |
| --- | ---: | ---: |
| Calibration dog-mean MAE | 12.55 | 11.21 |
| Holdout dog-mean MAE | 15.79 | 14.33 |
| Holdout row MAE | 13.98 | 13.13 |
| Holdout row RMSE | 17.44 | 16.16 |

Dog-mean MAE improves by **9.2%** on the held-out dogs. Paired difference (challenger − baseline, negative better) −1.45 points; 95% dog-cluster bootstrap percentile interval **[−2.49, −0.48]**. This reflects the particular small held-out sample, not performance uncertainty for new hospitals.

### Findings that rule out a clinical release

- Seven held-out observations have recorded rating ≤5. On these the challenger MAE is **27.79 points**. These are low recorded ratings, not proven absence of pain or healthy negative controls.
- Calibration radius **30.89 points**; average clipped interval width **60.04 points** on a 100-point scale. All observations fell inside the interval for only **32/37 held-out dogs (86.5%)**, despite targeting nominal 90%. No clinical confidence or guarantee.
- **11 of 126** holdout observations lacked a supported value of weight, sex or situation. Flagged for input review, never interpreted as confident clinical output. Primary metrics include them, not only complete cases.
- One referral facility, convenience enrolment of dogs with potentially painful conditions, selection exclusions and observer subjectivity. No independent-facility validation. Real non-pain controls and cat data are not represented. No 250-class diagnostic accuracy can be inferred.

The useful engineering result is a reproducible, leak-resistant benchmark on real animal data, and the negative result warns against adding an automatic pain predictor to VetAI. The small association gain does not establish practical clinical utility.

## Reproduce

Obtain V2 workbook at the Zenodo link above. Keep it outside Git. From the repository root with the documented NumPy/scikit-learn versions:

```sh
python -m research.benchmark_dogpain /path/to/dogpain.xlsx
python -m unittest discover -s tests -v
```

The runner validates the snapshot, reads only the selected cells, returns aggregates and generic errors, and does not use a network or expose an endpoint. Repeated execution reproduced all metrics exactly (excluding runtime); measured internal runtime roughly 0.05–0.33 seconds after Python imports, not a production latency benchmark. No model or workbook is published. PetEVAL access remains deferred.
