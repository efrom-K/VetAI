# External veterinary data audit – v15
**23 December 2026 · engineering validation, not clinical evaluation.**

**Decision:** do not train, calibrate, or report a quality gain on the candidates below. The packaged v15 weights and default prediction path are unchanged. A GPU cannot repair an unverified reference diagnosis or a leaky evaluation split.

| Candidate | What was actually reviewed | Why not use it as an external test |
|---|---|---|
| [Veterinary Clinical Dataset](https://www.kaggle.com/datasets/lolhaterbro/veteriary-clinical-dataset) · MIT per dataset card | 10,000 rows, 10 columns, 20 exact duplicates beyond the first. The card reports synthetic expansion from approximately 1,000 real cases. | The downloaded CSV has symptom slots and medical history, but no dedicated reference-diagnosis, real/synthetic, patient-ID or clinic-ID field. Do not treat history or an animal name as the reference diagnosis or unique ID. |
| [Animal Disease Prediction](https://www.kaggle.com/datasets/shijo96john/animal-disease-prediction) · Apache-2.0 per card | 431 rows, 22 columns, 10 exact duplicates beyond the first. A field named `Disease_Prediction` exists. | No patient or source/clinic ID in the CSV; the card does not establish that the label is a verified veterinary outcome. Row-level random splitting and equating species-specific features with missing v15 fields are inappropriate. |
| [Animal Veterinary Health Dataset](https://www.kaggle.com/datasets/sathwiknomula/animal-veterinary-health-dataset) | Card-only check: pregnancy and delivery outcomes. | Different target population and task. |
| [Animal Disease](https://www.kaggle.com/datasets/gracehephzibahm/animal-disease) | Card-only check: symptoms and a dangerous/not-dangerous outcome. | Binary risk classification is not the v15 diagnosis space. |
| [Goat Images](https://www.kaggle.com/datasets/kartikeybartwal/dataset) | Card-only check: goat images. | Wrong modality, target and species for this experiment. |

A licence permits specified uses; it is not evidence that labels are correct or that records are independent. “No eligible cohort among these five” is not a claim about all of Kaggle.

Follow-up: [expanded academic and Kaggle survey](veterinary-data-survey.md), including a reproduced patient-leakage experiment on a real hospital cohort.

### Reproduce the two CSV summaries locally

Download the original ZIPs from the links above. No Kaggle token, network or GPU is needed by these commands. The checker reads the named CSV member in memory, prints only aggregate counts, header and the CSV checksum, and never prints case records.

```sh
python research/audit_csv.py clinical /path/to/clinical.zip
python research/audit_csv.py prediction /path/to/prediction.zip
```

| CSV | SHA-256 of uncompressed CSV bytes |
|---|---|
| veterinary_clinical_data.csv | `0c3b0ce7dda85fd848be6a309cfd064d771a79c5bcfd6d9d53623f5fdf07c2a9` |
| cleaned_animal_disease_prediction.csv | `769d56c41c6b8616bfbe696fb20cca0052ea469b70f92e58c18845d22372166e` |

### Research input preflight

`POST /research/preflight` takes the same JSON envelope as `/predict`. Unlike the legacy prediction route, it does not silently ignore unknown keys or coerce strings, floats and booleans to binary integers. It rejects a sample with no active known feature; it returns counts and reason codes, never arbitrary feature names or a prediction. Use the **status in the body** (`reject` or `schema_compatible`), not just HTTP 200. Malformed JSON is rejected by FastAPI. A pass establishes schema compatibility only; an otherwise empty case with one valid feature can pass. It does not validate clinical sufficiency, supply missing observations or establish model calibration. The legacy route does not enforce this gate automatically.

Unit tests: `python -m unittest discover -s tests -v`. With the release model and dependencies installed, start `uvicorn api:app --host 127.0.0.1 --port 8000` from the repository root, then run `python research/smoke_api.py http://127.0.0.1:8000`.

### What actually ran

Native Apple M2 CPU, TensorFlow 2.11.0, official v0.4.1-alpha H5 file (SHA-256 `32d6352627de7d9374d8339bb4194c4eddea31b5f0841574016fe1d66dd73a43`). The release API loaded **243 features and 250 labels**. Six unit checks passed, six live preflight cases agreed with expected status, and a synthetic request to the unchanged `/predict` returned HTTP 200 with three results. The service bound only to loopback and was stopped after testing.

Rerunning `python benchmark_inference.py` compared legacy Keras versus graph inference (100 loopback requests per mode): median **18.77 vs 2.51 ms**, p95 **19.86 vs 2.84 ms**. All 42 synthetic fixtures had identical API scores and top-three labels. The preflight does not accelerate the legacy route; these timings reproduce the previously implemented graph optimization. Clinical predictive quality was not measured.

### What would justify the next experiment?

1. Obtain a licensed, appropriately de-identified canine/feline cohort with auditable reference labels, feature collection timing, known real-case provenance, and stable pseudonymous patient and source groups. An encounter after the target is established must not supply features for earlier prediction.
2. Agree on a veterinary-reviewed feature and label mapping, including unmapped findings, unknown versus absent, target coverage, and a policy for ambiguous cases **before** testing.
3. Reserve independent source/time and patient groups for test, keep repeated visits together, remove cross-split duplicate/near-duplicate records, and keep real and synthetic data distinct. Fit transformations, train and tune abstention/calibration only on development folds.
4. Freeze model/preprocessing and compare the baseline and a single challenger on the same untouched patients; report denominators, class support, top-1/top-3, macro recall, calibration/Brier score and coverage versus risk, with patient-clustered uncertainty. If source independence is unverified, report that limitation rather than an external-performance claim.

No patient-level holdout, external F1, reliability, uncertainty interval, or comparison of clinical models is reported in this audit.
