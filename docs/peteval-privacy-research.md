# PetEVAL note privacy research

December 2026. **Experimental, offline and non-diagnostic.** This module tests candidate identifier spans and masks them in memory only. It never asserts that a note is anonymous, is not a medical model, and is disconnected from the production API, Streamlit demo, and v15 weights. No clinical text is sent to any cloud service.

## Source and release status

[Farrell et al., BioNLP 2025, pp. 341–353](https://aclanthology.org/2025.bionlp-1.29/) describe 17,600 consultations, clinic-separated train/development/test groups of 11,000 / 1,600 / 5,000, and a distinct pool of inserted pseudonyms for train/test. Real consultation records use replacements for identifiers, so recognition of these replacements is the benchmark task; this is not assurance of performance on unprocessed notes.

Figure 1 presents fields named `savsnet_id` (consultation identifier), `text`, `icd_11_chapter`, `disease_ner_entities`, and `anonymisation_ner_entities`. For the privacy task the paper describes `PER`, `LOC`, `TIME`, `ORG` and `MISC`: people/pets, places, times/dates, organisations and other identifiers. The adapter implements the example's character-span triples `[start, end, label]`, assuming half-open offsets; actual Parquet representation and offsets must be checked once access is available. The disease and syndrome fields are not read by this module.

The [official Hugging Face card](https://huggingface.co/datasets/SAVSNET/PetEVAL) declares Apache-2.0 but gates files behind login and sharing of account information under its access conditions. Its [public file tree](https://huggingface.co/datasets/SAVSNET/PetEVAL/tree/main/data) lists only one test Parquet, not the paper's training and development files. The published split design is evidence from the authors, not something locally verified yet. No consent was given on the user's behalf; no gated file was downloaded.

**Access next step (owner):** open the dataset card, sign in, review the access conditions and decide whether to accept them personally. If approved, manually download the authorized test file into a private folder outside Git. Verify data-use scope; don't paste a token into chat. Do not fetch raw clinical notes via Kaggle or a public/shared notebook.

## Local entry point

No TensorFlow or model weights needed, no server and no external network calls. Python 3.10+.

```sh
python -m research.benchmark_note_privacy
python -m unittest discover -s tests -v
```

The fixed rule baseline handles common explicit identifier formats; the contextual challenger also considers field hints, organisation/place phrases and additional time/code formats. It does not infer a diagnosis or fill missing clinical details. The benchmark scores typed exact-match spans and also counts annotated characters left uncovered and any partly/fully unmasked entities. Even if every annotated span is detected, unknown/unannotated identifiers remain possible.

The synthetic examples are authored fixtures, not independently collected clinical cases. There are four development and twelve holdout fixtures, with disjoint artificial consultation, patient and clinic IDs, verified programmatically. We deliberately retain difficult identifiers and negative examples. No fitting or tuning against real records. The same developer authored fixtures and rules; no claim of blinded test or generalisation.

### Synthetic smoke results

| Metric (12 notes, 21 annotated entities) | Explicit baseline | Context challenger |
| --- | ---: | ---: |
| Typed exact precision | 1.000 | 0.941 |
| Typed exact recall | 0.143 | 0.762 |
| Typed exact F1 | 0.250 | 0.842 |
| TP / FP / FN | 3 / 0 / 18 | 16 / 1 / 5 |
| Partly or fully unmasked annotated entities | 18 | 5 |
| Notes with unmasked annotated entity | 10 | 4 |
| Annotated characters left uncovered (of 278) | 230 | 70 |

These numbers establish software behaviour on fabricated English fixtures only. The challenger still misses identifiers. **Never send or disclose candidate-masked notes by treating detector output as a safety certificate.** Human review remains mandatory.

## Controlled real-data benchmark after personal approval

For a manually downloaded authorized test snapshot, the optional reader requires a locally installed, compatible `pyarrow` and an explicit file digest. That code path has not yet been run on PetEVAL.

```sh
shasum -a 256 /path/private/test-00000-of-00001.parquet
python -m research.benchmark_note_privacy --peteval-test /path/private/test-00000-of-00001.parquet --sha256 <recorded_sha256>
```

Pin the actual file revision and digest; verify schema and offsets before interpreting scores. The reader strictly limits expected size/count, requests only the privacy fields, and emits aggregate metrics or a generic failure. It does not expose any note, identifier or prediction text to stdout/stderr. Existing `savsnet_id` counts consultation uniqueness only. Do not infer patient or clinic grouping from this field. If independent patient/clinic IDs are unavailable, results report group overlap as unknown. Do not recreate random row-level train/test from the released test file.

If authorized development/training partitions become available, keep them distinct, use verified grouping metadata to prevent subject/site overlap, fit a distinct challenger locally, tune only with development, freeze version and run a single untouched test comparison. Preserve per-entity support, precision/recall/F1 and missed-identifier counts. Report the no-data, missing metadata and incomplete category support constraints. The deployed model remains unchanged.

There is no release of weights, notes, or benchmark data, no production route, no automatic diagnoses or treatment, and no certified anonymity claim.
