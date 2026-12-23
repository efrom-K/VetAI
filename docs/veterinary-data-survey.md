# Expanded external-data survey
23 December 2026 · VetAI v15 experimental branch. Follow-up to the [first audit](kaggle-external-audit.md). No external clinical validation claimed.

## Stronger scientific sources

| Rank / source | Access and provenance | Fit and decision |
| --- | --- | --- |
| 1 · [PetEVAL](https://huggingface.co/datasets/SAVSNET/PetEVAL), [BioNLP 2025 paper](https://aclanthology.org/2025.bionlp-1.29/) | Apache-2.0; 17,600 annotated real UK veterinary notes, authors' clinic-separated 11,000 / 1,600 / 5,000 split. Gated files: sign in to Hugging Face and agree to share account information. No acceptance or download attempted. | **Best for a separate note-processing research module**: evaluate de-identification or extraction for later, human-reviewed structuring of history. Text contains later findings and diagnoses; tags concern text spans/syndrome chapters, not independently established v15 disease outcomes. No patient IDs or overlap independently verified. |
| 2 · [Urogenital clinical cases, Mendeley v1](https://data.mendeley.com/datasets/6cjnjmtv2h/1) | CC BY 4.0, single practice in the Caribbean, Jan–Jun 2025. Contributor states history, initial signs, laboratory/imaging findings, differential and definitive diagnoses, with instrumentation details. CSV listed at 15.5 KB. Direct API file fetch was not successful (403 on version endpoint); row count and grouping not verified. | **Most direct schema candidate**, but narrow urogenital coverage, no external-site holdout; source-labelled outcome is not automatically adjudicated. Seek documented chronology and patient groups before a small retrospective mapping study. Do not treat this as external accuracy yet. |
| 3 · [Dog Pain Database v2](https://zenodo.org/records/15304081) | CC BY 4.0. Bern/Haifa/Lincoln collaboration, one Swiss referral hospital, owner consent and research ethics documented; authors report 200 dogs. Workbook retrieved and checksum matched. Actual file contains 594 observations for 184 populated unique dog IDs, see below. | Strong adjacent research cohort for assessment-data quality and subject-level leakage checks; repeated observations, mixed clinical context and pain-specific measures, no independent hospital. Primary diagnosis free text is not the fixed v15 disease vocabulary. No diagnostic training. |
| 4 · [Canine mitral valve staging, Dryad](https://doi.org/10.5061/dryad.6wwpzgn66), [Journal of Veterinary Internal Medicine](https://doi.org/10.1111/jvim.16687) | Prospective research at UC Davis/Colorado State University: 117 dogs, three clinical categories (60/31/26). Repository documents the workbooks and reports that download requires login. Licence terms and patient/site columns were not verified in the files. | Separate, narrow cardiac staging study only. The outcome definition uses examination/imaging, so target-defining measurements must not be inputs for an experiment on earlier observations. Not compatible with broad v15 diagnosis evaluation. |
| 5 · [Dog Aging Project](https://dogagingproject.org/data-access), [data-use rules](https://dogagingproject.zendesk.com/hc/en-us/articles/4421111559191-How-do-I-access-Dog-Aging-Project-Curated-Data) | Broad longitudinal dog cohort with anonymous curated veterinary record extracts, questionnaires and laboratory data. Application and individual DUA; separate commercial-data negotiation. [Research on agreement](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0342427) distinguishes owner reports from veterinary records. | Promising for a funded/approved canine cohort once extract and outcome definitions, licensing and patient/time/site split inspected. No account application submitted. |
| 6 · [SAVSNET University of Liverpool](https://www.liverpool.ac.uk/savsnet/research/using-savsnet-data-for-research/) | Clinical and lab records from participating UK clinics. Full applications currently restricted to funded applicants; committee review. | Strong clinical source under appropriate agreement. Not unrestricted files; no application or third-party contact. |
| 7 · [VetCompass Australia](https://vetcompass.sydney.edu.au/) and [RVC open-data conditions](https://www.rvc.ac.uk/Media/Default/VetCompass/200408%20User%20information%20for%20applications%20of%20VetCompass%20Open%20Access%20data%20%282%29.pdf) | Australia requires ethics approval and verifies access. RVC limits released subsets to validation/learning without further formal-research ethical permission. | Work with project if permission and clinical outcome definitions obtained; don't repurpose the limited open subset for new clinical training. |
| 8 · [PhysioNet veterinary anesthesia](https://physionet.org/content/veterinary-vitals-anesthesia/1.0.0/) | 226 verified routine anesthesia cases (191 dogs/35 cats), 241 files, one Korean hospital. Some animals have multiple cases but linking animal IDs are withheld. | Different task: physiologic time-series under anesthesia. Not v15 diagnostic data; no independent animal split. |

## Second Kaggle catalog pass

Public Kaggle API searches: veterinary clinical records, pet disease diagnosis, dog disease prediction, cat disease symptoms, canine clinical data. Seven additional candidates beyond the first five. Human medical records were excluded.

| Dataset | Audit |
| --- | --- |
| [Animal Health Records](https://www.kaggle.com/datasets/blaineee/animal-diagnostics) CC BY 4.0 | CSV actually downloaded in memory: **2,000 rows, 24 columns**, no full-row duplicate. Has patient ID, dates, species, presentation, examination notes and a column named definitive diagnosis. SHA-256 `278b7b46ee8e32245055c5715f064090b4d0e2d5807cce43af0266fa70bdda18`. |
| [Veterinary Health Dataset](https://www.kaggle.com/datasets/blaineee/veterinary-health-and-parasitology-dataset) CC BY 4.0 | CSV actually downloaded in memory: **2,143 rows, 36 columns**, no full-row duplicate. Has animal ID, species, dermatology observations and final diagnosis column. SHA-256 `dee80b0b18cd0933c87e309babb0c00f164981cc11aaa9b8ab385a9e06f20217`. |
| [Pet Health Symptoms](https://www.kaggle.com/datasets/yyzz1010/pet-health-symptoms-dataset) MIT | Author explicitly identifies 2,000 LLM-generated sentences. Excluded as real cases. |
| [Animal Diseases](https://www.kaggle.com/datasets/mehakdeepkaur1007/animal-diseasesdogcatcowbuffalopoultry) | No meaningful data card, licence unspecified. Excluded. |
| [Multi-Species Zoo](https://www.kaggle.com/datasets/janvibhikadiya/multi-species-zoo-health-and-diagnotic-data) CC BY-SA 4.0 | Card explicitly describes 15,000 synthetic cases for exotic species. Wrong population and no real outcomes. |
| [Dog skin images](https://www.kaggle.com/datasets/youssefmohmmed/dogs-skin-diseases-image-dataset) Apache-2.0 | Images, no verified examination history, clinical source or subject independence; not compatible. |
| [Canine NODM immune and calcitriol](https://www.kaggle.com/datasets/jaredjaffey/canine-nodm-immune-and-calcitriol) | Licence unspecified, no substantive data-card provenance or compatible target definition. Excluded. |

The two dermatology files have different byte hashes and schemas but identical publisher descriptions and purported source locality. The author asserts clinical origin; no independently corroborating clinical institution/publication, process for establishing the reference outcome, cross-file patient linkage or independent clinic split was located. The columns alone are insufficient to establish this. Treat as unverified, not as proved synthetic and not as two independent cohorts. No raw cases or free text retained from these checks.

## Measured adjacent experiment: patient leakage in Dog Pain Database

Bremhorst et al., Dog Pain Database V2, Zenodo record 15304081, CC BY 4.0. Workbook SHA-256 `9a72e1532f5c8b0c8200f75135a11bcae9bb60cf7f25e1565483f0136329e82a`, MD5 matches record `a04685e69509a82bc6678d740fbfc9fb`. Actual file contains:

- 594 populated observations and 184 distinct dog IDs (paper/card recruitment count 200; difference not resolved);
- 138 repeated dog IDs, zero duplicates by dog + observation fields;
- 593 rows have a primary-diagnosis entry, with 202 distinct strings, not necessarily different diseases or independently adjudicated outcomes.

Reproduce on a local copy with `python research/audit_dogpain.py /path/to/dogpain.xlsx`. Reads only relevant columns, emits aggregates and refuses unrecognized workbook snapshots, without printing case text or IDs.

| Split seed | Ordinary random row split: overlapping / test dogs | Patient-group split: overlapping / test dogs |
| --- | --- | --- |
| 0 | 74 / 88 | 0 / 37 |
| 1 | 81 / 93 | 0 / 37 |
| 2 | 75 / 92 | 0 / 37 |
| 3 | 79 / 82 | 0 / 37 |
| 4 | 75 / 86 | 0 / 37 |

In these deterministic 80/20 comparisons, 82–96% of the test subjects in the ordinary split also appeared in training, versus 0% grouping by subject. This demonstrates why VetAI cannot use random observation splits for clinical validation. No diagnosis or pain model trained, no source-independent test possible with this hospital alone, and no predictive metric implied. The downloaded workbook stays outside Git.

## Recommendation

For existing v15, pursue the urogenital case series only after its file, outcome definition, input chronology and patient grouping are available; even a successful mapping would be subset-only. Larger cohorts need appropriate access agreements. For a useful immediate extension, consider a **separate, non-diagnostic note-de-identification benchmark** on PetEVAL once access is authorized. Use its published clinic partitions unchanged, fit on training only, compare a deterministic local text-processing baseline against a small CPU NER model, tune on development only, then evaluate held-out span precision/recall/F1 and missed identifiers. Never send clinical notes to a public kernel. A research text-processing result cannot validate v15's disease ranking, and no notes are imported automatically into the working model.

No Kaggle compute was needed for this audit; no model, weights or public notebook changed.

**Follow-up:** [recorded-severity experiment on real dog groups](dogpain-rating-research.md), with explicit limits and no diagnosis training.
