<h1 align="center">VetAI</h1>
<p align="center"><a href="README_RU.md">Русская версия</a></p>
<p align="center"><strong>From a structured veterinary exam to an explainable differential.</strong></p>
<p align="center">A clinical decision support research prototype · Rosbiotech University startup</p>

<p align="center">
  <a href="https://github.com/efrom-K/VetAI/releases/tag/v0.4.1-alpha"><img alt="Version 0.4.1 alpha" src="https://img.shields.io/badge/Release-0.4.1%20alpha-24756A?style=flat-square"></a>
  <a href="#model-and-data"><img alt="Neural Kernel v15_opt" src="https://img.shields.io/badge/Kernel-v15__opt-314B67?style=flat-square"></a>
  <a href="requirements.txt"><img alt="TensorFlow 2.11" src="https://img.shields.io/badge/TensorFlow-2.11-F39B38?style=flat-square&amp;logo=tensorflow&amp;logoColor=white"></a>
  <a href="api.py"><img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-087D6B?style=flat-square&amp;logo=fastapi&amp;logoColor=white"></a>
  <a href="app.py"><img alt="Streamlit demo" src="https://img.shields.io/badge/Demo-Streamlit-A53D4B?style=flat-square&amp;logo=streamlit&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="Source available for review" src="https://img.shields.io/badge/Source-Available%20for%20review-535D6D?style=flat-square"></a>
</p>

<p align="center"><a href="#demo">Demo</a> · <a href="#model-and-data">Model &amp; data</a> · <a href="#api">API</a> · <a href="#local-evaluation">Local evaluation</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#team">Team</a></p>

> **Research alpha. Not for clinical use.** VetAI ranks model hypotheses for review. Its scores and explanations do not establish a diagnosis, replace a veterinarian, or demonstrate clinical validity.

### External data research · completed checkpoint

Five public veterinary datasets were screened in the initial pass; the expanded survey covers 20 sources in total. The two closest CSVs (10,000 and 431 records) do not provide both verified diagnoses and independent patient/source groups. We did **not** retrain v15 or report clinical accuracy from them. The optional research-branch-only `POST /research/preflight` checks whether input fields map to v15 before a research import; it does not predict. See the [audit, exact CSV hashes and reproduction commands](docs/kaggle-external-audit.md).

On 23 December the release API was retested on an M2 CPU: **2.51 ms median / 2.84 ms p95** over loopback (100 calls, graph path; 18.77 / 19.86 ms legacy). All 42 synthetic parity fixtures matched. This reproduces the existing speed optimization; it is not an accuracy gain from Kaggle.

The [expanded academic survey](docs/veterinary-data-survey.md) identifies stronger candidates and reproduces a leakage audit on a real canine cohort (594 observations, 184 dogs). Random row-level splits reuse 82–96% of test dogs across training; grouping by animal removes that overlap. This is data-quality evidence, not a clinical metric.

A separate [offline note-privacy prototype](docs/peteval-privacy-research.md) now measures candidate identifier masking using synthetic veterinary notes, with an adapter designed from the PetEVAL paper. It has not been evaluated on the gated PetEVAL records and is not an anonymity guarantee. No working model or UI changes.

On an open real canine research cohort, a separate [severity-rating experiment](docs/dogpain-rating-research.md) used 557 observations from 181 dogs and a patient-disjoint holdout (37 dogs). MAE decreased from 15.79 to 14.33 on the recorded 0–100 rating (~9.2%), but large uncertainty and poor performance on low ratings rule out clinical use. No diagnostic model or working UI change.

[Independent Ohio cohort: external observer-rating transfer test, errors and limitations](docs/ohio-rating-transfer.md).

[Exploratory phase correction on the previously viewed Ohio cohort](docs/ohio-calibration-results.md): dog-equal MAE 12.82 → 9.10, but phase-only median 9.19; 0/39 estimates met the prespecified engineering precision gate. Not clinical validation.

**Checkpoint complete.** [Research handoff, results, reproducibility and stop criteria](docs/research-handoff.md). The research branch is not a clinical release; main and production remain unchanged.

## Demo

VetAI brings the case history, exam findings, ranked hypotheses, and a printable record into one workflow. The current demo interface is in Russian.

<p align="center">
  <img src="https://github.com/user-attachments/assets/a97f57de-9f8b-4a93-9806-1886699ba07e" alt="Russian-language VetAI v15 diagnostic session interface" width="900">
  <br>
  <em>Neural Kernel v15 demo during a structured case review.</em>
</p>

| Step | What VetAI does |
| --- | --- |
| **Capture** | Collects structured anamnesis, exam findings, and selected symptoms. |
| **Rank** | Encodes the findings and returns an ordered list of hypotheses; the API currently returns the top three. |
| **Explain** | Uses SHAP in the demo to show which input features moved a model score up or down. Attribution is not a causal explanation, and the score is not a validated clinical probability. |
| **Export** | Creates an A4 PDF protocol with case history, exam findings, selected symptoms, the leading result and an alternative. The [FPDF generator](pdf_generator.py) returns bytes in memory and uses DejaVu Sans for Cyrillic. |

## Model and data

**Neural Kernel v15_opt** uses TensorFlow 2.11 and Keras. The project explores a hybrid approach to veterinary tabular data, including gradient boosting, but the inference path exposed by this repository loads the Keras model. The pipeline aligns the case with the training feature order, applies the fitted preprocessor, and decodes the predicted labels. The project reports more than 200 input features, including one-hot encoded categories.

The project's documented training approach combines clinician-curated knowledge and synthetic cases. The team reports a v15 training corpus of **1.5 million records generated from structured disease profiles**. The project describes clinician review of those profiles against veterinary references and conversion to machine-readable training tables. Corpus size and review of profiles are not substitutes for independent clinical validation; the number of real cases and external-cohort results are not established in this README.

```mermaid
flowchart LR
    A["Structured findings"] --> B["Aligned features and fitted preprocessor"]
    B --> C["TensorFlow / Keras v15_opt"]
    C --> D["Ranked hypotheses"]
    D --> E["FastAPI: JSON"]
    D --> F["Streamlit: review, SHAP, PDF"]
```

Earlier design notes referenced Flask/Gunicorn, React-lite, and Protobuf 3.20. The checked-in demo starts **FastAPI/Uvicorn + Streamlit** and exposes **JSON**. The interface and API have separate entry points, although the supplied Compose configuration runs them together.

## API

| Method | Path | Returns |
| --- | --- | --- |
| GET | `/` | Service status and a model version label. This route alone does not verify the model artifacts loaded. |
| POST | `/predict` | `top_diagnoses`: up to three labels with model scores in the `probability` field. |
| GET | `/docs` | Interactive OpenAPI documentation (Swagger UI). |

Send a `symptoms` object whose keys use the artifact's feature names and values are integer indicators. This synthetic payload illustrates the format, not a medical recommendation:

```json
{
  "symptoms": {
    "Порода_собака": 1,
    "Возраст_молодой": 1,
    "Анорексия": 1,
    "Рвота_тащековая": 1
  }
}
```

## Local evaluation

For authorized technical evaluation only, with synthetic records. Use Docker on an x86-64 system. Before building, download **`full_neural_network_model_v15_opt.h5`** from the [v0.4.1-alpha release](https://github.com/efrom-K/VetAI/releases/tag/v0.4.1-alpha) and place it in the repository root alongside the bundled `full_preprocessor_v15.pkl`, `full_label_encoder_v15.pkl`, and `full_feature_names_v15.pkl`. Use only trusted model and pickle files.

```bash
docker build -t vet-ai-image .
docker run --rm -it \
  -p 127.0.0.1:8501:8501 -p 127.0.0.1:8000:8000 \
  vet-ai-image sh -c 'uvicorn api:app --host 0.0.0.0 --port 8000 & streamlit run app.py --server.address 0.0.0.0 --server.port 8501'
```

- **Demo:** `http://localhost:8501`. **API reference:** `http://localhost:8000/docs`.
- **GPU:** With a compatible NVIDIA driver and NVIDIA Container Toolkit, add `--gpus all` immediately after `docker run`. Omit it for CPU fallback. The [Dockerfile](Dockerfile) uses an NVIDIA-capable TensorFlow 2.11 base image either way.
- **Compose and CD:** The [Compose file](docker-compose.yml) starts both processes. For a local-only run, bind both ports to loopback as in the command above. The existing [GitHub Actions workflow](.github/workflows/deploy.yml) builds and restarts the Compose service on a self-hosted runner. Kubernetes is a deployment direction, not the checked-in deployment workflow.

## Benchmarks

**Reported project figures:** precision **0.94+**, recall **0.91+**. The published figures are development results; the evaluation cohort, split, and external validation necessary to interpret them clinically are not documented here. Latency is hardware- and workload-dependent.

The [benchmark script](benchmark.py) warms up the model, then measures a 1,024-item synthetic batch. Per-item batch time is not the same as end-to-end single-request latency.

```bash
docker run --rm --gpus all vet-ai-image python benchmark.py
```

### Hardware results

| Hardware Configuration | Compute module | Core Inference Latency (ms) | End-to-End System Latency (ms) | Status |
|:---|:---|:---|:---|:---|
| **Workstation:** i5-11400f / 16GB ddr4 3200/ **NVIDIA RTX 3060 12GB GDDR6** | **GPU (CUDA)** |**0.0695 ms**| **58 ms** | Real-time |
| **Workstation:** i5-13400f / 32GB ddr4 3200 / **NVIDIA RTX 4060 8GB GDDR6** | **GPU (CUDA)** | **0.0423 ms**| **45 ms** | Real-time |
| **Mobile Workstation:** r5-3550h / 32GB ddr4 2400 / **NVIDIA GTX 1650 4GB GDDR5** | **GPU (CUDA)** | **0.0990 ms**| **93 ms** | Real-time |
| **Mobile Node:** i7-8650u / 16GB ddr4 2400 (No GPU) | **CPU (AVX2/FMA)** | **4.4691 ms**| **276 ms** | Stable CPU fallback |
| **Mobile Node:** r7-4700u / 16GB ddr4 3200 (No GPU) | **CPU (AVX2/FMA)** | **4.2431 ms**| **238 ms** | Stable CPU fallback |
| **Mobile Node:** i5-2520M / 4GB ddr3 1333 (No GPU) | **CPU (AVX)** | **25.8865 ms** | **1467 ms** | Not stable in CPU fallback |
| **Apple M2, 8 GB (native macOS)** | **CPU (arm64, optimized)** | **0.0109 ms/item** (batch of 1,024) | **3.15 ms** (loopback HTTP) | Warm median; API only, not UI |

The team reports mixed precision on tested Ampere/Turing GPUs, retaining float32 where needed, a **2.4×** CPU inference gain in the tested native Linux setup over WSL2, and an export strategy that omits optimizer graphs (`include_optimizer=False`) to improve portability. These are configuration-specific observations, not guarantees.

### Apple M2 benchmark (macOS, CPU only)

Measured on **Apple M2, 8 GB RAM, macOS 27.3 (arm64)**, using the release weights for v0.4.1-alpha, the unmodified inference/API code at [`b43dfd8`](https://github.com/efrom-K/VetAI/tree/b43dfd866496638424c2df24e343412b9c67a8ea), Python 3.10.22, and `tensorflow-macos==2.11.0`. No Metal, Docker, or Rosetta.

| Workload | Measured runs | Median | p95 |
| --- | ---: | ---: | ---: |
| Model, batch of 1,024 synthetic vectors | 30 | 27.84 ms per batch | 30.23 ms per batch |
| Model, one synthetic vector | 100 | 16.28 ms | 19.47 ms |
| HTTP `POST /predict`, one case over loopback | 100 | 22.01 ms | 23.36 ms |

The benchmark uses fixed-seed synthetic model inputs and a synthetic API payload, with 5 warm-up runs for the batch and 10 for each single-case test. The loopback measurement includes preprocessing, inference, and JSON response; all 100 measured requests returned HTTP 200 and three hypotheses. Batch time is not interactive latency. These are warm sequential measurements, not cold-start, browser/SHAP, clinical accuracy, or a head-to-head comparison with CUDA results above.

#### Optimized Apple M2 path: paired A/B

The native arm64 API reuses one TensorFlow forward graph instead of calling Keras `model.predict()` for every dense request. Model weights, preprocessing, score rounding, and response format are unchanged. `VETAI_INFERENCE=auto` selects the graph on native Apple Silicon and keeps the original runner on other platforms. Set `VETAI_INFERENCE=legacy` to opt out.

| Workload | Runs per mode | Original: median / p95 | Optimized: median / p95 |
| --- | ---: | ---: | ---: |
| Model: batch of 1,024 | 30 | 28.96 / 39.21 ms | **11.13 / 13.53 ms** |
| Model: one vector | 100 | 20.18 / 38.70 ms | **0.71 / 1.13 ms** |
| Loopback HTTP POST /predict | 100 | 22.81 / 29.68 ms | **3.15 / 3.99 ms** |

Same Mac, runtime, release weights, and synthetic inputs; A/B order alternated after warm-up. Core scores matched exactly for both tested shapes, and all 42 API fixtures returned identical top-three labels, order, and rounded scores. Malformed input still returned HTTP 422. The hardware table shows batch-derived per-item time and loopback HTTP time, not UI latency. Cold startup, Streamlit/SHAP, GPU, and concurrent load were not measured.

**Reproduce on macOS arm64:** in a Python 3.10 virtual environment, install `tensorflow-macos==2.11.0 numpy==1.24.4 pandas==2.0.3 scikit-learn==1.3.2 joblib==1.3.2 fastapi==0.162.5 uvicorn==0.54.0`, then run `python benchmark_inference.py` from the repository root with the release weights in place. To start only the native API, use `python -m uvicorn api:app --host 127.0.0.1 --port 8000`. These commands are for authorized evaluation.

## System requirements

The following are the original planning targets, not guaranteed response times. Compare them with the hardware results above.

### Minimum requirements

| Component | Local Station (Client) | Server (Standard Server) |
| :--- | :--- | :--- |
| **CPU** | **Intel Core i3-10100** / **Ryzen 3 3100** | **Intel Core i5-11400** / **Ryzen 5 3600** |
| **RAM** | 16 GB DDR4 | 16 GB DDR4/DDR5 |
| **GPU** | Integrated (AVX2 support) | **NVIDIA RTX 3060**  |
| **VRAM** | — | 12 GB GDDR6 |
| **Latency** | ~200 - 300 ms | ~30 - 50 ms |

### Recommended requirements

| Component | Local Station (High-end) | Server (Enterprise) |
| :--- | :--- | :--- |
| **CPU** | **Intel Core i5-10400** / **Ryzen 5 5600H** | **Intel Core i7-12700** / **Ryzen 7 5800X** |
| **RAM** | **32 GB DDR4/DDR5** | **32 GB+ DDR5** |
| **GPU** | **NVIDIA GTX 1650** | **NVIDIA RTX 4070** / **RTX 3080** |
| **VRAM** | **4 GB GDDR5** | **12 GB+ GDDR6X** |
| **Latency** | ~30 - 45 ms | **< 10 ms** |

### Software
* **Windows:** 10/11 (64-bit) + **WSL2** (Windows Subsystem for Linux).
* **Linux:** Ubuntu 20.04 LTS / 22.04 LTS (recommended).
* **Drivers:** NVIDIA Game Ready / Studio Driver with **CUDA 11.8+** and **cuDNN** in the original environment notes; validate compatibility against the pinned container image and the host driver before enabling GPU access.
* **Architecture:** x86_64 (AVX2 supported).

## Team

**Academic affiliation:** Rosbiotech University. **Project status:** university startup.

| Contributor | Role and contribution |
| --- | --- |
| **Efim D. Romanchenko** | CTO, lead systems architect, full-stack engineer, and ML architect. Designed the system, implemented the v15_opt kernel and preprocessing pipeline, and built the UI/API architecture, integration, and deployment. |
| **Ilya A. Svechnikov** | CMO, DVM, and medical data scientist. Leads the veterinary work, builds and reviews the clinical knowledge base, curates datasets, and develops medical parsing methods grounded in veterinary literature and differential diagnosis. |

## Roadmap and contacts

- [ ] Refactor QA coverage
- [ ] Conduct system tests in a supervised clinical setup
- [ ] Add API integration tests
- [ ] Benchmark the API independently of core inference

The project is interested in partnerships with veterinary clinics for supervised pilot evaluation. **University supervision:** Rosbiotech team. For project or pilot inquiries, see the [maintainer profile](https://github.com/efrom-K). The current version remains an alpha, not a clinical deployment.

## License

The source is public for review. See the [project license](LICENSE) for permissions and restrictions. Both named rights holders and the existing terms remain unchanged.
