# TicketStats · Support analytics and incident diagnosis

**Which support tickets miss their deadlines, and what should an analyst check next?**

I built a dashboard to track delays, trained a model to classify incidents and tested a search assistant that points to troubleshooting notes. The three projects share a simulated support workflow.

[Explore the results](RESULTS.md) · [Read the findings](reports/analytics/findings.md) · [Run the projects](#quick-start)

![Support analytics dashboard showing service performance for simulated tickets](reports/analytics/dashboard.png)

Of **3,625 synthetic tickets**, the cleaning step removed **123** incomplete, invalid or duplicate records. The remaining **3,502** had a median resolution time of **51.15 hours**. Under the example service targets, **65.96%** missed their deadline.

**Next step.** Compare delays by product and ticket category to choose where to investigate first. The simulation includes a built-in difference between workflows, so a real staffing decision would need a separate trial.

## Projects

| Project | Deliverable | Core skills |
|---|---|---|
| **1. Support Operations Intelligence** | Ticket cleaning, SQL reporting, EDA dashboard, hypothesis test, A/B evaluation | Python, pandas, NumPy, SQLite SQL, CTE/window functions, statistics, visualization |
| **2. AI Incident Diagnostics** | Baseline vs ML classifier, novelty detector, clustering, PyTorch Transformer ticket router | supervised/unsupervised ML, scikit-learn, feature engineering, evaluation, deep learning, NLP, attention |
| **3. Knowledge-Grounded Support Assistant** | Retrieved source excerpts, embeddings, abstention, retrieval metrics, configurable LLM generation | NLP, RAG, TF-IDF/LSA, sentence embeddings (optional), prompt engineering, LLM integration |

[Detailed project guides](PROJECTS.md) · [Role alignment](ROLE_ALIGNMENT.md) · [Interview review](INTERVIEW_GUIDE.md) · [Linux/OpenShift runbook](deploy/runbook.md)

## System flow

```mermaid
flowchart LR
  A[Synthetic tickets] --> B[Clean and query]
  B --> C[Analytics and A/B results]
  D[Synthetic telemetry] --> E[ML diagnostics]
  E --> F[Human-reviewed triage]
  G[Original KB] --> H[Retrieve and rank]
  I[Support question] --> H
  H --> J[Source-grounded response]
  C --> K[FastAPI]
  F --> K
  J --> K
  K --> L[Container / Kubernetes lab]
```

## Quick start

Python 3.11 or 3.12 recommended. From this repository:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux; Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m supportlab.data
python -m supportlab.analytics
python -m supportlab.diagnostics
python -m supportlab.rag --evaluate
python -m unittest discover -s tests -v
```

All core projects run without a cloud API key or external dataset. Generated datasets and model files are ignored by Git; reproducible reports are included.

## Preview results

### 1 — Support operations

The analytics workflow produces SQL product and category breakdowns, moving averages, cleaned record counts, and a Welch two-sample t-test with confidence interval. See [findings](reports/analytics/findings.md).

### 2 — Incident diagnostics

![Held-out classification confusion matrix](reports/diagnostics/confusion_matrix.png)

The classifier is selected using training-only cross-validation. The unseen test split, class metrics, clustering and anomaly evaluation are recorded in [metrics.json](reports/diagnostics/metrics.json). A separate PyTorch Transformer experiment tests generalization to unseen synthetic text templates.

### 3 — Knowledge-grounded assistant

```bash
python -m supportlab.rag --question "My pod is OOMKilled and restarting; what should I inspect?"
python -m supportlab.rag --question "What is the best chocolate cake recipe?"
```

The default mode uses local TF-IDF/LSA retrieval and returns an evidence excerpt with a KB ID, or abstains. It is not a generative LLM. The optional semantic backend uses Sentence Transformers, and the optional generation adapter sends ranked evidence to an explicitly configured OpenAI-compatible model endpoint. Retrieval evaluation: [evaluation_hybrid.json](reports/rag/evaluation_hybrid.json).

### Experiment results

See [RESULTS.md](RESULTS.md) for measured values, interpretation, caveats and actual execution status.

## Deep learning and LLM experiments

Install PyTorch for the small trained Transformer and the optional pretrained embedding backend.

```bash
# Linux CPU wheel (choose the official installation instructions for your OS)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m supportlab.transformer
python -m pip install sentence-transformers
python -m supportlab.rag --evaluate --backend sentence-transformer
```

For a fully local generative experiment (first run downloads a public model):

```bash
python -m supportlab.rag --local-llm --question "What can cause OOMKilled?"
```

The included small SmolLM2 model actually echoed the prompt in testing. The validator rejected that response and returned a cited knowledge excerpt; see RESULTS.md. A stronger approved model is needed for useful generative quality.

The semantic backend downloads the public `sentence-transformers/all-MiniLM-L6-v2` model on first use; internet access is needed then.

For optional **generative RAG** with a compatible local endpoint, e.g. a separately installed Ollama server serving an appropriate model:

```bash
export SUPPORTLAB_LLM_ENDPOINT=http://localhost:11434/v1
export SUPPORTLAB_LLM_MODEL=YOUR_INSTALLED_MODEL
python -m supportlab.rag --llm --question "How should I investigate ImagePullBackOff?"
```

Use only an endpoint you trust. The question and synthetic source excerpts are sent to that endpoint; never send real customer logs, credentials or personal data. A configurable system prompt requires source citations. Citation allow-listing is not proof that generated claims are true. Invalid model citations or endpoint errors trigger extractive fallback. The interface has no autonomous command execution.

## Serve the projects

```bash
python -m uvicorn supportlab.api:app --host 127.0.0.1 --port 8080
```

Open [localhost:8080/docs](http://localhost:8080/docs) for the interactive API. Endpoints: GET /health, GET /analytics, POST /diagnose, POST /ask.

```bash
curl -X POST http://localhost:8080/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Registry pull denied and ImagePullBackOff"}'
```

To test the service with telemetry, see [PROJECTS.md](PROJECTS.md). A Red Hat UBI-based Containerfile and example Kubernetes/OpenShift manifests are provided in [deploy/](deploy/). Container and cluster deployment have not been run in a live cluster.

## Repository layout

```
supportlab/       data generator, analytics, models, RAG and API
knowledge/        original troubleshooting articles and small evaluation set
examples/         sample synthetic CSV and API requests/results
sql/              reusable analytics queries
reports/          recorded metrics, charts, and evaluation outputs
notebooks/        guided experiments for interactive exploration
deploy/           Kubernetes/OpenShift manifests and Linux runbook
tests/            unit and API regression tests
.github/workflows CI configuration
```

## Responsible use

- Synthetic outcomes are not production service improvements.
- Telemetry scores suggest a possible cause, not a root-cause determination. Human review is required before remediation.
- Knowledge excerpts are illustrative, not official vendor documentation; confirm diagnostics against current product documentation.
- No live customer data or private employer data should be committed. Use a local environment for secrets.
- The project is a prototype and not a production-ready support service.

See [CONTRIBUTING.md](CONTRIBUTING.md) for suggested improvements and reproducibility expectations.
