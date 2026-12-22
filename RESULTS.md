# Recorded results and validation

Run date: December 21, 2026. Random seed 42. The values below are measured outputs of this prototype using wholly synthetic data and a tiny curated knowledge benchmark.

## Analytics and statistics

| Measure | Result |
|---|---:|
| Raw records | 3,625 |
| Retained after cleaning | 3,502 |
| Removed rows | 123 |
| Median resolution duration | 51.15 h |
| SLA breach rate (illustrative SLAs) | 65.96% |
| Control mean (n=1,764) | 53.33 h |
| Assisted mean (n=1,738) | 48.76 h |
| Assisted − control difference | −4.58 h |
| 95% confidence interval | −5.59 to −3.56 h |
| Welch two-sided p-value | 1.44 × 10⁻¹⁸ |

A synthetic treatment effect was embedded in the generator. The experiment validates analysis and reporting, not real-world AI impact.

## Supervised and unsupervised ML

| Model or measure | Result |
|---|---:|
| Dummy training CV macro F1 | 0.063 |
| Logistic regression training CV macro F1 | 0.971 |
| Random forest training CV macro F1 | 0.962 |
| Selected logistic regression held-out accuracy (900 rows) | 98.22% |
| Selected model held-out macro F1 | 0.985 |
| K-means held-out silhouette | 0.295 |
| K-means adjusted Rand index vs synthetic labels | 0.918 |
| Isolation Forest novelty detection ROC-AUC | 0.969 |
| Isolation Forest average precision | 0.990 |
| Tiny PyTorch Transformer held-out accuracy (36 examples) | 61.11% |
| Tiny PyTorch Transformer held-out macro F1 | 0.519 |

The high telemetry scores reflect simulated, distinguishable classes. The text model's much lower holdout score exposes limited generalization to unseen phrases: its training loss dropped from 1.774 to 0.002 but this does not mean real-world readiness. Collect more varied, authorized data and evaluate temporal/customer splits before any operational use.

## Knowledge retrieval experiment

A 15-question smoke benchmark (12 answerable, 3 unrelated questions).

| Metric | TF-IDF + LSA | Pretrained sentence transformer |
|---|---:|---:|
| Top-1 accuracy | 100% | 83.33% |
| Recall@3 | 100% | 91.67% |
| Mean reciprocal rank | 1.000 | 0.875 |
| Out-of-domain abstention rate | 100% | 100% |

The lexical baseline wins on this small vocabulary-overlapping set. The optional all-MiniLM-L6-v2 semantic backend missed a pull-secret question and ranked probe troubleshooting above memory-pressure troubleshooting for an OOM query. Do not tune thresholds on this benchmark and then call the result independent test performance. Create a separate development set and independent, expert-labeled evaluation.

### Local LLM experiment

Actual CPU inference was performed using `HuggingFaceTB/SmolLM2-135M-Instruct`. The generated OOMKilled answer echoed the prompt; a citation check alone initially accepted it. Added a prompt-echo check and reran the real model. The output correctly fell back to an exact cited source excerpt ([recorded fallback](reports/rag/local_llm_fallback.json)).

This is an integration and failure-handling demonstration, NOT evidence of generative answer quality. The OpenAI-compatible adapter was tested using a mocked HTTP response; no external API credential or live hosted LLM call was used. For future work, compare a stronger approved model on a separate generation benchmark with evidence-entailment and expert review.

## Validation status

| Check | Status |
|---|---|
| Synthetic generator and analytics pipeline | Ran successfully |
| Supervised training, clustering and anomaly detection | Ran successfully |
| PyTorch Transformer training | Ran successfully on CPU |
| Default and pretrained retrieval benchmarks | Ran successfully |
| Real local LLM inference and prompt-echo fallback | Ran successfully; raw generation rejected |
| Unit and API regression suite | 8 tests passed |
| Notebook JSON and deployment YAML | Parsed successfully |
| Image plots | Visually inspected |
| Container build / actual Kubernetes/OpenShift cluster | Not run — runtime/cluster unavailable |
| Hosted external LLM integration | Mocked unit test only |
| GitHub Actions | Workflow prepared; not run on GitHub |

Recorded report files are under `reports/`. The source is deterministic under the documented versions, though model or floating-point differences can occur on other platforms.
