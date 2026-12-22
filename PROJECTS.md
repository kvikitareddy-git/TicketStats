# Project guides

## Project 1 — Support Operations Intelligence

**Problem:** Support teams need to identify repeated cases, SLA bottlenecks and evaluate whether AI assistance helps resolve cases faster.

**Data:** 3,600 underlying synthetic cases, 25 duplicate records, deliberately missing fields and invalid duration values. Each case has a category, product, priority, opened date, illustrative SLA target, workflow and resolution time. Treatment assignment and its deliberately injected effect come from a pseudo-random generator.

**Implementation:** `supportlab/data.py` → `supportlab/analytics.py` → `sql/support_metrics.sql` → `reports/analytics/`.

1. Parse date/duration fields; drop repeated IDs and invalid/missing required fields.
2. Calculate median time and SLA breach indicators. Query per-product counts and breach rate, category mix and a four-week rolling volume average using SQL CTEs and window functions.
3. Generate charts of support trends, SLA breaches and A/B mean resolution time.
4. Compare randomized control and assisted cases using Welch's t-test (unequal variance), alpha 0.05 and a 95% confidence interval. Inspect group-by-priority composition before interpreting.
5. Recommend a real pilot with pre-registered outcomes, customer quality metrics, and checks for confounding and missingness.

**Run:** `python -m supportlab.data && python -m supportlab.analytics`.

**Limitations:** Simulated intervention, independent-ticket assumption, deliberately simplified SLA policy. Dropping nonrandom missing values could bias analysis in real datasets; compare retained records to all ingested records and perform sensitivity analysis.

## Project 2 — AI Incident Diagnostics

**Problem:** A CEE-like support workflow can prioritize read-only troubleshooting checks by classifying telemetry patterns and surfacing unusual observations.

**Features:** CPU, memory and disk utilization; DNS latency; packet loss; image pull and automation error counts; restarts; request latency. Labels: disk pressure, memory pressure, network/DNS, image pull, automation failure and healthy. Labels, ticket text and IDs are not telemetry predictors.

**Implementation:** `supportlab/diagnostics.py` and `supportlab/transformer.py`.

- **Supervised:** Stratified train/test split, training-only median imputation and scaling, baseline DummyClassifier, logistic regression and random forest. Four-fold training CV selects the model by macro F1 before testing it.
- **Unsupervised:** K-means clusters standardized training telemetry. Report held-out silhouette and adjusted Rand index (against known synthetic labels only). Isolation Forest trains on known healthy training records, then scores held-out incidents; ROC-AUC and average precision evaluate the detector.
- **NLP/deep learning:** A small PyTorch Transformer encoder learns token/position embeddings, multi-head self-attention, pooled representation and category logits. Its training vocabulary is never fitted on held-out issue phrases. Report actual held-out accuracy/F1, even when weak. This toy model is not pretrained, and its dataset is tiny.
- **Support workflow:** The API returns suggested cause, model probability, anomaly score and safe evidence-gathering instructions. Probability is uncalibrated; low-confidence predictions need human review.

**Run:** `python -m supportlab.diagnostics`; optional PyTorch: `python -m supportlab.transformer`.

**Example request:** POST `/diagnose` with JSON:

```json
{
  "cpu_pct": 45,
  "memory_pct": 94,
  "disk_pct": 36,
  "dns_latency_ms": 24,
  "packet_loss_pct": 0.3,
  "image_pull_errors": 0,
  "automation_errors": 0,
  "restart_count": 7,
  "request_latency_ms": 220
}
```

**Limitations:** Synthetic classes are separable by design; real-world performance would require anonymized authorized telemetry, time/group splits, class drift checks, out-of-domain evaluation, calibration and engineer feedback.

## Project 3 — Knowledge-Grounded Support Assistant

**Problem:** Support engineers need to locate relevant troubleshooting steps without making unsupported claims or automatically running risky commands.

**Knowledge:** 10 independently authored short articles on Linux, Kubernetes, OpenShift, Ansible and escalation. They describe illustrative read-only investigations and safety boundaries.

**Implementation:** `supportlab/rag.py`.

1. Convert knowledge articles into lexical vectors and dense LSA embeddings; for an optional comparison, encode them with a pretrained sentence transformer.
2. Rank documents by similarity; retain the three best above the backend threshold.
3. Abstain when retrieval evidence is insufficient; otherwise return a cited source excerpt or send excerpts to an explicitly configured LLM.
4. In LLM mode, pass a prompt requiring evidence and bracketed source citations. Check cited IDs against retrieved sources; on invalid citations, prompt echoes or endpoint failure, return an extractive response.
5. Evaluate 12 answerable questions and 3 intentionally unrelated ones using top-1 accuracy, recall@3, mean reciprocal rank (MRR), and out-of-domain abstention rate.

**Run:** `python -m supportlab.rag --evaluate` or `python -m supportlab.rag --question "How do I troubleshoot DNS lookup timeouts?"`.

**Limitations:** The tiny curated benchmark shares domain vocabulary with the KB; it is a smoke test, not an independent production benchmark. Similarity thresholds are heuristic. Citation validation does not establish factual entailment. Add adversarial, paraphrased, cross-product and expert-annotated questions; evaluate retrieval and generation separately. The optional local instruction-tuned model was run and rejected after echoing the prompt; see RESULTS.md. The API uses local retrieval by default and never automatically calls an external LLM.
