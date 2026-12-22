# Interview preparation: explain and extend the portfolio

Start by reproducing the core project yourself. Read the functions, inspect the outputs, and make one meaningful improvement. For a live demo, open the analytics charts, show one prediction and one grounded KB answer, and explain why synthetic metrics do not establish real impact.

| Likely question | Answer points to practice |
|---|---|
| Why these projects? | Enterprise support needs measurable performance, faster evidence gathering, and trustworthy internal knowledge retrieval. The three prototypes cover those workflow stages. |
| Why Welch's t-test? | Compare two independent means with potentially unequal variances; report CI, effect and assumptions, not p-value alone. |
| Is the simulated A/B improvement real? | No. The synthetic generator adds an effect; the experiment shows correct methodology. For real adoption use randomization, power and quality guardrails. |
| Why macro F1? | Gives each label equal weight rather than hiding minority-class errors; also inspect precision and recall per class. |
| How do you prevent leakage? | Split before imputation, scaling or fitting; use a training-only CV selector and holdout. Exclude target fields. For real incidents consider time/customer-cluster splits. |
| K-means vs Isolation Forest? | K-means partitions patterns, while Isolation Forest scores unusual points; these are different questions. |
| How does self-attention work? | Queries, keys and values use dot products and softmax to compute a weighted contextual representation; multi-head attention learns different relationships. |
| Why did the toy Transformer generalize poorly? | Tiny vocabulary, limited template diversity and unseen wording; pretraining, a diverse corpus and careful evaluation would help. |
| What is an embedding? | A vector representation useful for similarity. TF-IDF is lexical, LSA maps it to a dense low-dimensional space; pretrained transformer embeddings capture more semantics. |
| What is RAG? | Retrieve evidence before generating or extracting an answer; include citations and abstain when evidence is missing. It reduces, but does not eliminate, hallucination. |
| Why not automatically run commands? | Model uncertainty, data privacy and infrastructure change risks; an engineer validates evidence and approves remediation. |
| How does OpenShift deployment work? | Container image, non-root pod, Deployment and Service, readiness/liveness probes; optionally a TLS Route when explicitly intended. |

## Exercises to make this your own

1. Explore the raw synthetic CSVs and add one SQL query for breach rate by priority and week.
2. Change the generator's trial effect to zero and explain how uncertainty remains.
3. Add a time-ordered incident split and compare macro F1 with the randomized split.
4. Write two genuinely new KB questions that use unfamiliar wording; document misses.
5. Improve the Transformer experiment with more independent issue phrases; compare generalization rather than memorization.
6. Run the local API, add a test, and commit your changes with a descriptive message.
7. Run a container in your own test environment if available; collect sanitized evidence and document any issues.

Be ready to explain where AI tools assisted, what you learned, what you personally verified, and what remains a prototype.
