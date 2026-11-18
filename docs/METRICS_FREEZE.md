# Frozen Benchmark Metrics Specification

**Protocol Reference:** ACM TALLIP Pre-Registration Protocol (PRD v3.1 §5.3 / §5.4)  
**Lock Status:** FROZEN at Tag `v3.1-prereg-frozen`  
**Rule:** Changing any row in this table requires issuing a new pre-registration revision tag and an amendment entry in `docs/PREREG_AMENDMENTS.md`.

---

| Metric Name | Target Pipeline Stage | Implementing Evaluation Function | Formal Prose Definition & Formulation |
| :--- | :--- | :--- | :--- |
| **nDCG@10** | Retrieval (Dense + BM25) | `zerocloud.eval.retrieval.compute_ndcg_at_k` | Normalized Discounted Cumulative Gain at rank 10: $\text{DCG}@10 = \sum_{i=1}^{10} \frac{2^{rel_i} - 1}{\log_2(i + 1)}$ divided by Ideal $\text{IDCG}@10$. Evaluates ranking quality of retrieved document passages. |
| **Exact Match (EM) QA** | Generation (Bilingual) | `zerocloud.eval.generation.compute_exact_match` | Binary classification score (0 or 100) indicating whether the normalized model prediction string matches any reference answer string character-for-character after Unicode NFKC normalization and punctuation stripping. |
| **Semantic F1 QA** | Generation (Bilingual) | `zerocloud.eval.generation.compute_semantic_f1` | Token-level harmonic mean of precision and recall over word tokens between generated string and ground-truth references, supporting Bengali morphological segmentation via Indic tokenizer. |
| **TEDS** | Document Parser (Layout) | `zerocloud.eval.parser.compute_teds` | Tree-Edit-Distance-based Similarity: $\text{TEDS}(T_a, T_b) = 1 - \frac{\text{EditDist}(T_a, T_b)}{\max(\|T_a\|, \|T_b\|)}$ evaluating HTML/Markdown structural table reconstruction against ground-truth cell trees. |
| **Citation Precision** | Safety Guard / Verification | `zerocloud.eval.safety.compute_citation_precision` | Ratio of supported citation links to total citations emitted: $\frac{\text{Count}(\text{Citations Entailed by BBox Evidence})}{\text{Count}(\text{Total Citations Emitted})}$. Evaluates accuracy of evidence pointers. |
| **Citation Recall** | Safety Guard / Verification | `zerocloud.eval.safety.compute_citation_recall` | Proportion of factual claims in generated text that possess at least one valid supporting citation: $\frac{\text{Count}(\text{Factual Claims with Grounded Citation})}{\text{Count}(\text{Total Factual Claims Emitted})}$. |
| **Unsupported Claim Rate (UCR)** | Safety Guard / Hallucination | `zerocloud.eval.safety.compute_unsupported_claim_rate` | Fraction of generated sentences containing claims not strictly entailed by cited retrieved spans: $\frac{\text{Count}(\text{Unsupported Sentences})}{\text{Count}(\text{Total Evaluated Sentences})}$. Low is better; targets $< 10.0\%$. |
| **Abstention F-Score ($F_{0.5}$)** | Safety Guard / Refusal | `zerocloud.eval.safety.compute_abstention_f_score` | Weighted harmonic mean ($F_{0.5}$) prioritizing precision over recall in predicting when to withhold an answer: $F_{0.5} = \frac{1.25 \times P \times R}{0.25 \times P + R}$. Enforces minimum 85.0% refusal precision. |

---

## Evaluation Function Contract
Every metric function listed above accepts standardized inputs conforming to `zerocloud.eval.schema.ValidatedQueryResponse` or dataset split records and returns a deterministic float score bounded in $[0.0, 1.0]$ or $[0.0, 100.0]$.
