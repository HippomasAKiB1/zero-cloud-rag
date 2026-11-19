# S2 Track-1 Synthetic Evaluation Queries

> [!WARNING]
> **Track 1 Queries are Synthetic Preliminary Ground Truth Only.**
> These queries were programmatically bootstrapped from BaFCo layout annotations and synthetic Khatian land records (seed 42). They contain zero human annotations and serve exclusively as an automated preflight instrument for parser comparison prior to C4 / Track 2 human annotation.

## Query Set Distribution
- **Total Queries:** 50
- **BaFCo Table-Dense (30 queries):** Specific column header and tabular cell verification across complex administrative forms.
- **BaFCo Text-Dense (10 queries):** Administrative document headings and form header extraction.
- **Synthetic Khatian (10 queries):** Ana-Ganda base-16 fractions (আনা, গণ্ডা, কড়া, ক্রান্তি), Dag numbers, and land classifications.

## Track Separation
- **Track 1 (Synthetic):** Stored in `synthetic.jsonl`. Used for automated A/B parser delta evaluation in Sprint 2.
- **Track 2 (Human Annotated):** Deferred to Sprint 6 / Contribution C4 annotators per `docs/S2_ANNOTATION_HANDOFF.md`.
