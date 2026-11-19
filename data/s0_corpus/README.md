# S0 Calibration Corpus: Bangladeshi Government Forms & Gazettes (BaFCo) Sample

## 1. Provenance and Overview
- **Corpus Name:** BaFCo (Bangladeshi Government Forms and Gazettes Corpus, PRD v3.1 §5.1)
- **Hugging Face Hub:** [`Mausul/bafco`](https://huggingface.co/datasets/Mausul/bafco) (2024)
- **Domain:** Bangladeshi government forms, official gazettes, administrative notices, and circulars across ministries (e.g., agriculture, revenue, education, land registration).
- **Scale:** 200 multi-page government forms, 316 total pages, 16,000+ annotated structural entities.
- **License:** CC BY-NC-SA 4.0 (Non-Commercial, Share-Alike with Attribution).
- **Target File:** `data/s0_corpus/s0_test_10pp.pdf` (10-page slice featuring dense multi-column tables, seal stamps, complex Bengali conjuncts, and administrative header metadata).

## 2. Important Notice on `s0_test_10pp.pdf`
The file `s0_test_10pp.pdf` is **NOT** a standalone monolithic file in the upstream `Mausul/bafco` repository. In the original dataset, documents are stored as individual forms and images.

To prepare the calibration artifact:
1. **Option A (From BaFCo Shard):** Select one representative multi-page BaFCo government document (or stitch the first 10 pages from the BaFCo form collection) and save it as `data/s0_corpus/s0_test_10pp.pdf`.
2. **Option B (Synthetic Fallback):** If offline or before downloading BaFCo shards, run the bundled zero-dependency generator (`scripts/make_synthetic_pdf.py`).

## 3. Acquisition via Standoff Hydration Script
Per PRD v3.1 §5.1, BaFCo is managed under a Standoff Redistribution Protocol. To download the dataset shards via Hugging Face Hub:

```powershell
# Install huggingface_hub if needed
pip install huggingface_hub

# Download BaFCo repository metadata and document shards
huggingface-cli download Mausul/bafco --repo-type dataset --local-dir data/s0_corpus/bafco_raw --local-dir-use-symlinks False
```

## 4. Offline Fallback (Zero Network Dependency)
If network access is unavailable or BaFCo shards are not yet staged, generate the synthetic 10-page government form document:

```powershell
python scripts/make_synthetic_pdf.py --output data/s0_corpus/s0_test_10pp.pdf --pages 10
```

This generates a valid, standard-compliant 10-page document matching the layout, page dimension, and administrative table fields required by the S0 parser scenario.

For S1 scheduler benchmarking (mixed table vs prose pages):
```powershell
python scripts/make_s1_corpus.py
```
This generates `s0_mixed_page1.pdf` (table grid) and `s0_mixed_page2.pdf` (pure prose circular).

