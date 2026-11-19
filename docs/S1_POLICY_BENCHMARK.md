# Sprint 1 Policy Benchmark Summary: Scheduler Traces & The Peak-VRAM Pareto

- **Document:** S1 Policy Benchmark Architectural Analysis
- **Benchmark Run:** `results/s1/policy_benchmark.json` (12-page mixed corpus)
- **Target Hardware:** NVIDIA GeForce GTX 1650 4 GB Mobile (TU117), Windows 11 Build 26200

---

## 1. What the S1 Benchmark Actually Measured

The S1 policy benchmark evaluates the **scheduler control-plane logic** across all six residency policies (P0 through P5). Specifically, it executed:
1. Complete orchestration loops across 12 document pages and 2 user queries.
2. Realistic state transitions (`COLD -> HOT_VRAM`, `HOT_VRAM -> WARM_RAM`, `WARM_RAM -> HOT_VRAM`) governed by a calibrated hardware cost model parameterized with physical S0 latencies ($1.45\text{ s}$ cold disk read, $0.85\text{ s}$ host RAM-to-VRAM PCIe transfer for Florence-2; $1.24\text{ s}$ cold, $0.80\text{ s}$ warm for Qwen2.5).
3. The deterministic, CPU-only layout gating pre-classifier ($3.9\text{ ms}$/page) on the 12-page corpus.
4. Dynamic VRAM headroom checks and automatic downgrade dispatch logic.

**What it did NOT measure:** The S1 benchmark did not execute full forward-pass deep learning inference (which takes $\approx 17.6\text{ s}$ per page for Florence-2-large). The recorded wall times isolate scheduler overhead, transition latencies, and routing decisions, establishing structural differentiation between policies before running compute-heavy workloads in S2.

---

## 2. Policy Differentiation Results

| Policy | Residency Architecture | Swaps | Total Swap Time | Ingest Wall Time | Ingest Throughput | Peak VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **P0** | Pure CPU (Tesseract + llama.cpp) | 0 | 0.000s | 0.19s | 3,801.2 ppm | 346.61 MB |
| **P1** | Static Partial GPU Offload (16 layers) | 1 | 1.240s | 0.19s | 3,797.0 ppm | 2,089.00 MB |
| **P2** | Per-Request Exclusive Swapping | 14 | 13.326s | 11.48s | 62.7 ppm | 347.11 MB |
| **P3** | Phase-Amortized Batched Swapping | 2 | 2.725s | 1.65s | 437.7 ppm | 2,089.00 MB |
| **P4** | Co-Residency w/ Headroom Guard (Downgraded to P2) | 14 | 13.303s | 11.44s | 62.9 ppm | 346.61 MB |
| **P5** | CPU-Only Adaptive Gating (75% CPU routing) | 2 | 2.724s | 1.83s | 394.2 ppm | 2,089.00 MB |

---

## 3. The Peak-VRAM Pareto Frontier

A central systems insight revealed by the S1 benchmark is the **Peak-VRAM vs. Latency Pareto Frontier**:

```
Peak VRAM (MB)
  ^
  |  [P3 / P5] (2,089 MB resident)
  |   - Highest transient VRAM
  |   - Lowest swap latency (2.72s)
  |   - Minimum PCIe bus thrashing
  |
  |
  |
  |  [P2] (347 MB idle baseline)
  |   - Lowest transient VRAM
  |   - Highest swap latency (13.33s)
  |   - Continuous PCIe bus thrashing
  +----------------------------------------------------> Swap Overhead (Latency)
```

### Analysis of the Tradeoff
1. **Policy P2 (Per-Request Swapping):**
   - **Peak VRAM:** $347.11\text{ MB}$ (essentially identical to the Windows DWM idle baseline of $346.61\text{ MB}$).
   - **Mechanism:** Because the model is immediately evicted back to host RAM upon completion of every single page or query request, GPU device memory remains unallocated between requests.
   - **Cost:** Incurs massive latency penalties ($13.33\text{ s}$ swap time across 12 pages + 2 queries) due to repeated PCIe streaming.
2. **Policy P3 (Batched Swapping) & Policy P5 (Adaptive Gating):**
   - **Peak VRAM:** $2,089.00\text{ MB}$.
   - **Mechanism:** Retains the parser in `HOT_VRAM` across all pages in the ingestion phase, eliminating intermediate evictions.
   - **Benefit:** Reduces total swap time to $2.72\text{ s}$ ($4.89\times$ reduction in swap latency).
   - **Cost:** Leaves only $\approx 2,007\text{ MB}$ of free headroom on a 4,096 MB card during ingestion.

### Systems Significance for 4 GB Edge Deployments
On a 4 GB device, this Pareto frontier is critical. Holding models resident in VRAM maximizes throughput (amortizing load latency), but severely restricts the memory budget available for concurrent operations (such as query generation KV caches, display compositing, or multi-modal embeddings). This physical tension underpins Contribution C1 (the accuracy-latency-memory Pareto frontier) in the paper.

---

## 4. Empirical Caveats & Transition to Sprint 2

The VRAM numbers reported in S1 must be qualified with scientific rigor:
- **Mock vs. Real Allocations:** The $2,089\text{ MB}$ peak reported in the S1 benchmark reflects simulated model allocation heights. 
- **Physical Peaks in S0:** During Sprint 0 calibration with real model execution, Florence-2-large exhibited a physical forward-pass peak of **$2,355.71\text{ MB}$**, while Qwen2.5-1.5B (2048 ctx) peaked at **$1,742.39\text{ MB}$**.
- **Sprint 2 Mandate:** Sprint 2 re-measures the complete pipeline using real Florence-2-large forward passes and real Qwen2.5-1.5B text generation on genuine civic documents (BaFCo and KhatianDoc), capturing physical compute, real VRAM peaks, and end-to-end throughput.
