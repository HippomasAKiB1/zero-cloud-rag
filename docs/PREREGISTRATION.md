# Pre-Registration Declaration & Protocol Freeze

**Target Venue:** ACM Transactions on Asian and Low-Resource Language Information Processing (TALLIP)  
**Pre-Registration Tag:** `v3.1-prereg-frozen`  
**Protocol Revision:** Version 3.1  
**Freeze Date:** 2026-11-18  

---

## 1. Cryptographic Document Lock
The canonical pre-registration PRD specification for Zero-Cloud RAG is permanently locked at `docs/prereg_v3.1.md`. Its cryptographic SHA-256 integrity digest is recorded below:

```
Target File: docs/prereg_v3.1.md
SHA-256:     54493be3bbb0dea9f23794b8ced12c29aed4c289b0809a939533ca4dd3e6db33
```

Any modification to `docs/prereg_v3.1.md` after the registration date breaks this cryptographic digest and constitutes a protocol violation unless formally declared via the amendment procedure.

---

## 2. Pre-Registration Discipline & Hypothesis Integrity
To eliminate p-hacking, selective reporting, and post-hoc metric drift:
1. **Hypothesis Boundary:** All directional hypotheses (including the hybrid hypothesis §3.5 comparing Policy P2 vs. P3 across tabular and text-dense document structures) are frozen prior to test-set contact.
2. **Acceptance Thresholds:** The decision boundaries for parser evaluation ($\Delta \text{QA}_{\text{Exact Match}} \ge +3.0$, $\Delta \text{TEDS} \ge +0.15$) and abstention precision ($\ge 85.0\%$) cannot be revised post-hoc.
3. **Hardware Grounding:** Measurements marked `[ESTIMATED]` or `[CLAIMED]` in the PRD are replaced solely through empirical outputs from the S0 physical calibration harness on the target NVIDIA GeForce GTX 1650 laptop.

---

## 3. Protocol Amendment Rule
If an unrecoverable hardware fault, third-party upstream repository deprecation, or empirical anomaly necessitates modifying any pre-registered metric, decision threshold, or test split:
1. A formal entry must be recorded in `docs/PREREG_AMENDMENTS.md` detailing the exact section changed, the empirical rationale, and the date.
2. The repository must be tagged with an incremented revision identifier (e.g., `v3.2-prereg-revised`).
3. Both the original frozen tag (`v3.1-prereg-frozen`) and the revised tag must be reported transparently in the final submitted manuscript.
