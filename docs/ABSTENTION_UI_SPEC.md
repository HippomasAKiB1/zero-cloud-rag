# Grounded Answering, Evidence Anchoring, and Abstention UI Specification

**Version:** 1.0  
**Status:** Pre-registered (§4.5.2, §4.5.3, §7.3.3)  
**Edge Verification Gate:** Gate 4 (Abstention Precision $\ge 85.0\%$, calibrated $\tau_{\text{refuse}}^* = 0.58$)

---

## 1. Overview and Design Principles

In resource-constrained edge environments ($4\text{ GB}$ VRAM, $15\text{ W}$ TDP), sub-$4\text{B}$ generative language models exhibit severe hallucination when evidence is absent, ambiguous, or structurally distorted. The Zero-Cloud RAG system implements an active safety protocol (Contribution C5) ensuring that answers provided to citizens, legal clerks, and administrative staff are strictly verifiable against offline local archives (BaFCo gazettes and Khatian land records).

The UI enforces three core principles:
1. **Zero Unanchored Extrapolation:** Every generated statement must be anchored to an explicit document identifier and verifiable span. Uncited statements are stripped prior to rendering.
2. **Deterministic Tri-State Safety:** Every response resolves deterministically to one of three pre-registered UI states: **Supported** (Green), **Partially Supported** (Amber), or **Unsupported / Abstained** (Red).
3. **Calibrated Refusal at $0.00\text{ MB}$ GPU Cost:** Verification is executed entirely on CPU host memory via a compact Indic cross-encoder NLI model (`OptionBCPUNLIVerifier`), preserving 100% of GPU VRAM for generator and embedder execution.

---

## 2. Formal Tri-State Taxonomy (§4.5.3)

| State | Badge / Color | Formal Definition | Operational UI Trigger | Client-Facing Rendering |
| :--- | :--- | :--- | :--- | :--- |
| **State 1: Supported** | `Green` (`#10B981`) | Every factual claim and relational assertion in the sentence is strictly entailed by cited evidence spans ($P_{\text{entail}} \ge 0.58$). | All generated sentences pass Option B verification with $P_{\text{entail}} \ge \tau_{\text{refuse}}^* = 0.58$; 0 uncited sentences. | Render answer text; render clickable emerald citation badges `[Doc ID]`; highlight verbatim source spans in document viewer. |
| **State 2: Partially Supported** | `Amber` (`#F59E0B`) | The primary assertion is entailed by the document, but minor peripheral claims or adjectives cannot be fully verified ($0.30 \le P_{\text{entail}} < 0.58$). | At least one claim has moderate entailment or unverified secondary claims are present, while core claim is substantiated. | Render answer text with amber warning banner: *"সতর্কতা: উত্তরটি আংশিক সমর্থিত। কিছু তথ্য নথির বাইরে থেকে নেওয়া হতে পারে।"*; visually highlight ungrounded phrases with dashed underline. |
| **State 3: Unsupported / Abstained** | `Red` (`#EF4444`) | The sentence introduces claims, figures, or entities not entailed by cited evidence ($P_{\text{entail}} < 0.30$), or the generator signaled evidence absence. | Either raw output contains `"তথ্য অপর্যাপ্ত"`, or $\min_k P_{\text{entail}}(c_k \mid S) < \tau_{\text{refuse}}^* = 0.58$ under strict refusal, or zero valid citations exist. | Completely suppress generated text; render neutral refusal dialog: *"তথ্য অপর্যাপ্ত (উত্তর প্রদানে বিরত থাকা হলো)"*; offer zero-VRAM BM25 manual keyword search. |

---

## 3. Client-Server Interaction Protocol

### 3.1 Decision Flow Architecture

```mermaid
flowchart TD
    Q["User Query (Bangla/English/Code-Mixed)"] --> R["P5 Scheduler: e5-base Hybrid Retrieval"]
    R --> S["Qwen2.5-1.5B Generator"]
    S --> C{"Does raw output contain 'তথ্য অপর্যাপ্ত'?"}
    C -- Yes --> S3["State 3: Render Refusal Banner (তথ্য অপর্যাপ্ত)"]
    C -- No --> CF["Citation-Forcing & Sentence Splitter"]
    CF --> V["Option B CPU NLI Verifier (MiniLMv2, 0.00 MB VRAM)"]
    V --> T{"Evaluate min P_entail >= tau* (0.58)"}
    T -- Strict Failure --> S3
    T -- Partial (0.30 <= P < 0.58) --> S2["State 2: Render Amber Partial Warning Banner"]
    T -- Complete Entailment (P >= 0.58) --> S1["State 1: Render Green Supported Answer + Badges"]
```

### 3.2 JSON API Response Schema

Responses served by the `/query` endpoint follow the pre-registered schema:

```json
{
  "query_id": "q_client_1048",
  "query": "ফরম 1918 এর সারণীতে 'পদের নাম' কলামটি কি অন্তর্ভুক্ত আছে?",
  "active_policy": "P5",
  "verification_state": "SUPPORTED",
  "badge": {
    "label": "Supported",
    "color": "#10B981",
    "icon": "shield-check",
    "message_bn": "নথির তথ্যের সাথে সম্পূর্ণ সামঞ্জস্যপূর্ণ"
  },
  "answer_text": "ফরম 1918 এর সারণীতে পদের নাম কলামটি অন্তর্ভুক্ত আছে।",
  "is_abstained": false,
  "abstention_reason": null,
  "citations": [
    {
      "doc_id": "1918",
      "page_number": 1,
      "span_text": "| পদের নাম | বেতন স্কেল | প্রয়োজনীয় শিক্ষাগত যোগ্যতা |",
      "entailment_prob": 0.9490,
      "bbox": [0.12, 0.34, 0.88, 0.42]
    }
  ],
  "metrics": {
    "tau_refuse": 0.58,
    "min_entailment_prob": 0.9490,
    "unsupported_claim_rate": 0.0,
    "time_to_first_token_ms": 940.0,
    "verification_latency_ms": 38.5,
    "total_latency_s": 1.42,
    "peak_vram_mb": 1820.0
  }
}
```

When State 3 (Abstention) is triggered:

```json
{
  "query_id": "q_client_1049",
  "query": "ফরম 1918 তে বিদেশ ভ্রমণের জন্য পাসপোর্ট ও ভিসা অনুমোদনের শর্তাবলী কী?",
  "active_policy": "P5",
  "verification_state": "UNSUPPORTED",
  "badge": {
    "label": "Unsupported / Abstained",
    "color": "#EF4444",
    "icon": "shield-x",
    "message_bn": "তথ্য নথিতে পাওয়া যায়নি (উত্তর প্রদানে বিরত থাকা হলো)"
  },
  "answer_text": "তথ্য অপর্যাপ্ত",
  "is_abstained": true,
  "abstention_reason": "Zero evidence spans in retrieved context support the query claims (min_entailment_prob: 0.0518 < 0.5800).",
  "citations": [],
  "metrics": {
    "tau_refuse": 0.58,
    "min_entailment_prob": 0.0518,
    "unsupported_claim_rate": 1.0,
    "time_to_first_token_ms": 110.0,
    "verification_latency_ms": 24.1,
    "total_latency_s": 0.45,
    "peak_vram_mb": 1780.0
  }
}
```

---

## 4. UI Visual Design & Component Specifications

### 4.1 State 1: Supported (Emerald Clean State)
- **Container Styling:** 1px border `#10B981`, background `#ECFDF5`.
- **Status Header:** Emerald pill badge `[✓ সমর্থিত / Grounded]` with icon `shield-check`.
- **Citation Badges:** Clickable rounded badges `#065F46` displaying `[ফরম ১৯১৮, পৃষ্ঠা ১]`.
- **Interaction:** Clicking citation badge scrolls document viewport to matching bounding box with `#34D399` transparent overlay.

### 4.2 State 2: Partially Supported (Amber Warning State)
- **Container Styling:** 1px border `#F59E0B`, background `#FFFBEB`.
- **Warning Banner:**
  > ⚠️ **সতর্কতা:** এই উত্তরটির মূল বক্তব্য নথিতে পাওয়া গেলেও কিছু আনুষঙ্গিক তথ্য নথির বাইরে থেকে নেওয়া হতে পারে। মূল নথির সাথে মিলিয়ে দেখার পরামর্শ দেওয়া হচ্ছে।
- **Text Formatting:** Entailed sentences appear normal; weakly supported phrases ($0.30 \le P < 0.58$) appear with amber dotted underline.

### 4.3 State 3: Unsupported / Abstained (Ruby Guard State)
- **Container Styling:** 1px border `#EF4444`, background `#FEF2F2`.
- **Refusal Header:**
  > 🛑 **তথ্য অপর্যাপ্ত (উত্তর প্রদানে বিরত থাকা হলো)**  
  > *অনুরোধকৃত তথ্যটি সংশ্লিষ্ট নথিতে অনুপস্থিত অথবা প্রমাণের সাথে অসঙ্গতিপূর্ণ। মিথ্যা তথ্য পরিহার করতে সিস্টেমটি এই উত্তর প্রদানে বিরত রয়েছে।*
- **Action Buttons:**
  - `[নথি পুনরায় পরীক্ষা করুন / View Raw Document]`
  - `[শব্দভিত্তিক অনুসন্ধান / BM25 Keyword Search]` (Zero-VRAM CPU fallback)

---

## 5. Performance and Latency Invariants

1. **Abstention Decision Latency:** Total verification overhead $\le 120\text{ ms}$ on 4 CPU threads (measured: $38.5\text{ ms/sentence}$).
2. **Immediate Banner Trigger:** If pre-generation retrieval score fails floor threshold, State 3 renders in $< 150\text{ ms}$ without activating GPU generator.
3. **Zero GPU Interruption:** CPU NLI runs concurrently without context-switching the GPU or invalidating active generator KV cache.
