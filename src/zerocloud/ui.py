"""Gradio Web Interface for the Zero-Cloud Multimodal Document QA System.

Implements the edge user interface per docs/ABSTENTION_UI_SPEC.md:
  - Document Ingestion: PDF/Image uploader with P5 adaptive routing.
  - Question Answering: Bengali and English queries with top-k slider and policy selection.
  - Tri-State Safety Display:
      * Supported: Green banner (#10B981), [✓ সমর্থিত / Grounded], citation pills.
      * Partially Supported: Amber banner (#F59E0B), warning message.
      * Unsupported / Abstained: Red refusal dialog (#EF4444), "তথ্য অপর্যাপ্ত (উত্তর প্রদানে বিরত থাকা হলো)".
  - Real-Time Hardware Telemetry: GTX 1650 VRAM, TTFT, and Option B verifier isolation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from zerocloud.pipeline import ZeroCloudPipeline

logger = logging.getLogger("zerocloud.ui")


def format_tri_state_banner(state: str, message_bn: str) -> str:
    """Renders HTML banner conforming to docs/ABSTENTION_UI_SPEC.md."""
    if state == "SUPPORTED":
        return f"""
<div style="background-color: #ECFDF5; border: 2px solid #10B981; border-radius: 8px; padding: 14px 18px; margin-bottom: 12px;">
    <h3 style="color: #065F46; margin: 0 0 6px 0; font-size: 16px;">[✓ সমর্থিত / Grounded]</h3>
    <p style="color: #047857; margin: 0; font-size: 14px; font-weight: 500;">{message_bn}</p>
</div>
"""
    elif state == "PARTIALLY_SUPPORTED":
        return f"""
<div style="background-color: #FFFBEB; border: 2px solid #F59E0B; border-radius: 8px; padding: 14px 18px; margin-bottom: 12px;">
    <h3 style="color: #92400E; margin: 0 0 6px 0; font-size: 16px;">[⚠ আংশিক সমর্থিত / Partially Supported]</h3>
    <p style="color: #B45309; margin: 0; font-size: 14px; font-weight: 500;">{message_bn}</p>
</div>
"""
    else:  # UNSUPPORTED / ABSTAINED
        return f"""
<div style="background-color: #FEF2F2; border: 2px solid #EF4444; border-radius: 8px; padding: 14px 18px; margin-bottom: 12px;">
    <h3 style="color: #991B1B; margin: 0 0 6px 0; font-size: 16px;">[✕ তথ্য অপর্যাপ্ত / Abstained]</h3>
    <p style="color: #B91C1C; margin: 0; font-size: 14px; font-weight: 500;">{message_bn}</p>
</div>
"""


def format_citations_markdown(citations: List[Dict[str, Any]]) -> str:
    """Formats grounded citations with entailment probabilities."""
    if not citations:
        return "*কোনো প্রাসঙ্গিক উদ্ধৃতি পাওয়া যায়নি।*"

    lines = ["### উদ্ধৃত নথির তথ্যসূত্র (Grounded Citations):"]
    for c in citations:
        cid = c.get("doc_id", "Unknown")
        prob = c.get("entailment_prob", 0.0)
        span = c.get("span_preview", "")
        lines.append(f"- **`[{cid}]`** (সমর্থন মাত্রা: `{prob:.2%}`)")
        if span:
            lines.append(f"  > *\"{span.strip()}\"*")
    return "\n".join(lines)


def format_hardware_markdown(status_dict: Dict[str, Any]) -> str:
    """Formats live GPU and scheduler hardware telemetry."""
    gpu = status_dict.get("gpu", {})
    return f"""
**Edge Hardware Status (NVIDIA GeForce GTX 1650 4 GB):**
- **GPU Device:** `{gpu.get('device_name', 'None')}`
- **VRAM Footprint:** `{gpu.get('used_vram_mb', 0.0)} MB` / `{gpu.get('total_vram_mb', 0.0)} MB` ({gpu.get('utilization_pct', 0.0)}%)
- **Option B Verifier:** `0.00 MB GPU VRAM` (Host CPU Isolated MiniLMv2)
- **Active Policy:** `{status_dict.get('active_policy', 'P5')}`
- **Indexed Document Count:** `{status_dict.get('indexed_documents_count', 0)}`
"""


def create_ui(pipeline: Optional[ZeroCloudPipeline] = None) -> gr.Blocks:
    """Builds the Gradio user interface."""
    pipe = pipeline or ZeroCloudPipeline()

    with gr.Blocks(title="Zero-Cloud RAG (GTX 1650 4 GB)") as demo:
        gr.Markdown(
            """
            # Zero-Cloud RAG: Multimodal Document QA on 4 GB Edge Devices
            **Autonomous Offline RAG with Florence-2, Qwen2.5-1.5B, and CPU NLI Safety Verification**
            *Target: NVIDIA GeForce GTX 1650 (4 GB VRAM, 15W TDP) — Zero Cloud Dependency*
            """
        )

        with gr.Tabs():
            # Tab 1: QA & Verification
            with gr.TabItem("নথি ভিত্তিক প্রশ্নোত্তর (Document QA)"):
                with gr.Row():
                    with gr.Column(scale=5):
                        query_input = gr.Textbox(
                            label="আপনার প্রশ্ন (Question in Bangla or English)",
                            placeholder="উদাহরণ: ফরম ১৯১৮ এর সারণীতে 'পদের নাম' কলামটি কি অন্তর্ভুক্ত আছে?",
                            lines=2,
                        )
                        doc_filter = gr.Textbox(
                            label="নথি আইডি ফিল্টার (Optional Document IDs, comma-separated)",
                            placeholder="যেমন: 1918, khatian_synthetic_01",
                        )
                        with gr.Row():
                            policy_select = gr.Dropdown(
                                choices=["P5", "P2", "P3", "P1", "P0"],
                                value="P5",
                                label="রেসিডেন্সি পলিসি (Residency Policy)",
                            )
                            top_k_slider = gr.Slider(
                                minimum=1,
                                maximum=5,
                                value=2,
                                step=1,
                                label="Top-K Context Chunks",
                            )

                        submit_btn = gr.Button("প্রশ্ন প্রেরণ করুন (Submit Query)", variant="primary")

                    with gr.Column(scale=5):
                        status_banner = gr.HTML(
                            label="নিরাপত্তা যাচাই অবস্থা (Safety Verification State)"
                        )
                        answer_output = gr.Textbox(
                            label="নির্ধারিত উত্তর (Generated Grounded Answer)",
                            lines=4,
                        )
                        citations_output = gr.Markdown()
                        metrics_output = gr.JSON(label="টেলিমেট্রি ও মেট্রিক্স (Telemetry & Latency)")

            # Tab 2: Document Ingestion
            with gr.TabItem("নথি আপলোড ও প্রসেসিং (Document Ingest)"):
                with gr.Row():
                    with gr.Column(scale=5):
                        file_input = gr.File(
                            label="নথি ফাইল আপলোড করুন (PDF / Image / Text)",
                            file_types=[".pdf", ".png", ".jpg", ".jpeg", ".txt", ".md"],
                        )
                        custom_doc_id = gr.Textbox(
                            label="কাস্টম ডকুমেন্ট আইডি (Custom Doc ID - Optional)"
                        )
                        ingest_policy = gr.Dropdown(
                            choices=["P5", "P2", "P3", "P1", "P0"],
                            value="P5",
                            label="ইনজেশন পলিসি (Ingest Policy)",
                        )
                        ingest_btn = gr.Button("নথি ইনজেস্ট করুন (Ingest Document)", variant="secondary")

                    with gr.Column(scale=5):
                        ingest_result = gr.JSON(label="ইনজেশন ফলাফল ও গেটিং ডিসিশন (Ingestion Result)")

            # Tab 3: Edge Hardware & Scheduler Telemetry
            with gr.TabItem("হার্ডওয়্যার টেলিমেট্রি (Hardware Telemetry)"):
                refresh_hw_btn = gr.Button("হার্ডওয়্যার স্থিতি রিফ্রেশ করুন (Refresh Hardware Status)")
                hw_display = gr.Markdown()
                hw_json = gr.JSON(label="NVML & Policy State JSON")

        # Callbacks
        def on_query(
            query: str, doc_ids_str: str, policy: str, top_k: int
        ) -> Tuple[str, str, str, Dict[str, Any]]:
            if not query or not query.strip():
                banner = format_tri_state_banner(
                    "UNSUPPORTED", "কোনো প্রশ্ন প্রদান করা হয়নি"
                )
                return banner, "দয়া করে একটি প্রশ্ন টাইপ করুন।", "", {}

            doc_ids = [d.strip() for d in doc_ids_str.split(",") if d.strip()] if doc_ids_str else None
            res = pipe.query(query_text=query, doc_ids=doc_ids, policy=policy, top_k=top_k)

            v_state = res.get("verification_state", "UNSUPPORTED")
            badge = res.get("badge", {})
            banner_html = format_tri_state_banner(
                v_state, badge.get("message_bn", "যাচাই সম্পন্ন হয়েছে")
            )
            citations_md = format_citations_markdown(res.get("citations", []))

            return banner_html, res.get("answer_text", ""), citations_md, res.get("metrics", {})

        def on_ingest(file_obj: Any, custom_id: str, policy: str) -> Dict[str, Any]:
            if file_obj is None:
                return {"status": "error", "message": "কোনো ফাইল নির্বাচন করা হয়নি"}

            file_path = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
            doc_id = custom_id.strip() if custom_id and custom_id.strip() else None

            try:
                return pipe.ingest(file_path=file_path, doc_id=doc_id, policy=policy)
            except Exception as e:
                return {"status": "error", "error": str(e)}

        def on_refresh_hw() -> Tuple[str, Dict[str, Any]]:
            status_dict = pipe.get_status()
            return format_hardware_markdown(status_dict), status_dict

        submit_btn.click(
            fn=on_query,
            inputs=[query_input, doc_filter, policy_select, top_k_slider],
            outputs=[status_banner, answer_output, citations_output, metrics_output],
        )

        ingest_btn.click(
            fn=on_ingest,
            inputs=[file_input, custom_doc_id, ingest_policy],
            outputs=[ingest_result],
        )

        refresh_hw_btn.click(
            fn=on_refresh_hw,
            inputs=[],
            outputs=[hw_display, hw_json],
        )

    return demo


def main() -> None:
    """Launches the Gradio web UI."""
    demo = create_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
