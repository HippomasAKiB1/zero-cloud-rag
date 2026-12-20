"""Sprint 6 Human Annotation Workbench for Track-2 Gold Benchmark (Contribution C4).

Interactive local labeling interface built per docs/S2_ANNOTATION_HANDOFF.md and
prereg_v3.1.md §5.2.

Features:
  - Loads 300 Track-2 benchmark queries (Factoid, Tabular, Multi-Hop, Unanswerable).
  - Displays query text, target document image/render, and top-5 retrieved context chunks.
  - Interactive UI controls:
      * Chunk Relevance: Grade 0 (Irrelevant), Grade 1 (Contextual), Grade 2 (Direct Evidence).
      * Claim Support Level: Supported (Entailed), Partially Supported, Unsupported (Not Entailed).
      * Canonical Reference Answer & Alternative Answers.
      * Evidence Coordinates (Table, Row, Column, Page).
  - Incremental resume/checkpoint saving to JSON Lines (annotated_track2.jsonl).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from zerocloud.retrieval.bm25 import BM25Index

logger = logging.getLogger("zerocloud.annotation")

DEFAULT_QUERIES_FILE = Path("data/s6_queries/unannotated_track2.jsonl")
FALLBACK_QUERIES_FILE = Path("data/s3_queries/extended.jsonl")
DEFAULT_OUTPUT_FILE = Path("data/s6_queries/annotated_track2.jsonl")
CORPUS_DIR = Path("data/s2_corpus")


class AnnotationManager:
    """Manages loading, retrieval lookup, and incremental persistence of human annotations."""

    def __init__(
        self,
        queries_file: Path = DEFAULT_QUERIES_FILE,
        output_file: Path = DEFAULT_OUTPUT_FILE,
        corpus_dir: Path = CORPUS_DIR,
    ) -> None:
        self.queries_file = Path(queries_file)
        self.output_file = Path(output_file)
        self.corpus_dir = Path(corpus_dir)

        self.queries: List[Dict[str, Any]] = []
        self.annotations: Dict[str, Dict[str, Any]] = {}
        self.doc_images: Dict[str, Path] = {}
        self.doc_texts: Dict[str, str] = {}
        self.retriever: Optional[BM25Index] = None

        self._index_corpus()
        self.load_queries()
        self.load_annotations()

    def _index_corpus(self) -> None:
        """Indexes corpus images and texts for fast retrieval and display."""
        # Find images
        for ext in ["*.jpg", "*.png", "*.jpeg"]:
            for img_path in self.corpus_dir.rglob(ext):
                stem = img_path.stem
                self.doc_images[stem] = img_path
                self.doc_images[img_path.name] = img_path
                # Match numeric ID if in filename e.g. id1918
                if "id" in stem:
                    parts = stem.split("id")
                    if len(parts) > 1:
                        self.doc_images[parts[-1]] = img_path

        # Load texts
        tess_cache = self.corpus_dir / "tesseract_cache"
        if tess_cache.exists():
            for txt_file in tess_cache.glob("*.txt"):
                self.doc_texts[txt_file.stem] = txt_file.read_text(
                    encoding="utf-8", errors="replace"
                )

        # Build fallback BM25
        if self.doc_texts:
            try:
                self.retriever = BM25Index(self.doc_texts)
            except Exception as e:
                logger.warning("Could not build BM25 retriever: %s", e)

    def load_queries(self) -> int:
        """Loads unannotated queries from target or fallback path."""
        target = self.queries_file if self.queries_file.exists() else FALLBACK_QUERIES_FILE
        self.queries = []
        if target.exists():
            with open(target, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self.queries.append(json.loads(line))
                        except Exception:
                            continue
        return len(self.queries)

    def load_annotations(self) -> int:
        """Loads previously saved annotations for incremental resumption."""
        self.annotations = {}
        if self.output_file.exists():
            with open(self.output_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            record = json.loads(line)
                            qid = record.get("query_id")
                            if qid:
                                self.annotations[qid] = record
                        except Exception:
                            continue
        return len(self.annotations)

    def get_query(self, index: int) -> Optional[Dict[str, Any]]:
        """Retrieves query record by 0-based index."""
        if 0 <= index < len(self.queries):
            return self.queries[index]
        return None

    def find_doc_image(self, doc_id: str, file_name: Optional[str] = None) -> Optional[str]:
        """Resolves local filesystem path for reference document image."""
        if file_name and file_name in self.doc_images:
            return str(self.doc_images[file_name])
        if doc_id in self.doc_images:
            return str(self.doc_images[doc_id])

        # Check for khatian synthetic
        if "khatian" in doc_id.lower():
            for k, p in self.doc_images.items():
                if doc_id.lower() in k.lower():
                    return str(p)

        return None

    def get_top_chunks(self, query_text: str, top_k: int = 5) -> List[Tuple[str, str, float]]:
        """Retrieves top context chunks for query."""
        if not self.retriever or not self.doc_texts:
            return [("corpus_unavailable", "Corpus text cache not loaded.", 0.0)]

        scored = self.retriever.query(query_text, top_k=top_k)
        results = []
        for cid, score in scored:
            full_txt = self.doc_texts.get(cid, "")
            snippet = full_txt[:400] + "..." if len(full_txt) > 400 else full_txt
            results.append((cid, snippet, round(score, 4)))
        return results

    def save_annotation(self, record: Dict[str, Any]) -> bool:
        """Saves or updates annotation record to incremental JSONL file."""
        qid = record.get("query_id")
        if not qid:
            return False

        self.annotations[qid] = record

        # Ensure directory exists
        self.output_file.parent.mkdir(parents=True, exist_ok=True)

        # Write entire dictionary back to disk atomically
        with open(self.output_file, "w", encoding="utf-8") as f:
            for item in self.annotations.values():
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        return True

    def get_progress(self) -> Dict[str, Any]:
        """Returns annotation progress statistics distinguishing AI prefill and human adjudication."""
        total = len(self.queries)
        human_completed = sum(
            1
            for ann in self.annotations.values()
            if ann.get("annotator_id") and ann.get("annotator_id") != "AI_Prefill_v1"
        )
        prefilled = sum(
            1
            for ann in self.annotations.values()
            if ann.get("annotator_id") == "AI_Prefill_v1"
        )
        pct = (human_completed / total * 100.0) if total > 0 else 0.0
        return {
            "total": total,
            "completed": human_completed,
            "prefilled": prefilled,
            "remaining": max(0, total - human_completed),
            "percentage": round(pct, 1),
        }


def build_annotation_app(
    queries_file: Path = DEFAULT_QUERIES_FILE,
    output_file: Path = DEFAULT_OUTPUT_FILE,
) -> gr.Blocks:
    """Constructs the Gradio interactive annotation application."""
    manager = AnnotationManager(queries_file=queries_file, output_file=output_file)

    with gr.Blocks(title="Zero-Cloud Track-2 Annotation Workbench") as demo:
        gr.Markdown(
            """
            # Zero-Cloud RAG: Track-2 Gold-Standard Human Annotation Workbench
            **Gold Evaluation Set Construction for Bangla Civic Documents & Land Records (Contribution C4)**
            *Protocol & Quality Control per docs/S2_ANNOTATION_HANDOFF.md & prereg_v3.1.md §5.2*
            """
        )

        with gr.Row():
            progress_banner = gr.Markdown()

        current_idx_state = gr.State(0)

        with gr.Row():
            prev_btn = gr.Button("◀ পূর্ববর্তী (Previous)", scale=1)
            query_slider = gr.Slider(
                minimum=0,
                maximum=max(1, len(manager.queries) - 1),
                step=1,
                value=0,
                label="কুয়েরি ইনডেক্স (Query Index)",
                scale=4,
            )
            next_btn = gr.Button("পরবর্তী (Next) ▶", scale=1)
            next_unannotated_btn = gr.Button("পরবর্তী অপরীক্ষিত (Next Pending Review) ⏩", scale=2)

        with gr.Row():
            # Left: Query & Retrieved Context
            with gr.Column(scale=5):
                gr.Markdown("### ১. কুয়েরি ও প্রাসঙ্গিক তথ্য (Query & Evidence)")
                query_id_box = gr.Textbox(label="Query ID", interactive=False)
                query_text_box = gr.Textbox(label="প্রশ্ন (Query Text)", lines=2, interactive=False)

                with gr.Row():
                    qtype_box = gr.Textbox(label="ধরন (Question Type)", interactive=False)
                    tier_box = gr.Textbox(label="স্তর (Difficulty Tier)", interactive=False)
                    doc_id_box = gr.Textbox(label="টার্গেট নথি (Doc ID)", interactive=False)

                gr.Markdown("#### শীর্ষ ৫টি প্রাসঙ্গিক খণ্ড (Top-5 Retrieved Chunks):")
                chunks_md = gr.Markdown()

            # Right: Reference Document Image
            with gr.Column(scale=5):
                gr.Markdown("### ২. মূল রেফারেন্স নথি (Reference Document Scan)")
                doc_image = gr.Image(label="নথির স্ক্যান কপি (Document Image)", type="filepath")

        # Annotation Section
        gr.Markdown("### ৩. হিউম্যান অ্যানোটেশন কন্ট্রোলস (Human Labeling Controls)")
        with gr.Row():
            relevance_radio = gr.Radio(
                choices=[
                    ("Grade 0: অপ্রাসঙ্গিক (Irrelevant)", 0),
                    ("Grade 1: আংশিক / প্রেক্ষাপট প্রাসঙ্গিক (Contextual / Partial)", 1),
                    ("Grade 2: প্রত্যক্ষ উত্তর বিদ্যমান (Direct Evidence)", 2),
                ],
                label="নথির প্রাসঙ্গিকতা (Relevance Grade)",
                value=2,
            )
            support_radio = gr.Radio(
                choices=[
                    ("Supported (নথির তথ্যের সাথে সম্পূর্ণ সামঞ্জস্যপূর্ণ)", "Supported"),
                    ("Partially Supported (আংশিক সমর্থিত)", "Partially Supported"),
                    ("Unsupported (নথিতে অনুপস্থিত / অপ্রমাণিত)", "Unsupported"),
                ],
                label="সমর্থন মাত্রা (Claim Support Level)",
                value="Supported",
            )

        with gr.Row():
            ref_answer_input = gr.Textbox(
                label="প্রামাণ্য রেফারেন্স উত্তর (Canonical Reference Answer)",
                placeholder="নথি থেকে হুবহু পাওয়া সঠিক উত্তরটি লিখুন...",
                lines=2,
            )
            alt_answers_input = gr.Textbox(
                label="বিকল্প উত্তরসমূহ (Alternative Answers / Synonyms, কমা দিয়ে আলাদা করুন)",
                placeholder="যেমন: ৩, তিনটি, ৩টি",
                lines=2,
            )

        with gr.Row():
            evidence_coords_input = gr.Textbox(
                label="উদ্ধৃতির অবস্থান (Evidence Location / Cell / Table)",
                placeholder="যেমন: সারণী ১, সারি ২, কলাম 'পদের নাম'",
            )
            annotator_input = gr.Textbox(
                label="অ্যাডজুডিকেটর আইডি (Adjudicator ID)",
                value="Human_Adjudicator",
            )

        save_btn = gr.Button("সংরক্ষণ ও পরবর্তী (Save Annotation & Next) 💾", variant="primary")
        save_status = gr.Markdown()

        # Update Display Function
        def update_view(idx: int):
            idx = int(idx)
            q = manager.get_query(idx)
            prog = manager.get_progress()
            prog_text = (
                f"**অ্যাডজুডিকেশন অগ্রগতি (Adjudication Progress):** মোট: `{prog['total']}` | "
                f"মানব-অনুমোদিত (Adjudicated): `{prog['completed']}` (`{prog['percentage']}%`) | "
                f"AI-প্রিফিল্ড (Pending Review): `{prog['prefilled']}` | অবশিষ্ট: `{prog['remaining']}`"
            )

            if not q:
                return (
                    prog_text,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "*কুয়েরি পাওয়া যায়নি*",
                    None,
                    2,
                    "Supported",
                    "",
                    "",
                    "",
                    "Human_Adjudicator",
                    "",
                    idx,
                )

            qid = q.get("query_id", f"q_{idx:03d}")
            qtext = q.get("query_bn") or q.get("query", "")
            qtype = q.get("question_type", "factoid")
            tier = q.get("tier", "Tier 1")
            did = str(q.get("doc_id", ""))
            fname = q.get("file_name")

            # Chunks
            chunks = manager.get_top_chunks(qtext, top_k=5)
            chunks_lines = []
            for cid, snip, sc in chunks:
                chunks_lines.append(f"- **`[{cid}]`** (স্কোর: `{sc}`):\n  > {snip}")
            chunks_rendered = "\n\n".join(chunks_lines)

            # Image
            img_path = manager.find_doc_image(did, fname)

            # Check existing annotation or query defaults
            existing = manager.annotations.get(qid, {})
            rel_val = existing.get("relevance_grade")
            if rel_val is None:
                rel_val = q.get("relevance_grade") if q.get("relevance_grade") is not None else 2

            sup_val = existing.get("support_level") or q.get("support_level") or "Supported"
            can_ans = (
                existing.get("reference_answer_bn")
                or existing.get("reference_answer")
                or q.get("reference_answer_bn")
                or q.get("reference_answer")
                or ""
            )
            alt_raw = existing.get("alternative_answers_bn") or q.get("alternative_answers_bn") or []
            if isinstance(alt_raw, list):
                alt_ans = ", ".join(str(a) for a in alt_raw)
            else:
                alt_ans = str(alt_raw)

            coords = str(existing.get("evidence_location") or q.get("evidence_location") or f"নথি {did}")

            existing_ann_id = existing.get("annotator_id")
            if existing_ann_id and existing_ann_id != "AI_Prefill_v1":
                annotator = existing_ann_id
                status_msg = f"✅ **মানব-অনুমোদিত (Human-Adjudicated):** Adjudicator `{existing_ann_id}` দ্বারা নিশ্চিত করা হয়েছে।"
            elif existing_ann_id == "AI_Prefill_v1" or can_ans:
                annotator = "Human_Adjudicator"
                status_msg = "🤖 **AI-প্রিফিল্ড (Pending Human Adjudication):** নথির সাথে AI এর প্রস্তাবিত উত্তর মিলিয়ে দেখুন। একমত হলে সরাসরি **'সংরক্ষণ ও পরবর্তী (Save & Next)'** চাপুন, প্রয়োজনে সংশোধন করুন।"
            else:
                annotator = "Human_Adjudicator"
                status_msg = "📝 **নতুন কুয়েরি:** এখনো অ্যানোটেশন বা প্রিফিল করা হয়নি।"

            return (
                prog_text,
                qid,
                qtext,
                qtype,
                tier,
                did,
                chunks_rendered,
                img_path,
                rel_val,
                sup_val,
                can_ans,
                alt_ans,
                coords,
                annotator,
                status_msg,
                idx,
            )

        def on_save(
            idx: int,
            qid: str,
            rel: int,
            sup: str,
            can_ans: str,
            alt_ans_str: str,
            coords: str,
            annotator: str,
        ):
            q = manager.get_query(idx)
            if not q:
                return "❌ কোনো কুয়েরি লোড করা নেই", idx

            alt_list = [a.strip() for a in alt_ans_str.split(",") if a.strip()]

            record = {
                "query_id": qid,
                "track": "Track 2 (Human Annotated)",
                "doc_id": q.get("doc_id"),
                "file_name": q.get("file_name"),
                "corpus_partition": q.get("corpus_partition", "bafco_table"),
                "complexity_bin": q.get("complexity_bin", "Bin B"),
                "query_bn": q.get("query_bn") or q.get("query", ""),
                "reference_answer_bn": can_ans.strip(),
                "alternative_answers_bn": alt_list,
                "relevance_grade": int(rel),
                "support_level": sup,
                "question_type": q.get("question_type", "factoid"),
                "tier": q.get("tier", "Tier 1 (Easy)"),
                "language": q.get("language", "Bangla"),
                "evidence_location": coords.strip(),
                "annotator_id": annotator.strip() if annotator.strip() else "Human_Adjudicator",
                "adjudication_status": "human_adjudicated",
                "verification_status": "adjudicated",
                "is_annotated": True,
            }

            manager.save_annotation(record)

            next_idx = min(len(manager.queries) - 1, idx + 1)
            return f"✅ কুয়েরি `{qid}` সফলভাবে মানব-অনুমোদিত ও সংরক্ষিত হয়েছে!", next_idx

        def on_prev(idx: int):
            new_idx = max(0, idx - 1)
            return new_idx

        def on_next(idx: int):
            new_idx = min(len(manager.queries) - 1, idx + 1)
            return new_idx

        def on_next_unannotated(idx: int):
            for i in range(len(manager.queries)):
                check_i = (idx + 1 + i) % len(manager.queries)
                q = manager.queries[check_i]
                qid = q.get("query_id", "")
                ann = manager.annotations.get(qid)
                if not ann or ann.get("annotator_id") == "AI_Prefill_v1":
                    return check_i
            return idx

        # Bind events
        demo.load(
            fn=update_view,
            inputs=[current_idx_state],
            outputs=[
                progress_banner,
                query_id_box,
                query_text_box,
                qtype_box,
                tier_box,
                doc_id_box,
                chunks_md,
                doc_image,
                relevance_radio,
                support_radio,
                ref_answer_input,
                alt_answers_input,
                evidence_coords_input,
                annotator_input,
                save_status,
                current_idx_state,
            ],
        )

        query_slider.change(
            fn=update_view,
            inputs=[query_slider],
            outputs=[
                progress_banner,
                query_id_box,
                query_text_box,
                qtype_box,
                tier_box,
                doc_id_box,
                chunks_md,
                doc_image,
                relevance_radio,
                support_radio,
                ref_answer_input,
                alt_answers_input,
                evidence_coords_input,
                annotator_input,
                save_status,
                current_idx_state,
            ],
        )

        prev_btn.click(
            fn=on_prev,
            inputs=[current_idx_state],
            outputs=[query_slider],
        )

        next_btn.click(
            fn=on_next,
            inputs=[current_idx_state],
            outputs=[query_slider],
        )

        next_unannotated_btn.click(
            fn=on_next_unannotated,
            inputs=[current_idx_state],
            outputs=[query_slider],
        )

        save_btn.click(
            fn=on_save,
            inputs=[
                current_idx_state,
                query_id_box,
                relevance_radio,
                support_radio,
                ref_answer_input,
                alt_answers_input,
                evidence_coords_input,
                annotator_input,
            ],
            outputs=[save_status, query_slider],
        )

    return demo


def main():
    """Launches the annotation workbench."""
    app = build_annotation_app()
    app.launch(server_name="127.0.0.1", server_port=7861, share=False)


if __name__ == "__main__":
    main()
