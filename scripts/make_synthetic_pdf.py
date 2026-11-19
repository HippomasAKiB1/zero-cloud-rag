"""scripts/make_synthetic_pdf.py.

Generates a synthetic 10-page PDF document for S0 offline calibration
benchmarking (PRD v3.1 §5.1 / §5.2.1 fallback when BaFCo cannot be downloaded).
Requires zero third-party dependencies (pure standard library).
"""

from __future__ import annotations

import argparse
from pathlib import Path


def generate_synthetic_pdf(output_path: str | Path, num_pages: int = 10) -> None:
    """Generate a clean, strictly compliant multi-page PDF representing Bangladeshi Government Forms."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    objs: list[str | None] = []

    def add_obj(content: str) -> int:
        objs.append(content)
        return len(objs)

    # Reserve obj 1 for /Pages catalog
    objs.append(None)

    font_idx = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_refs: list[str] = []

    for i in range(1, num_pages + 1):
        stream_lines = [
            "BT",
            "/F1 16 Tf",
            "50 750 Td",
            f"(Zero-Cloud RAG S0 Calibration Sample - Page {i} of {num_pages}) Tj",
            "0 -25 Td",
            "/F1 12 Tf",
            "(Bangladeshi Government Form [BaFCo synthetic fallback]) Tj",
            "0 -20 Td",
            f"(Ministry: [synthetic] Ministry of Public Administration, Form ID: BAFCO-GOV-2024-{i:03d}) Tj",
            "0 -20 Td",
            "(Corpus: Mausul/bafco - Official Gazettes, Notices, and Administrative Circulars) Tj",
            "0 -20 Td",
            "(Table 1: Cadre Allocation and District Administrative Deployment) Tj",
            "0 -20 Td",
            f"(Field: [synthetic] District {i}: Dhaka North | Office Code: ADM-77{i} | Approved Posts: 45) Tj",
            "0 -20 Td",
            f"(Field: [synthetic] Verification Status: Certified | Date: 2024-11-{min(28, 10+i)}) Tj",
            "ET",
        ]
        stream_text = "\n".join(stream_lines)
        stream_bytes = stream_text.encode("latin1")
        stream_len = len(stream_bytes)

        content_idx = add_obj(f"<< /Length {stream_len} >>\nstream\n{stream_text}\nendstream")
        page_idx = add_obj(
            f"<< /Type /Page /Parent 1 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_idx} 0 R >> >> "
            f"/Contents {content_idx} 0 R >>"
        )
        page_refs.append(f"{page_idx} 0 R")

    kids_str = " ".join(page_refs)
    objs[0] = f"<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>"
    cat_idx = add_obj("<< /Type /Catalog /Pages 1 0 R >>")

    offsets: list[int] = []
    body = "%PDF-1.4\n"
    for idx, obj in enumerate(objs, 1):
        offsets.append(len(body.encode("latin1")))
        body += f"{idx} 0 obj\n{obj}\nendobj\n"

    xref_offset = len(body.encode("latin1"))
    body += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    for off in offsets:
        body += f"{off:010d} 00000 n \n"
    body += f"trailer\n<< /Size {len(objs) + 1} /Root {cat_idx} 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"

    target.write_bytes(body.encode("latin1"))
    print(f"Generated {num_pages}-page PDF at: {target.resolve()} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate synthetic multi-page PDF for S0 benchmarking"
    )
    parser.add_argument(
        "--output", type=str, default="data/s0_corpus/s0_test_10pp.pdf", help="Output path"
    )
    parser.add_argument("--pages", type=int, default=10, help="Number of pages")
    args = parser.parse_args()

    generate_synthetic_pdf(args.output, args.pages)
