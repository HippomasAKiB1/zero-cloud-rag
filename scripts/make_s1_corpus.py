"""scripts/make_s1_corpus.py.

Generates synthetic mixed PDF documents for S1 scheduler benchmarking:
- s0_mixed_page1.pdf: 3-page document containing structured table grids with budget, deployment, and tax figures.
- s0_mixed_page2.pdf: 1-page document containing pure administrative prose circular (no tables/lines).
"""

from pathlib import Path
from typing import List


def create_pdf(path: Path, page_streams: List[str]) -> None:
    """Creates a strictly compliant multi-page PDF from a list of PDF content stream strings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    num_pages = len(page_streams)

    objs: List[str | None] = []

    def add_obj(content: str) -> int:
        objs.append(content)
        return len(objs)

    # Reserve obj 1 for /Pages catalog
    objs.append(None)
    font_idx = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_refs: List[str] = []
    for stream_text in page_streams:
        stream_bytes = stream_text.strip().encode("latin1")
        stream_len = len(stream_bytes)
        content_idx = add_obj(
            f"<< /Length {stream_len} >>\nstream\n{stream_text.strip()}\nendstream"
        )
        page_idx = add_obj(
            f"<< /Type /Page /Parent 1 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_idx} 0 R >> >> "
            f"/Contents {content_idx} 0 R >>"
        )
        page_refs.append(f"{page_idx} 0 R")

    kids_str = " ".join(page_refs)
    objs[0] = f"<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>"
    cat_idx = add_obj("<< /Type /Catalog /Pages 1 0 R >>")

    offsets: List[int] = []
    body = "%PDF-1.4\n"
    for idx, obj in enumerate(objs, 1):
        offsets.append(len(body.encode("latin1")))
        body += f"{idx} 0 obj\n{obj}\nendobj\n"

    xref_offset = len(body.encode("latin1"))
    body += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    for off in offsets:
        body += f"{off:010d} 00000 n \n"
    body += (
        f"trailer\n<< /Size {len(objs) + 1} /Root {cat_idx} 0 R"
        f" >>\nstartxref\n{xref_offset}\n%%EOF\n"
    )

    path.write_bytes(body.encode("latin1"))
    print(f"Created {path.name} with {num_pages} pages ({path.stat().st_size} bytes)")


def main() -> None:
    corpus_dir = Path("data/s0_corpus")

    # 1. 3 Table Pages for s0_mixed_page1.pdf
    table_p1 = """
2 w
50 450 500 250 re S
50 650 m 550 650 l S
50 600 m 550 600 l S
50 550 m 550 550 l S
50 500 m 550 500 l S
175 450 m 175 700 l S
300 450 m 300 700 l S
425 450 m 425 700 l S
BT
/F1 14 Tf
50 720 Td
(Table 1: District Annual Budget & Expenditure FY 2024) Tj
/F1 10 Tf
60 670 Td
(District Code) Tj
125 0 Td
(Allocation) Tj
125 0 Td
(Expenditure) Tj
125 0 Td
(Balance) Tj
ET
"""

    table_p2 = """
2 w
50 450 500 250 re S
50 650 m 550 650 l S
50 600 m 550 600 l S
50 550 m 550 550 l S
50 500 m 550 500 l S
175 450 m 175 700 l S
300 450 m 300 700 l S
425 450 m 425 700 l S
BT
/F1 14 Tf
50 720 Td
(Table 2: Cadre Allocation and Administrative Deployment) Tj
/F1 10 Tf
60 670 Td
(Department) Tj
125 0 Td
(Sanctioned) Tj
125 0 Td
(Present Post) Tj
125 0 Td
(Vacant) Tj
ET
"""

    table_p3 = """
2 w
50 450 500 250 re S
50 650 m 550 650 l S
50 600 m 550 600 l S
50 550 m 550 550 l S
50 500 m 550 500 l S
175 450 m 175 700 l S
300 450 m 300 700 l S
425 450 m 425 700 l S
BT
/F1 14 Tf
50 720 Td
(Table 3: Divisional Revenue Assessment and Land Tax Audit) Tj
/F1 10 Tf
60 670 Td
(Division ID) Tj
125 0 Td
(Assessed BDT) Tj
125 0 Td
(Collected BDT) Tj
125 0 Td
(Deficit) Tj
ET
"""

    create_pdf(corpus_dir / "s0_mixed_page1.pdf", [table_p1, table_p2, table_p3])

    # 2. Pure Prose Page for s0_mixed_page2.pdf
    prose_p = """
BT
/F1 16 Tf
50 720 Td
(Government of the People's Republic of Bangladesh) Tj
0 -25 Td
/F1 12 Tf
(Ministry of Public Administration - Circular No. 44.00.0000.170.22) Tj
0 -20 Td
/F1 10 Tf
(Subject: Implementation of e-Governance and Automated Document Management Systems) Tj
0 -20 Td
(In pursuance of the national policy for administrative digital transformation, all divisional) Tj
0 -15 Td
(and district administrations are hereby instructed to modernize public record keeping through) Tj
0 -15 Td
(secure edge-computing infrastructure. Zero-cloud architecture ensures complete data residency) Tj
0 -15 Td
(within the designated premises, preserving sovereign document integrity and confidentiality.) Tj
0 -15 Td
(All designated officers shall ensure regular maintenance of local hardware devices, strictly) Tj
0 -15 Td
(adhering to thermal and operational constraints established under the national guidelines.) Tj
0 -15 Td
(Furthermore, inter-departmental queries must be resolved using verified local knowledge bases,) Tj
0 -15 Td
(avoiding external network transmission of classified administrative circulars or gazettes.) Tj
0 -25 Td
(Signed by: Senior Secretary, Administrative Reforms Division, Dhaka.) Tj
ET
"""
    create_pdf(corpus_dir / "s0_mixed_page2.pdf", [prose_p])


if __name__ == "__main__":
    main()
