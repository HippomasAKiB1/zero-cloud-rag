"""scripts/make_s1_corpus.py.

Generates two synthetic mixed PDF pages for S1 scheduler benchmarking:
- s0_mixed_page1.pdf: Contains structured table grid with budget numbers.
- s0_mixed_page2.pdf: Contains pure administrative prose circular (no tables/lines).
"""

from pathlib import Path


def create_single_page_pdf(path: Path, stream_content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    stream_bytes = stream_content.strip().encode("latin1")
    stream_obj = f"<< /Length {len(stream_bytes)} >>\nstream\n{stream_content.strip()}\nendstream"
    page_obj = (
        "<< /Type /Page /Parent 1 0 R /MediaBox [0 0 612 792] /Resources << /Font"
        " << /F1 2 0 R >> >> /Contents 3 0 R >>"
    )
    pages_obj = "<< /Type /Pages /Kids [4 0 R] /Count 1 >>"
    cat_obj = "<< /Type /Catalog /Pages 1 0 R >>"

    objs = [pages_obj, font, stream_obj, page_obj, cat_obj]
    body = "%PDF-1.4\n"
    offsets = []
    for idx, obj in enumerate(objs, 1):
        offsets.append(len(body.encode("latin1")))
        body += f"{idx} 0 obj\n{obj}\nendobj\n"
    xref_offset = len(body.encode("latin1"))
    body += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    for off in offsets:
        body += f"{off:010d} 00000 n \n"
    body += f"trailer\n<< /Size {len(objs) + 1} /Root 5 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    path.write_bytes(body.encode("latin1"))
    print(f"Created {path.name} ({path.stat().st_size} bytes)")


def main() -> None:
    corpus_dir = Path("data/s0_corpus")

    # 1. Table Page: Grid with horizontal and vertical rules
    table_lines = [
        "2 w",
        "50 450 500 250 re S",
        "50 650 m 550 650 l S",
        "50 600 m 550 600 l S",
        "50 550 m 550 550 l S",
        "50 500 m 550 500 l S",
        "175 450 m 175 700 l S",
        "300 450 m 300 700 l S",
        "425 450 m 425 700 l S",
        "BT",
        "/F1 14 Tf",
        "50 720 Td",
        "(Table Sample: District Budget and Expenditure FY 2024) Tj",
        "/F1 10 Tf",
        "60 670 Td",
        "(District Code) Tj",
        "125 0 Td",
        "(Allocation) Tj",
        "125 0 Td",
        "(Expenditure) Tj",
        "125 0 Td",
        "(Balance) Tj",
        "ET",
    ]
    create_single_page_pdf(corpus_dir / "s0_mixed_page1.pdf", "\n".join(table_lines))

    # 2. Text Page: Pure prose paragraphs
    prose_lines = [
        "BT",
        "/F1 16 Tf",
        "50 720 Td",
        "(Government of the People's Republic of Bangladesh) Tj",
        "0 -25 Td",
        "/F1 12 Tf",
        "(Ministry of Public Administration - Circular No. 44.00.0000.170.22) Tj",
        "0 -20 Td",
        "/F1 10 Tf",
        "(Subject: Implementation of e-Governance and Automated Document" " Management Systems) Tj",
        "0 -20 Td",
        "(In pursuance of the national policy for administrative digital"
        " transformation, all divisional) Tj",
        "0 -15 Td",
        "(and district administrations are hereby instructed to modernize public"
        " record keeping through) Tj",
        "0 -15 Td",
        "(secure edge-computing infrastructure. Zero-cloud architecture ensures"
        " complete data residency) Tj",
        "0 -15 Td",
        "(within the designated premises, preserving sovereign document integrity"
        " and confidentiality.) Tj",
        "0 -15 Td",
        "(All designated officers shall ensure regular maintenance of local"
        " hardware devices, strictly) Tj",
        "0 -15 Td",
        "(adhering to thermal and operational constraints established under the"
        " national guidelines.) Tj",
        "0 -15 Td",
        "(Furthermore, inter-departmental queries must be resolved using"
        " verified local knowledge bases,) Tj",
        "0 -15 Td",
        "(avoiding external network transmission of classified administrative"
        " circulars or gazettes.) Tj",
        "0 -25 Td",
        "(Signed by: Senior Secretary, Administrative Reforms Division, Dhaka.) Tj",
        "ET",
    ]
    create_single_page_pdf(corpus_dir / "s0_mixed_page2.pdf", "\n".join(prose_lines))


if __name__ == "__main__":
    main()
