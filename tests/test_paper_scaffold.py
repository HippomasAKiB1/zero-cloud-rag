"""Unit tests for the paper LaTeX scaffold and dynamic table generation."""

from pathlib import Path

import pytest

from scripts.generate_paper_tables import (
    generate_table1_hardware,
    generate_table2_parser,
    generate_table3_embedder,
    generate_table4_verifier,
    generate_table5_policy_matrix,
)


def test_dynamic_tables_generation():
    generate_table1_hardware()
    generate_table2_parser()
    generate_table3_embedder()
    generate_table4_verifier()
    generate_table5_policy_matrix()

    table_files = [
        Path("paper/tables/table1_hardware.tex"),
        Path("paper/tables/table2_parser.tex"),
        Path("paper/tables/table3_embedder.tex"),
        Path("paper/tables/table4_verifier.tex"),
        Path("paper/tables/table5_policy_matrix.tex"),
    ]

    for tf in table_files:
        assert tf.exists(), f"Table file {tf} must exist"
        content = tf.read_text(encoding="utf-8")
        assert len(content) > 50, f"Table file {tf} must not be empty"
        assert "\\begin{table" in content
        assert "\\end{table" in content


@pytest.mark.skipif(not Path("paper/tallip_main.tex").exists(), reason="the earlier manuscript is not part of the release")
def test_paper_scaffold_integrity():
    tex_file = Path("paper/tallip_main.tex")
    bib_file = Path("paper/references.bib")

    assert tex_file.exists(), "paper/tallip_main.tex must exist"
    assert bib_file.exists(), "paper/references.bib must exist"

    tex_content = tex_file.read_text(encoding="utf-8")
    assert "\\input{tables/table1_hardware.tex}" in tex_content
    assert "\\input{tables/table2_parser.tex}" in tex_content
    assert "\\input{tables/table3_embedder.tex}" in tex_content
    assert "\\input{tables/table4_verifier.tex}" in tex_content
    assert "\\input{tables/table5_policy_matrix.tex}" in tex_content
    assert "Zero-Cloud RAG" in tex_content
