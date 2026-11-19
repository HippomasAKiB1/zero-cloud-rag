"""Document Parser Structure Evaluation Metrics.

Implements frozen benchmark metrics per METRICS_FREEZE.md:
  - TEDS (Tree-Edit-Distance-based Similarity)
  - Heading F1 (Precision, Recall, F1 over heading structures)
  - Normalized Edit Distance (NED)
  - Complexity Binning: Bin A (1 table), Bin B (2-5 tables), Bin C (>5 tables)
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any, Dict, List, Optional


class TableNode:
    """Represents a node in an HTML/Markdown table tree."""

    def __init__(self, tag: str, text: str = "", children: Optional[List[TableNode]] = None):
        self.tag = tag.lower()
        self.text = text.strip()
        self.children: List[TableNode] = children or []

    def size(self) -> int:
        return 1 + sum(child.size() for child in self.children)

    def to_string(self) -> str:
        s = f"<{self.tag}>"
        if self.text:
            s += self.text
        for c in self.children:
            s += c.to_string()
        s += f"</{self.tag}>"
        return s


def normalize_text(text: str) -> str:
    """Applies NFKC normalization and whitespace standardization."""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def levenshtein_distance(s1: str, s2: str) -> int:
    """Computes standard dynamic programming Levenshtein distance."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,  # deletion
                dp[i][j - 1] + 1,  # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )
    return dp[m][n]


def compute_ned(reference: str, hypothesis: str) -> float:
    """Computes Normalized Edit Distance (NED) between reference and hypothesis text.

    Score is in [0.0, 1.0], where 1.0 indicates identity.
    """
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    max_len = max(len(ref_norm), len(hyp_norm))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(ref_norm, hyp_norm)
    return max(0.0, 1.0 - (dist / max_len))


def parse_html_table_to_tree(html_str: str) -> Optional[TableNode]:
    """Parses a simplified <table>...</table> HTML fragment into a TableNode tree."""
    if not html_str or "<table" not in html_str.lower():
        return None

    # Clean HTML entities
    cleaned = html.unescape(html_str)
    root = TableNode("table")

    # Extract thead/tbody or direct tr elements
    tr_matches = re.findall(r"<tr[^>]*>(.*?)</tr>", cleaned, re.IGNORECASE | re.DOTALL)
    for tr_content in tr_matches:
        tr_node = TableNode("tr")
        cells = re.findall(r"<(th|td)[^>]*>(.*?)</\1>", tr_content, re.IGNORECASE | re.DOTALL)
        for tag, cell_content in cells:
            clean_cell_text = re.sub(r"<[^>]+>", "", cell_content).strip()
            cell_node = TableNode(tag.lower(), text=normalize_text(clean_cell_text))
            tr_node.children.append(cell_node)
        root.children.append(tr_node)

    return root if root.children else None


def parse_markdown_table_to_tree(md_str: str) -> Optional[TableNode]:
    """Parses a Markdown table (| a | b |\n|---|---|\n| c | d |) into a TableNode tree."""
    lines = [line.strip() for line in md_str.strip().splitlines() if line.strip().startswith("|")]
    if not lines:
        return None

    root = TableNode("table")
    # Check for separator line
    has_separator = len(lines) >= 2 and re.match(r"^\|(\s*:?-+:?\s*\|)+$", lines[1])

    header_line = lines[0]
    header_cells = [c.strip() for c in header_line.strip("|").split("|")]
    tr_head = TableNode("tr")
    for cell in header_cells:
        tr_head.children.append(TableNode("th", text=normalize_text(cell)))
    root.children.append(tr_head)

    start_idx = 2 if has_separator else 1
    for row_line in lines[start_idx:]:
        cells = [c.strip() for c in row_line.strip("|").split("|")]
        tr_row = TableNode("tr")
        for cell in cells:
            tr_row.children.append(TableNode("td", text=normalize_text(cell)))
        root.children.append(tr_row)

    return root


def parse_flat_text_to_pseudo_tree(text: str) -> Optional[TableNode]:
    """Reconstructs a pseudo-table tree from flat OCR text for TEDS structural baseline.

    Lines with >= 2 tokens become <tr> rows with whitespace-separated tokens as <td> cells.
    Single-token lines are skipped (treated as non-tabular prose).
    """
    if not text or not text.strip():
        return None
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    root = TableNode("table")
    for line in lines:
        tokens = line.split()
        if len(tokens) >= 2:
            tr_node = TableNode("tr")
            for tok in tokens:
                tr_node.children.append(TableNode("td", text=normalize_text(tok)))
            root.children.append(tr_node)
    return root if root.children else None


def tree_edit_distance(node1: Optional[TableNode], node2: Optional[TableNode]) -> float:
    """Computes tree edit distance between two TableNode trees.

    Uses recursive subtree alignment cost:
      - Node tag mismatch: cost = 1.0
      - Text mismatch: normalized Levenshtein cost in [0.0, 1.0]
      - Unmatched child: deletion/insertion cost = child.size()
    """
    if node1 is None and node2 is None:
        return 0.0
    if node1 is None:
        return float(node2.size())  # type: ignore[union-attr]
    if node2 is None:
        return float(node1.size())

    # Tag cost
    tag_cost = 0.0 if node1.tag == node2.tag else 1.0

    # Text cost
    text_cost = 0.0
    if node1.text or node2.text:
        max_l = max(len(node1.text), len(node2.text))
        if max_l > 0:
            dist = levenshtein_distance(node1.text, node2.text)
            text_cost = dist / max_l

    node_cost = tag_cost + text_cost

    # Dynamic programming child alignment
    m, n = len(node1.children), len(node2.children)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = dp[i - 1][0] + float(node1.children[i - 1].size())
    for j in range(1, n + 1):
        dp[0][j] = dp[0][j - 1] + float(node2.children[j - 1].size())

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub_dist = tree_edit_distance(node1.children[i - 1], node2.children[j - 1])
            dp[i][j] = min(
                dp[i - 1][j] + float(node1.children[i - 1].size()),
                dp[i][j - 1] + float(node2.children[j - 1].size()),
                dp[i - 1][j - 1] + sub_dist,
            )

    return node_cost + dp[m][n]


def compute_teds(
    reference: str | TableNode | None,
    hypothesis: str | TableNode | None,
    is_markdown: bool = False,
) -> float:
    """Computes Tree-Edit-Distance-based Similarity (TEDS).

    TEDS = 1 - (EditDist(T_a, T_b) / max(|T_a|, |T_b|))
    Bounded in [0.0, 1.0].
    """

    def _parse_node(val: str | TableNode | None) -> Optional[TableNode]:
        if val is None:
            return None
        if isinstance(val, TableNode):
            return val
        if not isinstance(val, str) or not val.strip():
            return None
        val_str = val.strip()
        if "<table" in val_str.lower():
            tree = parse_html_table_to_tree(val_str)
            if tree is not None:
                return tree
        if "|" in val_str:
            tree = parse_markdown_table_to_tree(val_str)
            if tree is not None:
                return tree
        return parse_flat_text_to_pseudo_tree(val_str)

    # Parse reference and hypothesis
    ref_tree = _parse_node(reference)
    hyp_tree = _parse_node(hypothesis)

    if ref_tree is None and hyp_tree is None:
        return 1.0
    if ref_tree is None or hyp_tree is None:
        return 0.0

    size_ref = ref_tree.size()
    size_hyp = hyp_tree.size()
    max_size = max(size_ref, size_hyp)
    if max_size == 0:
        return 1.0

    edit_dist = tree_edit_distance(ref_tree, hyp_tree)
    teds = 1.0 - (edit_dist / max_size)
    return max(0.0, min(1.0, teds))


def compute_heading_f1(
    reference_headings: List[str],
    predicted_headings: List[str],
    similarity_threshold: float = 0.60,
) -> Dict[str, float]:
    """Computes Heading Precision, Recall, and F1 over detected headers.

    Uses normalized edit similarity threshold to match headings.
    """
    if not reference_headings and not predicted_headings:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not reference_headings:
        return {"precision": 0.0, "recall": 1.0, "f1": 0.0}
    if not predicted_headings:
        return {"precision": 1.0, "recall": 0.0, "f1": 0.0}

    ref_matched = [False] * len(reference_headings)
    pred_matched = [False] * len(predicted_headings)

    for p_idx, pred_h in enumerate(predicted_headings):
        for r_idx, ref_h in enumerate(reference_headings):
            if ref_matched[r_idx]:
                continue
            sim = compute_ned(ref_h, pred_h)
            if sim >= similarity_threshold:
                pred_matched[p_idx] = True
                ref_matched[r_idx] = True
                break

    tp = sum(pred_matched)
    precision = tp / len(predicted_headings) if predicted_headings else 0.0
    recall = tp / len(reference_headings) if reference_headings else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0.0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def categorize_table_complexity_bin(table_count: int) -> str:
    """Categorizes document into table complexity bins:

    Bin A: 1 table
    Bin B: 2-5 tables
    Bin C: >5 tables
    """
    if table_count <= 1:
        return "Bin A (1 table)"
    elif table_count <= 5:
        return "Bin B (2-5 tables)"
    else:
        return "Bin C (>5 tables)"


def evaluate_document_structure(
    doc_id: str,
    table_count: int,
    reference_text: str,
    predicted_text: str,
    reference_table_html: Optional[str] = None,
    predicted_table_md: Optional[str] = None,
    reference_headings: Optional[List[str]] = None,
    predicted_headings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Computes comprehensive structure evaluation metrics for a single document."""
    ned_score = compute_ned(reference_text, predicted_text)

    teds_score = 1.0
    if reference_table_html or predicted_table_md:
        teds_score = compute_teds(
            reference_table_html or "",
            predicted_table_md or "",
            is_markdown=False,
        )

    heading_metrics = compute_heading_f1(
        reference_headings or [],
        predicted_headings or [],
    )

    bin_label = categorize_table_complexity_bin(table_count)

    return {
        "doc_id": doc_id,
        "table_count": table_count,
        "complexity_bin": bin_label,
        "ned": round(ned_score, 4),
        "teds": round(teds_score, 4),
        "heading_f1": heading_metrics["f1"],
        "heading_precision": heading_metrics["precision"],
        "heading_recall": heading_metrics["recall"],
    }
