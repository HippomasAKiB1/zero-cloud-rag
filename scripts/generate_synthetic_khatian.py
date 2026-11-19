"""Generates 15 synthetic RS Khatian certified land record pages with base-16 fractions.

DLRS (Department of Land Records and Surveys) 8-column table layout:
  Col 1: খতিয়ান নং (Khatian No.)
  Col 2: দাগ নং (Dag No.)
  Col 3: মালিকের নাম ও অংশীদার (Owner Synthetic ID, e.g. OWNER_042)
  Col 4: হিস্যা / অংশ (Ana-Ganda-Kora-Kranti base-16 fraction glyphs)
  Col 5: জমির শ্রেণী (Land Class, e.g. নাল, ভিটি, ধানী, বাগান)
  Col 6: বার্ষিক খাজনা (Annual Rent, e.g. ৭ টাকা ৫০ পয়সা)
  Col 7: মন্তব্য (Remarks, e.g. দখলীয়, রেকর্ডীয়)
  Col 8: তসদিক / দস্তখত (Signature / Stamp placeholder)

Saves 15 PNG images to data/s2_corpus/khatian_synthetic/ and structured ground truth
to data/s2_corpus/khatian_synthetic/ground_truth.json.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_synthetic_khatian")

SEED = 12345
OUTPUT_DIR = Path("data/s2_corpus/khatian_synthetic")
GROUND_TRUTH_FILE = OUTPUT_DIR / "ground_truth.json"
README_FILE = OUTPUT_DIR / "README.md"

FONT_PATHS = [
    "C:/Windows/Fonts/kalpurush.ttf",
    "C:/Windows/Fonts/Nirmala.ttc",
    "C:/Windows/Fonts/vrinda.ttf",
]

LAND_CLASSES = ["নাল", "ভিটি", "ধানী জমি", "বাগান", "পুকুর", "পতিত জমি", "বাড়ি", "চালা"]
REMARKS = ["দখলীয়", "রেকর্ডীয়", "পৈতৃক সূত্রে প্রাপ্ত", "খাস খতিয়ানভুক্ত", "বিক্রয় সূত্রে প্রাপ্ত", "ইজারাকৃত"]
DISTRICTS = ["মুন্সিগঞ্জ", "ঢাকা", "কুমিল্লা", "নারায়ণগঞ্জ", "ময়মনসিংহ"]
THANAS = ["লৌহজং", "শ্রীনগর", "কেরানীগঞ্জ", "দাউদকান্দি", "রূপগঞ্জ"]
MOUZAS = ["কনকসার", "ষোলঘর", "কালিন্দি", "গৌরীপুর", "তারাবো"]

COLUMNS = [
    "খতিয়ান নং",
    "দাগ নং",
    "মালিকের নাম ও অংশীদার",
    "অংশ / হিস্যা",
    "জমির শ্রেণী",
    "বার্ষিক খাজনা",
    "মন্তব্য",
    "দস্তখত",
]

# Base-16 Ana-Ganda fraction components
FRACTIONS = [
    ("১৬ আনা ০ গণ্ডা", {"ana": 16, "ganda": 0, "kora": 0, "kranti": 0}),
    ("৮ আনা ০ গণ্ডা", {"ana": 8, "ganda": 0, "kora": 0, "kranti": 0}),
    ("৪ আনা ০ গণ্ডা", {"ana": 4, "ganda": 0, "kora": 0, "kranti": 0}),
    ("৩ আনা ২ গণ্ডা ১ কড়া", {"ana": 3, "ganda": 2, "kora": 1, "kranti": 0}),
    ("২ আনা ১০ গণ্ডা", {"ana": 2, "ganda": 10, "kora": 0, "kranti": 0}),
    ("১ আনা ৫ গণ্ডা ২ কড়া ১ ক্রান্তি", {"ana": 1, "ganda": 5, "kora": 2, "kranti": 1}),
    ("৫ আনা ৪ গণ্ডা", {"ana": 5, "ganda": 4, "kora": 0, "kranti": 0}),
    ("৬ আনা ৮ গণ্ডা ২ কড়া", {"ana": 6, "ganda": 8, "kora": 2, "kranti": 0}),
    ("১ আনা ১২ গণ্ডা ৩ কড়া", {"ana": 1, "ganda": 12, "kora": 3, "kranti": 0}),
    ("৭ আনা ০ গণ্ডা ১ কড়া", {"ana": 7, "ganda": 0, "kora": 1, "kranti": 0}),
    ("২ আনা ৫ গণ্ডা ০ কড়া ১ ক্রান্তি", {"ana": 2, "ganda": 5, "kora": 0, "kranti": 1}),
]


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_PATHS:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def render_khatian_page(page_idx: int, rng: random.Random) -> Dict[str, Any]:
    width = 1600
    height = 1100
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    title_font = get_font(28)
    sub_font = get_font(20)
    header_font = get_font(18)
    cell_font = get_font(17)

    # Outer border
    draw.rectangle([30, 30, width - 30, height - 30], outline="black", width=3)
    draw.rectangle([36, 36, width - 36, height - 36], outline="black", width=1)

    # Document Header
    district = rng.choice(DISTRICTS)
    thana = rng.choice(THANAS)
    mouza = rng.choice(MOUZAS)
    jl_no = rng.randint(12, 99)
    khatian_base = rng.randint(101, 899)

    title_text = "বাংলাদেশ ফরম নং ৫৪৬৩ / খতিয়ান (স্বত্বলিপি) - আর. এস."
    draw.text((width // 2 - 280, 50), title_text, fill="black", font=title_font)

    meta_text = f"জেলা: {district}  |  থানা/উপজেলা: {thana}  |  মৌজা: {mouza}  |  জে. এল. নং: {jl_no}"
    draw.text((width // 2 - 320, 95), meta_text, fill="black", font=sub_font)

    # Table Geometry
    table_top = 150
    table_bottom = 1020
    table_left = 60
    table_right = width - 60

    # Column Widths (8 columns summing to 1480 px)
    col_widths = [110, 110, 320, 260, 160, 160, 220, 140]
    col_x = [table_left]
    for w in col_widths:
        col_x.append(col_x[-1] + w)

    # Draw Table Outer Rectangle
    draw.rectangle([table_left, table_top, table_right, table_bottom], outline="black", width=2)

    # Header Row Height
    header_height = 60
    header_bottom = table_top + header_height
    draw.line([table_left, header_bottom, table_right, header_bottom], fill="black", width=2)

    # Draw Column Dividers
    for x in col_x[1:-1]:
        draw.line([x, table_top, x, table_bottom], fill="black", width=2)

    # Draw Header Cell Texts
    for c_idx, col_name in enumerate(COLUMNS):
        cx = col_x[c_idx] + 10
        cy = table_top + 18
        draw.text((cx, cy), col_name, fill="black", font=header_font)

    # Number of data rows: 6 to 9 rows
    num_rows = rng.randint(6, 8)
    row_height = (table_bottom - header_bottom) // num_rows

    row_data_records: List[List[str]] = []
    fraction_records: List[Dict[str, Any]] = []

    # Ensure at least one multi-component fraction per page
    multi_fraction_row = rng.randint(0, num_rows - 1)

    for r_idx in range(num_rows):
        y_top = header_bottom + r_idx * row_height
        y_bot = y_top + row_height
        if r_idx < num_rows - 1:
            draw.line([table_left, y_bot, table_right, y_bot], fill="black", width=1)

        k_no = str(khatian_base + r_idx)
        dag_no = str(rng.randint(1001, 4999))
        owner_id = f"OWNER_{page_idx:02d}_{r_idx+1:02d}"

        if r_idx == multi_fraction_row:
            frac_text, frac_components = (
                "৩ আনা ২ গণ্ডা ১ কড়া",
                {"ana": 3, "ganda": 2, "kora": 1, "kranti": 0},
            )
        else:
            frac_text, frac_components = rng.choice(FRACTIONS)

        land_cls = rng.choice(LAND_CLASSES)
        rent = f"{rng.randint(3, 45)} টাকা {rng.choice([0, 25, 50, 75]):02d} পয়সা"
        remark = rng.choice(REMARKS)
        sig = "[সিলমোহর]"

        row_cells = [k_no, dag_no, owner_id, frac_text, land_cls, rent, remark, sig]
        row_data_records.append(row_cells)
        fraction_records.append(
            {
                "row_index": r_idx,
                "cell_text": frac_text,
                "components": frac_components,
            }
        )

        for c_idx, cell_value in enumerate(row_cells):
            cx = col_x[c_idx] + 12
            cy = y_top + row_height // 2 - 12
            draw.text((cx, cy), cell_value, fill="black", font=cell_font)

    # Save PNG
    file_name = f"khatian_synthetic_{page_idx:02d}.png"
    out_path = OUTPUT_DIR / file_name
    img.save(out_path, format="PNG")
    sha = compute_sha256(out_path)

    # Build Ground Truth HTML / Table Tree
    html_tree = (
        "<table>\n  <thead>\n    <tr>\n"
        + "".join(f"      <th>{col}</th>\n" for col in COLUMNS)
        + "    </tr>\n  </thead>\n  <tbody>\n"
    )
    for row in row_data_records:
        html_tree += (
            "    <tr>\n" + "".join(f"      <td>{val}</td>\n" for val in row) + "    </tr>\n"
        )
    html_tree += "  </tbody>\n</table>"

    return {
        "page_id": f"khatian_synthetic_{page_idx:02d}",
        "file_name": file_name,
        "relative_path": f"khatian_synthetic/{file_name}",
        "sha256": sha,
        "district": district,
        "thana": thana,
        "mouza": mouza,
        "jl_no": jl_no,
        "columns": COLUMNS,
        "num_rows": num_rows,
        "row_data": row_data_records,
        "fraction_components": fraction_records,
        "table_tree_html": html_tree,
    }


def generate_all_synthetic_khatians() -> List[Dict[str, Any]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    records: List[Dict[str, Any]] = []
    logger.info("Generating 15 synthetic RS Khatian certified land record pages...")

    for page_idx in range(1, 16):
        rec = render_khatian_page(page_idx, rng)
        records.append(rec)
        logger.info(
            "Generated %s (rows=%d, sha=%s...)",
            rec["file_name"],
            rec["num_rows"],
            rec["sha256"][:12],
        )

    with open(GROUND_TRUTH_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    logger.info("Saved ground truth JSON to %s", GROUND_TRUTH_FILE)

    # Write README
    readme_content = f"""# Synthetic RS Khatian Land Record Secondary Benchmark (15 Pages)

- **Dataset Type:** Programmatic Synthetic Land Records (Secondary Evaluation)
- **Format:** Department of Land Records and Surveys (DLRS) 8-column RS Khatian format
- **Generation Seed:** {SEED}
- **Fraction System:** Authentic Bengali base-16 fraction glyphs (আনা, গণ্ডা, কড়া, ক্রান্তি)
- **PII Mitigation:** All owner names replaced with synthetic alphanumeric identifiers (`OWNER_XX_YY`)
- **Total Pages:** 15 high-resolution PNG pages
- **Ground Truth:** Exact cell matrices, table trees, and fraction decompositions recorded in `ground_truth.json`

---

## Column Specification (8 Columns)
1. `খতিয়ান নং` (Khatian No.)
2. `দাগ নং` (Dag No.)
3. `মালিকের নাম ও অংশীদার` (Owner Synthetic ID)
4. `অংশ / হিস্যা` (Ana-Ganda-Kora-Kranti fraction glyphs)
5. `জমির শ্রেণী` (Land Class: নাল, ভিটি, ধানী, বাগান, পুকুর, etc.)
6. `বার্ষিক খাজনা` (Annual Rent)
7. `মন্তব্য` (Remarks: দখলীয়, রেকর্ডীয়, ইত্যাদি)
8. `দস্তখত` (Signature placeholder)

---

## Manifest (SHA-256)

| Page ID | File Name | Rows | Multi-Component Fraction Sample | SHA-256 Checksum |
| :--- | :--- | :--- | :--- | :--- |
"""
    for rec in records:
        sample_frac = rec["fraction_components"][0]["cell_text"]
        readme_content += (
            f"| `{rec['page_id']}` | `{rec['file_name']}` | {rec['num_rows']} | "
            f"`{sample_frac}` | `{rec['sha256']}` |\n"
        )

    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write(readme_content)
    logger.info("Saved synthetic Khatian README to %s", README_FILE)

    return records


if __name__ == "__main__":
    generate_all_synthetic_khatians()
