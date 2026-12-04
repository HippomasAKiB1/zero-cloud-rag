"""Package anonymized ACM TALLIP manuscript submission bundle.

Creates paper/tallip_submission.zip containing:
  - paper/tallip_main.pdf
  - paper/tallip_main.tex
  - paper/references.bib
  - paper/figures/*
  - paper/tables/*
"""

from __future__ import annotations

import logging
from pathlib import Path
import zipfile

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("package_submission")


def package_submission() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    paper_dir = repo_root / "paper"
    out_zip = paper_dir / "tallip_submission.zip"

    required_files = [
        paper_dir / "tallip_main.pdf",
        paper_dir / "tallip_main.tex",
        paper_dir / "references.bib",
    ]
    for rf in required_files:
        if not rf.exists():
            raise FileNotFoundError(f"Missing required submission file: {rf}")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rf in required_files:
            arcname = rf.relative_to(repo_root).as_posix()
            zf.write(rf, arcname)
            logger.info("Added %s", arcname)

        for subdir_name in ("figures", "tables"):
            subdir = paper_dir / subdir_name
            if subdir.exists():
                for item in sorted(subdir.rglob("*")):
                    if item.is_file() and item.suffix.lower() in {".pdf", ".tex", ".png"}:
                        arcname = item.relative_to(repo_root).as_posix()
                        zf.write(item, arcname)
                        logger.info("Added %s", arcname)

    logger.info("Submission bundle created: %s (%d bytes)", out_zip, out_zip.stat().st_size)
    return out_zip


if __name__ == "__main__":
    package_submission()
