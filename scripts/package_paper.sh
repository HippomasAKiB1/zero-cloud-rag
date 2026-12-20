#!/usr/bin/env bash
# Build the paper in an empty folder and pack it: journal package (PDFs + source) and arXiv source package.
# Usage: bash scripts/package_paper.sh OUTDIR   (OUTDIR must not exist yet)
set -euo pipefail
SRC="$(cd "$(dirname "$0")/../paper_vjai_v2" && pwd)"; OUT="${1:?output folder}"
[ -e "$OUT" ] && { echo "$OUT exists; choose a new folder" >&2; exit 1; }
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"

build() {  # $1 = folder with main.tex and supplement.tex
  cd "$1"
  xelatex -recorder -interaction=nonstopmode -halt-on-error main.tex >/dev/null; bibtex main >/dev/null
  xelatex -interaction=nonstopmode main.tex >/dev/null; xelatex -recorder -interaction=nonstopmode main.tex >/dev/null
  xelatex -interaction=nonstopmode -halt-on-error supplement.tex >/dev/null; xelatex -recorder -interaction=nonstopmode supplement.tex >/dev/null
  if grep -nE "^!|undefined|multiply defined|Overfull" main.log supplement.log; then echo "build problem in $1" >&2; exit 1; fi
}
used() {  # files of the folder that the two documents read, without build products
  tr -d '\r' < <(cat main.fls supplement.fls) | sed -n 's/^INPUT //p' | tr '\\' '/' | sed 's#^\./##' | grep -v '^/\|^[A-Za-z]:' | grep -vE '\.(aux|out|toc)$' | sort -u
}

cp -r "$SRC" "$OUT/tree"; build "$OUT/tree"
mkdir "$OUT/journal_source"; { used; echo lit/references_verified.bib; } | while read -r f; do mkdir -p "$OUT/journal_source/$(dirname "$f")"; cp "$f" "$OUT/journal_source/$f"; done

cp -r "$OUT/journal_source" "$OUT/arxiv_source"; cd "$OUT/arxiv_source"
cp "$SRC/config/arxiv.tex" config/; sed -i 's#^\\input{config/layout.tex}#&\n\\input{config/arxiv.tex}#' main.tex
grep -q 'config/arxiv.tex' main.tex
rm -f assets/logos/eaut_logo.png main.bbl

# Second build from the packed files alone: this is the test that nothing is missing.
for k in journal arxiv; do
  cp -r "$OUT/${k}_source" "$OUT/${k}_build"; build "$OUT/${k}_build"
  cp main.bbl "$OUT/${k}_source/"; cp main.pdf "$OUT/${k}_main.pdf"; cp supplement.pdf "$OUT/${k}_supplement.pdf"
done
# arXiv takes one main document, so the supplement goes in as an ancillary PDF.
rm "$OUT/arxiv_source/supplement.tex"; mkdir "$OUT/arxiv_source/anc"; cp "$OUT/arxiv_supplement.pdf" "$OUT/arxiv_source/anc/supplement.pdf"
tar -C "$OUT/arxiv_source" -czf "$OUT/arxiv.tar.gz" .
python -c "import shutil,sys; shutil.make_archive(sys.argv[1],'zip',sys.argv[2])" "$OUT/journal_source" "$OUT/journal_source"
cd "$OUT"; sha256sum ./*.pdf ./*.zip ./*.tar.gz | tee SHA256SUMS
