#!/usr/bin/env bash
# Compile the Gabriel theory manual to PDF. Requires a TeX distribution (latexmk + pdflatex).
set -euo pipefail
cd "$(dirname "$0")/../docs/math"
if command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf theory.tex
else
  pdflatex theory.tex && pdflatex theory.tex   # twice for the table of contents
fi
echo "[gabriel] Wrote docs/math/theory.pdf"
