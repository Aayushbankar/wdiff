#!/bin/bash
# Build script for wdiff seminar paper PDF
# Run from: /mnt/work/projects/wdiff/docs/seminar_2026_12_27/paper/

set -e

echo "=== Building wdiff Paper PDF ==="

REQUIRED_FIGS=(
    "fig2_rmt_bbp"
    "fig_rmt_heteroscedastic"
    "fig_synthetic_recovery_and_ablation"
    "fig3_layerwise_sft"
    "fig4_ladder_taxonomy"
    "fig5_rope_resource"
    "fig6_scale_runtime"
    "fig7_triplet_crossdomain"
    "fig_taxonomy_heatmaps"
)

echo "Checking figures..."
for fig in "${REQUIRED_FIGS[@]}"; do
    if [ -f "figures/${fig}.pdf" ] || [ -f "figures/${fig}.png" ]; then
        echo "  ✓ $fig found"
    else
        echo "  ✗ $fig MISSING - run generate_figures.py first"
        exit 1
    fi
done

echo "Compiling LaTeX (2 passes)..."
xelatex -interaction=nonstopmode -halt-on-error paper.tex
xelatex -interaction=nonstopmode -halt-on-error paper.tex

if [ ! -f "paper.pdf" ]; then
    echo "✗ PDF generation failed"
    exit 1
fi

if grep -qE "LaTeX Warning: Reference|LaTeX Warning: Citation|There were undefined references" paper.log; then
    echo "✗ Undefined references or citations found in paper.log"
    grep -E "LaTeX Warning: Reference|LaTeX Warning: Citation|There were undefined references" paper.log
    exit 1
fi

echo "✓ PDF generated: paper.pdf"
ls -lh paper.pdf

pages=$(pdfinfo paper.pdf 2>/dev/null | awk '/^Pages:/ {print $2}')
if [ -n "$pages" ]; then
    echo "Pages: $pages"
fi

echo "=== Build complete ==="
