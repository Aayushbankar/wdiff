#!/bin/bash
# Build script for wdiff seminar paper PDF
# Run from: /mnt/work/projects/wdiff/docs/seminar_2026_12_27/paper/

set -e

echo "=== Building wdiff Seminar Paper PDF ==="

# Check if figures exist
echo "Checking figures..."
for fig in fig1_ladder fig2_taxonomy fig3_outliers fig4_runtime fig5_lens fig6_comparison fig7_architecture; do
    if [ -f "figures/${fig}.pdf" ] || [ -f "figures/${fig}.svg" ] || [ -f "figures/${fig}.png" ]; then
        echo "  ✓ $fig found"
    else
        echo "  ✗ $fig MISSING - run generate_figures.py first"
        exit 1
    fi
done

# Convert SVG to PDF for LaTeX (if using SVG)
echo "Converting SVG figures to PDF..."
for fig in fig1_ladder fig2_taxonomy fig3_outliers fig4_runtime fig5_lens fig6_comparison fig7_architecture; do
    if [ -f "figures/${fig}.svg" ]; then
        inkscape "figures/${fig}.svg" --export-type=pdf --export-filename="figures/${fig}.pdf" 2>/dev/null || \
        rsvg-convert -f pdf -o "figures/${fig}.pdf" "figures/${fig}.svg" 2>/dev/null || \
        echo "  Warning: Could not convert ${fig}.svg to PDF (inkscape/rsvg-convert not found)"
    fi
done

# Compile LaTeX
echo "Compiling LaTeX..."
xelatex -interaction=nonstopmode -halt-on-error paper.tex
xelatex -interaction=nonstopmode -halt-on-error paper.tex  # Second pass for references

# Check output
if [ -f "paper.pdf" ]; then
    echo "✓ PDF generated: paper.pdf"
    ls -lh paper.pdf
else
    echo "✗ PDF generation failed"
    exit 1
fi

# Verify page count
pages=$(pdfinfo paper.pdf 2>/dev/null | grep Pages | awk '{print $2}')
if [ ! -z "$pages" ]; then
    echo "Pages: $pages"
    if [ "$pages" -gt 8 ]; then
        echo "WARNING: Paper exceeds 8 pages ($pages pages)"
    elif [ "$pages" -gt 6 ]; then
        echo "NOTE: Paper is $pages pages (target: 6, max: 8)"
    else
        echo "✓ Page count OK ($pages pages)"
    fi
fi

echo "=== Build complete ==="
echo "Output: paper.pdf"