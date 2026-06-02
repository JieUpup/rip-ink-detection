#!/usr/bin/env bash
# Full pipeline — run after `pip install -r requirements.txt`
set -e
TAG="${1:-run1}"
EPOCHS="${2:-40}"

echo "=== Tag: $TAG  Epochs: $EPOCHS ==="

cd "$(dirname "$0")"
export PYTHONPATH=src

python src/sparsity.py --tag "$TAG"

for variant in max mean learnedlinear; do
    python src/train.py --variant "$variant" --epochs "$EPOCHS" --tag "$TAG"
done

python src/evaluate.py --tag "$TAG"
python src/analyze.py  --tag "$TAG"
python src/plot.py     --tag "$TAG"

echo ""
echo "=== Done ==="
echo "Figures: results/$TAG/figures/"
echo "Numbers: results/$TAG/rip_results.json"
