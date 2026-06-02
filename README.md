# RIP-Guided Z-Axis Aggregation for Ink Detection

Server-side codebase for the final project of *Information Sensing*.
Reframes the Z-axis aggregation step of the Vesuvius ink-detection
pipeline as a compressed-sensing measurement Φ, and tests whether the
Restricted Isometry Property (RIP) constant δₖ predicts downstream IoU.

## Project layout

```
rip_ink_detection/
├── README.md
├── requirements.txt
├── src/
│   ├── data.py          # VolumetricDataset + segment loader
│   ├── models.py        # MaxAgg / MeanAgg / LearnedLinearAgg + UNet2D + InkDetector
│   ├── rip.py           # δ̂_k Monte-Carlo estimator (linear + non-linear proxy)
│   ├── sparsity.py      # k-sparsity diagnostic for ink-bearing Z-columns
│   ├── train.py         # CLI training entry point
│   ├── evaluate.py      # Tile-stitched prediction + IoU
│   ├── analyze.py       # Compute δ̂_k for trained checkpoints, dump JSON
│   └── plot.py          # All poster figures from the JSON outputs
├── configs/
│   └── default.yaml     # All hyperparameters in one place
└── results/             # checkpoints/, logs/, figures/ (gitignored)
```

## Typical workflow (1-week sprint)

```bash
# Day 1 — environment + smoke test
pip install -r requirements.txt
python src/train.py --variant max --epochs 2 --tag smoke   # ≈ 2 min, verify pipeline

# Day 2 — full training, all three variants
python src/train.py --variant max            --epochs 40 --tag run1
python src/train.py --variant mean           --epochs 40 --tag run1
python src/train.py --variant learnedlinear  --epochs 40 --tag run1

# Day 3-4 — analysis
python src/sparsity.py --tag run1
python src/analyze.py --tag run1     # writes results/run1/rip_results.json
python src/plot.py    --tag run1     # writes results/run1/figures/*.pdf
```

## Hardware

- Single A100 / V100 / 3090: ~20 min / variant, ~1 h total
- Disk: ~30 GB for the first-time download of the segment

## Code design

The contribution lives in `models.py`: three Z-aggregation `nn.Module`s
share a common interface (`forward` + `get_phi`), and the downstream
`UNet2D` is identical. Any IoU difference is attributable to the
aggregation operator alone.
