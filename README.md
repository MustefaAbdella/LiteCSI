# LiteCSI

LiteCSI is a compact research implementation for neural CSI feedback
using the COST2100 dataset.

The retained comparison models are CRNet, CsiNet, and the proposed
LiteCSI architecture. CRNet is implemented first.

## Repository structure

    LiteCSI/
    ├── README.md
    ├── requirements.txt
    ├── data.py
    ├── models.py
    ├── train.py
    ├── evaluate.py
    └── tests/
        └── test_litecsi.py

`quantize.py` will be added only when quantization begins.

## Data protocol

COST2100 tensors are loaded directly in their original `[0,1]` range.
No channel-wise standardization is applied.

| Split | Samples |
|---|---:|
| Training | 100,000 |
| Validation | 30,000 |
| Test | 20,000 |

The test split is never used during training or checkpoint selection.

## CRNet protocol

CRNet uses its published sigmoid output and mean squared error loss.

| Compression ratio | Reduction | Latent dimension |
|---|---:|---:|
| 1/4 | 4 | 512 |
| 1/8 | 8 | 256 |
| 1/16 | 16 | 128 |
| 1/32 | 32 | 64 |
| 1/64 | 64 | 32 |

Validation NMSE selects `best.pth`. The latest training state is stored
in `last.pth` for safe resume.

## NMSE evaluation

Before NMSE calculation, `0.5` is subtracted from the reconstruction
and target. Per-sample linear NMSE values are averaged before conversion
to decibels.

## Training

    from train import train

    result = train(
        data_root="/path/to/COST2100",
        output_root="/path/to/LiteCSI-output",
        scenario="indoor",
        reduction=16,
    )

Checkpoints are stored under:

    checkpoints/crnet/indoor_cr16_seed1/

## Tests

Run:

    python -m pytest -q

The three tests cover raw data loading, all CRNet compression ratios,
backpropagation, centered NMSE, and checkpoint save/resume.
