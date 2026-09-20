# LiteCSI

This repository contains DCANet model variants for neural CSI feedback
using the COST2100 dataset.

## Models

- `dcanet`: the primary architecture with a nonlinear 5x5-headed
  asymmetric-dilated encoder frontend.
- `dcanet_baseline1`: the frozen full-query-GSA baseline with its
  original frontend retained for checkpoint compatibility.

## Repository structure

```text
LiteCSI/
├── README.md
├── requirements.txt
├── data.py
├── evaluate.py
├── train.py
├── models/
│   ├── __init__.py
│   ├── dcanet.py
│   └── dcanet_baseline1.py
└── tests/
    ├── test_core.py
    ├── test_dcanet.py
    └── test_dcanet_baseline1.py
```

## Data protocol

COST2100 tensors are loaded in their preprocessed `[0,1]` range with
shape `2 x 32 x 32`. No channel-wise standardization is applied.

| Split | Samples |
|---|---:|
| Training | 100,000 |
| Validation | 30,000 |
| Test | 20,000 |

The test split is not used during training or checkpoint selection.

## Compression ratios

| Compression ratio | Reduction | Latent dimension |
|---|---:|---:|
| 1/4 | 4 | 512 |
| 1/8 | 8 | 256 |
| 1/16 | 16 | 128 |
| 1/32 | 32 | 64 |
| 1/64 | 64 | 32 |

## Training

```python
from train import train

result = train(
    data_root="/path/to/COST2100",
    output_root="/path/to/output",
    model_name="dcanet",
    scenario="indoor",
    reduction=16,
    experiment_name="nonlinear_head5x5",
    resume=True,
)
```

Use a new experiment name for the modified primary model. Its frontend
is not compatible with checkpoints created by the earlier architecture.

Validation NMSE selects `best.pth`. The latest optimization state is
stored in `last.pth` for safe resume.

## Evaluation

Before NMSE calculation, `0.5` is subtracted from the reconstruction
and target. Per-sample linear NMSE values are averaged before conversion
to decibels.

## Tests

```bash
python -m pytest -q
```
