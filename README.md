# LiteCSI

Deep learning-based CSI feedback using DCANet and ADCANet
on the COST2100 dataset.

## Models

- `DCANet`: the primary model with a nonlinear asymmetric-dilated
  encoder frontend and a hybrid CNN-attention decoder.
- `ADCANet`: an encoder ablation using an STNet-style frontend
  and a raw-input residual connection. It retains the DCANet decoder.

## Repository structure

| Path | Purpose |
|---|---|
| `models/dcanet.py` | DCANet architecture and shared components |
| `models/adcanet.py` | ADCANet architecture |
| `models/__init__.py` | DCANet and ADCANet exports |
| `data.py` | Shared COST2100 dataset loader |
| `train.py` | DCANet training |
| `train_adcanet.py` | ADCANet training |
| `evaluate.py` | DCANet evaluation utilities |
| `evaluate_adcanet.py` | ADCANet evaluation utilities |
| `tests/test_core.py` | Shared data, metric, and checkpoint tests |
| `tests/test_dcanet.py` | DCANet tests |
| `tests/test_adcanet.py` | ADCANet tests |
| `requirements.txt` | Dependencies |

## Data protocol

COST2100 samples are loaded in their preprocessed `[0,1]` range
with shape `(2,32,32)`, stacking real and imaginary components.
No channel-wise standardization is applied.

| Split | Samples per scenario |
|---|---:|
| Training | 100,000 |
| Validation | 30,000 |
| Test | 20,000 |

Both indoor and outdoor scenarios are supported.
The test split is excluded from training and checkpoint selection.

## Compression ratios

| Compression ratio | Reduction | Latent dimension |
|---|---:|---:|
| 1/4 | 4 | 512 |
| 1/8 | 8 | 256 |
| 1/16 | 16 | 128 |
| 1/32 | 32 | 64 |
| 1/64 | 64 | 32 |

## Training entry points

For DCANet:

```python
from train import train

result = train(
    data_root="/path/to/COST2100",
    output_root="/path/to/output",
    model_name="dcanet",
    scenario="outdoor",  # Use "indoor" for indoor experiments.
    reduction=8,         # Supported: 4, 8, 16, 32, 64.
    seed=1,
    epochs=2500,
    batch_size=200,
    num_workers=0,
    peak_lr=2.0e-3,
    minimum_lr=5.0e-5,
    warmup_epochs=30,
    schedule="warmup_cosine",
    adam_betas=(0.9, 0.999),
    initialization="xavier_uniform",
    experiment_name="primary",
    resume=True,
)
```

For ADCANet:

```python
from train_adcanet import train as train_adcanet

result = train_adcanet(
    data_root="/path/to/COST2100",
    output_root="/path/to/output",
    scenario="indoor",
    reduction=16,
    experiment_name="stnet_frontend_ablation",
    resume=True,
)
```

The DCANet experimental protocol explicitly requests Xavier uniform
initialization for both indoor and outdoor scenarios, as shown above.
The DCANet function default remains unchanged; pass the initialization
argument explicitly.

The ADCANet trainer defaults to Xavier uniform. Both trainers apply
their Xavier initialization helper to Conv2d and Linear layers.
ConvTranspose2d and normalization layers retain their constructor
initialization; DCANet PReLU slopes are initialized to 0.3.

Validation NMSE selects `best.pth`. The latest training state
is saved in `last.pth` for resumption. Resuming requires matching
checkpoint settings and a compatible architecture.

Preserve the original experiment settings when resuming.
Use a distinct experiment name for a new architecture or protocol.

## Evaluation

The NMSE denominator uses ground-truth CSI centered by subtracting
`0.5`. Linear per-sample NMSE values are averaged before conversion
to decibels.

## Tests

```bash
python -m pytest -q
```
