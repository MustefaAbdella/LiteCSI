# LiteCSI

LiteCSI is a lightweight neural network for massive-MIMO CSI
compression and reconstruction using COST2100.

Only implemented components are kept in the repository.

## Structure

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

## Current implementation

- COST2100 loading and channel-wise standardization
- CRNet-Published and CRNet-Control
- Physical-domain sample-wise NMSE
- Warm-up and cosine learning-rate scheduling
- Best/last checkpoints and training resume

## Dataset

The external dataset must contain:

    COST2100/
    ├── indoor/
    │   ├── DATA_Htrainin.mat
    │   ├── DATA_Hvalin.mat
    │   └── DATA_Htestin.mat
    ├── outdoor/
    │   ├── DATA_Htrainout.mat
    │   ├── DATA_Hvalout.mat
    │   └── DATA_Htestout.mat
    └── metadata/
        └── normalization_stats.json

Datasets and outputs are not stored in this repository.

## Installation

    pip install -r requirements.txt

## Runtime paths

Set:

    LITECSI_COST2100_ROOT=/path/to/COST2100
    LITECSI_OUTPUT_ROOT=/path/to/persistent/output

Colab paths should point to Google Drive.

## Training

Experiment settings are visible at the top of `train.py`.

Start training:

    python train.py

Resume training:

    python train.py --resume /path/to/last.pth

Only the training and validation splits are used during training.
The test split is reserved for final evaluation.

## Tests

    pytest -q
