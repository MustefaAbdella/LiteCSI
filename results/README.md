# Results

This directory is the repository-facing location for LiteCSI result
documentation. Generated experiment outputs remain outside Git.

## Persistent storage

Machine-readable results and generated figures should be stored under:

    /content/drive/MyDrive/LiteCSI/results

## Required result metadata

Every result record should include:

- experiment identifier;
- Git commit and configuration;
- model variant and checkpoint;
- scenario, split, and normalization identifier;
- compression ratio and latent dimension;
- bit depth and exact feedback bits when quantized;
- random seed;
- linear NMSE and NMSE in dB;
- encoder, decoder, and total complexity when measured;
- hardware and software environment.

## Reproducibility rules

Tables and figures must be generated from saved machine-readable result
records rather than manually copied values.

Validation and test outputs must be labeled separately. Development runs
must not overwrite frozen test results.

Large JSON, CSV, figure, log, and profiler outputs remain ignored unless
a specific final release policy later approves selected artifacts.

Only this README is tracked in Git.
