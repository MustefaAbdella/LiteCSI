# Checkpoints

This directory is the repository-facing location for LiteCSI checkpoint
metadata and documentation.

Model checkpoint files are generated artifacts and must not be committed
to Git. The repository `.gitignore` excludes `.pt`, `.pth`, and `.ckpt`
files.

## Persistent storage

Final and resumable checkpoints should be stored persistently under:

    /content/drive/MyDrive/LiteCSI/checkpoints

Configuration files should use symbolic or runtime-resolved paths rather
than personal absolute paths embedded in Python source.

## Required checkpoint contents

A resumable checkpoint should record:

- model state;
- optimizer and scheduler state;
- AMP scaler state when used;
- epoch and global step;
- best validation linear NMSE;
- model variant and training stage;
- configuration and configuration hash;
- dataset, split, and normalization identifiers;
- random seed, Git commit, and environment identifier.

## Naming convention

Use filenames that identify the scenario, model, compression ratio,
stage, and seed. For example:

    indoor_litecsi_ssa_gc_ms_cr16_continuous_seed1_best.pth
    indoor_litecsi_qat_cr16_b4_seed1_best.pth

Development checkpoints must not overwrite frozen final checkpoints.

Only this README is tracked in Git.
