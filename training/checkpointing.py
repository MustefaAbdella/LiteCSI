"""Training checkpoint persistence and restoration.

Planned components
------------------
save_checkpoint
    Saves a complete resumable training state.

load_checkpoint
    Restores and validates a saved training state.

Frozen checkpoint contents
--------------------------
Model state.
Optimizer state.
Scheduler state.
Automatic mixed-precision scaler state when used.
Epoch and global step.
Best validation linear NMSE.
Configuration and configuration hash.
Model variant and training stage.
Dataset, split, and normalization identifiers.
Random seed, Git commit, and environment identifier.

Checkpoint selection uses validation data only.

No implementation is added until serialization and restoration tests
are approved.
"""
