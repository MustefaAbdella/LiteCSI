"""Reusable training and validation epoch engine.

Planned components
------------------
train_one_epoch
    Runs one optimization epoch and returns sample-weighted statistics.

validate_one_epoch
    Runs one validation epoch without gradient tracking.

Frozen responsibilities
-----------------------
Move batches to the configured device.
Use automatic mixed precision only when explicitly configured.
Perform forward, loss, backward, optimizer, and scheduler operations.
Support gradient clipping only when explicitly configured.
Accumulate metrics by sample count, not by unweighted batch average.
Expose no test-set evaluation path.

This module does not build datasets, models, optimizers, schedules,
checkpoints, or experiment configurations.

No implementation is added until interfaces and tests are approved.
"""
