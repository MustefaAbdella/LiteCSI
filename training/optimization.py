"""Optimizer and learning-rate schedule construction.

Planned components
------------------
build_optimizer
    Constructs the approved Adam optimizer from explicit settings.

build_lr_scheduler
    Constructs the approved linear warm-up plus cosine-decay schedule.

Frozen defaults
---------------
Continuous Adam betas: (0.9, 0.999).
Adam epsilon: 1e-8.
Continuous warm-up: 5e-5 to 1e-3 over 30 epochs.
Continuous cosine floor: 5e-6.
QAT warm-up: five epochs to 1e-4.
QAT cosine floor: 1e-6.

All settings must remain configuration-driven and recorded.

No implementation is added until schedule semantics and tests are
approved.
"""
