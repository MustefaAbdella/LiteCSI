"""DCANet model variants for CSI feedback."""

from .dcanet import DCANet
from .dcanet_baseline1 import DCANetBaseline1

__all__ = [
    "DCANet",
    "DCANetBaseline1",
]
