"""Delta: turning a correspondence into typed, located, confidence-scored changes."""

from delta.engine import DeltaEngine
from delta.model import Delta, DeltaEntry
from delta.types import ChangeType

__all__ = ["ChangeType", "Delta", "DeltaEngine", "DeltaEntry"]
