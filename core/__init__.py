"""Core application models and state adapters.

This package is intentionally lightweight during the refactor.  It gives the
existing widget app typed names for important concepts without changing runtime
behavior yet.
"""

from .models import (
    AnalysisConfig,
    AnalysisResult,
    AppStateSnapshot,
    ClusterState,
    DatasetState,
    DespikeState,
    MaskObject,
    PreparedInput,
)

__all__ = [
    "AnalysisConfig",
    "AnalysisResult",
    "AppStateSnapshot",
    "ClusterState",
    "DatasetState",
    "DespikeState",
    "MaskObject",
    "PreparedInput",
]
