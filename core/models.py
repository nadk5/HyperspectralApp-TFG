"""Typed domain models for the hyperspectral application.

These dataclasses are deliberately dependency-light: array-like values are typed
as ``Any`` so importing the core package does not require NumPy, pandas, or
matplotlib. They are used as adapters around the shared ``APP_STATE``
dictionary and can later become the primary state model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(slots=True)
class DatasetState:
    """Loaded dataset and display-ready image state."""

    cube_data: Any = None
    corrected_cube_data: Any = None
    waves: Any = None
    false_rgb: Any = None
    raw_file_path: str | None = None
    project_name: str | None = None
    spectra_mode: str = "raw"


@dataclass(slots=True)
class MaskObject:
    """A binary region mask plus the metadata needed to reuse it."""

    name: str | None = None
    project_name: str | None = None
    mask: Any = None
    mode: str = "original"
    source: str = "manual"
    path: str | None = None
    is_dirty: bool = False
    provenance: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PreparedInput:
    """The current analysis-ready input derived from dataset, mask, and tools."""

    cube_data: Any = None
    mask: Any = None
    spectra_source: str = "raw"
    target_mode: str = "mask"
    mask_name: str | None = None
    cluster_ids: tuple[int, ...] = ()
    description: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DespikeState:
    """Spike detection and correction state."""

    spike_outlier_df: Any = None
    correction_df: Any = None
    robust_z: float | None = None
    corrected_cube_data: Any = None
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ClusterState:
    """Cluster labels, visibility, naming, colors, and operation history."""

    label_map: Any = None
    roi_mask: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    names: Mapping[int, str] = field(default_factory=dict)
    colors: Mapping[int, str] = field(default_factory=dict)
    selected_ids: tuple[int, ...] = ()
    visible_ids: tuple[int, ...] = ()
    analysis_ids: tuple[int, ...] = ()
    history: tuple[Mapping[str, Any], ...] = ()
    mean_spectra: Mapping[int, Any] | None = None
    mode_spectra: Mapping[int, Any] | None = None


@dataclass(slots=True)
class AnalysisConfig:
    """Configuration used to run analyses on a prepared input."""

    selected_analyses: tuple[str, ...] = ()
    spectra_source: str = "raw"
    target_mode: str = "mask"
    area_mode: str | None = None
    region_config: Mapping[str, Any] = field(default_factory=dict)
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AnalysisResult:
    """Structured analysis output and saved artifact references."""

    run_id: str | None = None
    result: Mapping[str, Any] = field(default_factory=dict)
    context: Mapping[str, Any] = field(default_factory=dict)
    saved_dir: str | None = None
    report_path: str | None = None
    is_saved: bool = False


@dataclass(slots=True)
class AppStateSnapshot:
    """Read-only conceptual snapshot of the current app state."""

    dataset: DatasetState
    active_mask: MaskObject
    prepared_input: PreparedInput
    despike: DespikeState
    clustering: ClusterState
    analysis: AnalysisResult
    workflow_mode: str = "new"
    review_item_kind: str | None = None
