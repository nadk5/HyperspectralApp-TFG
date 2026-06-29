"""Read-only active-object adapter for toolbox panels.

``APP_STATE`` remains the mutable source of truth. This
adapter gives UI panels a single, explicit way to ask "what object am I acting
on right now?" without reaching into scattered state keys.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

from core.models import AnalysisResult, AppStateSnapshot, ClusterState, DatasetState, MaskObject, PreparedInput
from core.state import app_state_snapshot


def _shape_label(value: Any) -> str:
    shape = getattr(value, "shape", None)
    return " x ".join(str(part) for part in shape) if shape else "not loaded"


def _pixel_count(mask: Any) -> int | None:
    if mask is None:
        return None
    try:
        return int(mask.sum())
    except Exception:
        return None


class ActiveContext:
    """Read-only view of the current active dataset, mask, preparation, and results."""

    def __init__(self, app_state: MutableMapping[str, Any]):
        self._app_state = app_state

    @property
    def app_state(self) -> MutableMapping[str, Any]:
        return self._app_state

    @property
    def snapshot(self) -> AppStateSnapshot:
        return app_state_snapshot(self._app_state)

    @property
    def dataset(self) -> DatasetState:
        return self.snapshot.dataset

    @property
    def mask(self) -> MaskObject:
        return self.snapshot.active_mask

    @property
    def prepared_input(self) -> PreparedInput:
        return self.snapshot.prepared_input

    @property
    def clustering(self) -> ClusterState:
        return self.snapshot.clustering

    @property
    def analysis(self) -> AnalysisResult:
        return self.snapshot.analysis

    @property
    def workflow_mode(self) -> str:
        return self._app_state.get("workflow_mode", "new")

    @property
    def review_item_kind(self) -> str | None:
        return self._app_state.get("review_item_kind")

    @property
    def has_dataset(self) -> bool:
        if self.workflow_mode == "review_analysis":
            return False
        return self._app_state.get("cube_data") is not None and self._app_state.get("waves") is not None

    @property
    def has_mask(self) -> bool:
        if self.workflow_mode == "review_analysis":
            return False
        return self._active_mask_array() is not None

    @property
    def has_prepared_input(self) -> bool:
        if self.workflow_mode == "review_analysis":
            return False
        return self.has_dataset and self._prepared_mask_array() is not None

    @property
    def has_clustering(self) -> bool:
        if self.workflow_mode == "review_analysis":
            return False
        return self._app_state.get("cluster_state") is not None and self._app_state.get("cluster_label_map") is not None

    @property
    def has_results(self) -> bool:
        return bool(self._app_state.get("results_ready")) and self._app_state.get("current_analysis_result") is not None

    @property
    def active_dataset_label(self) -> str:
        if self.workflow_mode == "review_analysis":
            return "No active workflow dataset"
        if not self.has_dataset:
            return "No dataset loaded"
        project = self._app_state.get("current_project")
        raw_path = self._app_state.get("raw_file_path")
        if project:
            source = f"Project: {project}"
        elif raw_path:
            source = f"Raw dataset: {raw_path}"
        else:
            source = "Loaded dataset"
        return f"{source} ({_shape_label(self._app_state.get('cube_data'))})"

    @property
    def active_mask_label(self) -> str:
        if self.workflow_mode == "review_analysis":
            return "No active mask"
        if self._uses_whole_image():
            mask = self._full_image_mask_proxy()
            pixels = _pixel_count(mask)
            return f"Whole image ({pixels} px)" if pixels is not None else "Whole image"
        mask = self._active_mask_array()
        if mask is None:
            return "No active mask"
        name = self._app_state.get("current_mask_name") or "Unsaved mask"
        mode = self._app_state.get("active_mask_mode", "original")
        dirty = "unsaved changes" if self._app_state.get("mask_dirty") else "saved/current"
        pixels = _pixel_count(mask)
        pixel_text = f", {pixels} px" if pixels is not None else ""
        return f"{name} ({mode}, {dirty}{pixel_text})"

    @property
    def active_prepared_input_label(self) -> str:
        if self.workflow_mode == "review_analysis":
            return "No prepared input"
        if not self.has_prepared_input:
            return "No prepared input"
        source = "Corrected cube" if self._app_state.get("spectra_mode") == "corrected" else "Raw cube"
        mask = self._prepared_mask_array()
        pixels = _pixel_count(mask)
        if self.has_clustering:
            cluster_ids = self._app_state.get("analysis_cluster_ids") or self._app_state.get("visible_cluster_ids") or []
            cluster_text = f"selected clusters {', '.join(str(v) for v in cluster_ids) or 'none'}"
        else:
            cluster_text = "active mask"
        pixel_text = f", {pixels} px" if pixels is not None else ""
        return f"{source} on {cluster_text}{pixel_text}"

    @property
    def active_clustering_label(self) -> str:
        if self.workflow_mode == "review_analysis":
            return "No active clustering"
        if not self.has_clustering:
            return "No active clustering"
        active = self._app_state.get("cluster_state", {}).get("active_cluster_ids", [])
        visible = self._app_state.get("visible_cluster_ids", [])
        source = self._app_state.get("cluster_state", {}).get("working_subset_source", "ROI")
        return f"{len(visible)} visible / {len(active)} active clusters ({source})"

    @property
    def active_analysis_label(self) -> str:
        if not self.has_results:
            if self.workflow_mode == "review_analysis":
                run_id = self._app_state.get("current_analysis_run_id") or "not selected"
                return f"Reviewing saved analysis: {run_id}"
            return "No current analysis results"
        run_id = self._app_state.get("current_analysis_run_id") or "unsaved run"
        saved = "saved" if self._app_state.get("current_analysis_saved") else "not saved"
        return f"{run_id} ({saved})"

    def _full_image_mask_proxy(self) -> Any:
        cube = self._app_state.get("cube_data")
        if cube is None:
            return None
        try:
            import numpy as np

            rows, cols = cube.shape[1:]
            return np.ones((rows, cols), dtype=bool)
        except Exception:
            return None

    def _uses_whole_image(self) -> bool:
        if self.workflow_mode == "review_analysis":
            return False
        return self._app_state.get("base_mask") is None

    def _active_mask_array(self) -> Any:
        if self._uses_whole_image():
            return self._full_image_mask_proxy()
        if self._app_state.get("base_mask") is not None:
            return self._app_state.get("base_mask")
        return self._app_state.get("full_mask")

    def _prepared_mask_array(self) -> Any:
        if self._uses_whole_image():
            return self._full_image_mask_proxy()
        if self._app_state.get("full_mask") is not None:
            return self._app_state.get("full_mask")
        return self._active_mask_array()


__all__ = ["ActiveContext"]
