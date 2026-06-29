"""Small smoke checks for the refactor.

This script intentionally avoids test-framework dependencies.  It verifies that
the core model layer imports without scientific packages and then attempts to
import the existing app modules.  If NumPy/matplotlib/ipywidgets are unavailable
in the shell environment, those heavier imports are reported as skipped rather
than failed.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


CORE_MODULES = [
    "core",
    "core.constants",
    "core.models",
    "core.state",
    "visualization",
    "visualization.style",
    "preprocess",
    "masks",
    "analysis",
    "ui",
    "ui.active_context",
    "ui.actions",
    "storage",
    "storage.project_paths",
    "reporting",
    "reporting.bundle",
    "reporting.files",
]

APP_MODULES = [
    "hyperspectral_io",
    "masks.editor",
    "masks.geometry",
    "storage.analysis_store",
    "storage.cluster_store",
    "storage.despike_store",
    "storage.mask_store",
    "reporting.layout",
    "reporting.sections",
    "clustering",
    "clustering.algorithms",
    "clustering.naming",
    "clustering.service",
    "analysis.registry",
    "analysis.metrics",
    "analysis.plots",
    "analysis.runners",
    "analysis.spectral_cleanup",
    "ui.components",
    "ui.components.active_context_summary",
    "ui.components.object_tree",
    "ui.output_manager",
    "ui.widget_lifecycle",
    "ui.widgets",
    "ui.widgets.analysis_viewers",
    "ui.widgets.cleanup_viewer",
    "ui.widgets.spike_viewer",
    "ui.layout",
    "ui.layout.app_shell",
    "ui.layout.left_sidebar",
    "ui.layout.center_workspace",
    "ui.layout.right_inspector",
    "ui.panels",
    "ui.panels.despiking_panel",
    "ui.panels.clustering_panel",
    "ui.panels.data_panel",
    "ui.panels.mask_panel",
    "ui.panels.prepare_panel",
    "ui.panels.analysis_panel",
    "ui.panels.results_panel",
    "ui.panels.saved_items_panel",
    "visualization.masks",
    "visualization.clusters",
    "visualization.spectra",
    "visualization.despike",
    "visualization.false_color",
    "preprocess.despike",
    "preprocess.spectral_stats",
    "reporting.pdf",
    "app_ui",
]


def _import_required(module_name: str) -> None:
    importlib.import_module(module_name)
    print(f"ok: imported {module_name}")


def _import_optional(module_name: str) -> None:
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        print(f"skip: {module_name} requires missing dependency {exc.name}")
    else:
        print(f"ok: imported {module_name}")


def main() -> int:
    for module_name in CORE_MODULES:
        _import_required(module_name)
    for module_name in APP_MODULES:
        _import_optional(module_name)
    print("smoke checks completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
