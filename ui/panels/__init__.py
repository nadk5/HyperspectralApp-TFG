"""Toolbox panel builders."""

import ipywidgets as widgets

from ._shared import hbox, html, panel_header, section_divider, section_header, toolbox_panel, vbox
from .analysis_panel import build_analyze_tab, render_analysis_area_controls
from .clustering_panel import build_clustering_tab
from .data_panel import build_load_tab, render_load_controls
from .despiking_panel import build_despiking_tab
from .mask_panel import build_mask_tab
from .prepare_panel import render_cluster_controls
from .results_panel import build_results_tab, render_results_view
from .saved_items_panel import build_saved_runs_view
from .spectral_cleanup_panel import build_spectral_cleanup_tab


def build_workflow_tabs(children, selected_index, titles=None):
    tabs = widgets.Tab(children=list(children))
    for index, title in enumerate(titles or ["Data", "Masks", "Despiking", "Clustering", "Spectral Cleanup", "Analysis", "Results"]):
        tabs.set_title(index, title)
    tabs.selected_index = selected_index
    return tabs


__all__ = [
    "build_analyze_tab",
    "build_clustering_tab",
    "build_despiking_tab",
    "build_load_tab",
    "build_mask_tab",
    "build_results_tab",
    "build_saved_runs_view",
    "build_spectral_cleanup_tab",
    "build_workflow_tabs",
    "hbox",
    "html",
    "panel_header",
    "render_analysis_area_controls",
    "render_cluster_controls",
    "render_load_controls",
    "render_results_view",
    "section_divider",
    "section_header",
    "toolbox_panel",
    "vbox",
]
