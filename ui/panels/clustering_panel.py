"""Clustering toolbox panel builders."""

from ._shared import html, toolbox_panel


def build_clustering_tab(
    *,
    has_analysis_area,
    clustering_help,
    cluster_controls_out,
    context=None,
):
    if not has_analysis_area:
        return toolbox_panel([
            clustering_help,
            html("<i>Load a dataset before clustering.</i>"),
        ])

    return toolbox_panel([
        clustering_help,
        cluster_controls_out,
    ])


__all__ = ["build_clustering_tab"]
