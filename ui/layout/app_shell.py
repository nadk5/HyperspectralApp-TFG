"""Ribbon-first app shell composition.

The shell gives the notebook UI a scientific workbench structure: a top ribbon,
workflow/object rail on the left, image workspace in the center, and an
on-demand inspector on the right.
Callbacks and mutable state still live in ``app_ui.py`` during this safe
incremental refactor.
"""

from __future__ import annotations

import ipywidgets as widgets

from .center_workspace import build_center_workspace


def build_arcgis_shell(
    *,
    summary_html,
    contents_toggle,
    top_ribbon,
    left_sidebar,
    mode_notice_html,
    right_inspector,
    workspace_header_out,
    status_html,
    main_view_out,
    tool_output_out,
):
    summary_html.layout.display = "none"
    body = widgets.HBox(
        [
            left_sidebar,
            build_center_workspace(
                workspace_header_out=workspace_header_out,
                main_view_out=main_view_out,
                tool_output_out=tool_output_out,
                mode_notice_html=mode_notice_html,
                status_html=status_html,
            ),
            right_inspector,
        ],
        layout=widgets.Layout(
            gap="14px",
            align_items="stretch",
            width="100%",
            overflow="hidden",
        ),
    )
    return widgets.VBox(
        [top_ribbon, widgets.HBox([contents_toggle], layout=widgets.Layout(gap="12px", align_items="center")), body],
        layout=widgets.Layout(gap="12px", width="100%"),
    )


__all__ = ["build_arcgis_shell"]
