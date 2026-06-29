"""Central image/map workspace for the GIS-like shell."""

from __future__ import annotations

import ipywidgets as widgets


def build_center_workspace(*, workspace_header_out, main_view_out, tool_output_out, mode_notice_html, status_html):
    workspace = widgets.VBox(
        [
            workspace_header_out,
            main_view_out,
            tool_output_out,
        ],
        layout=widgets.Layout(
            border="1px solid #9fb2b7",
            padding="8px",
            min_height="560px",
            max_height="78vh",
            overflow_y="auto",
            overflow_x="hidden",
        ),
    )
    return widgets.VBox(
        [
            mode_notice_html,
            workspace,
            status_html,
        ],
        layout=widgets.Layout(flex="1 1 auto", min_width="540px", gap="10px"),
    )


__all__ = ["build_center_workspace"]
