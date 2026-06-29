"""Left contents rail for the ribbon-first shell."""

from __future__ import annotations

import ipywidgets as widgets


def build_left_sidebar(*, object_tree, active_context_summary, contents_visible=True):
    """Build collapsible contents rail without workflow/tool navigation."""
    if not contents_visible:
        return widgets.VBox([], layout=widgets.Layout(display="none"))

    return widgets.VBox(
        [
            widgets.HTML(
                "<div style='font-size:12px;font-weight:800;letter-spacing:.08em;"
                "text-transform:uppercase;color:#48635b;margin:0 0 2px 2px;'>Workspace contents</div>"
            ),
            object_tree,
            active_context_summary,
        ],
        layout=widgets.Layout(
            width="320px",
            min_width="300px",
            max_height="78vh",
            gap="9px",
            overflow_y="auto",
            overflow_x="hidden",
        ),
    )


__all__ = ["build_left_sidebar"]
