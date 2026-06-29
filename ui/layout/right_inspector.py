"""On-demand right inspector for the ribbon-first shell."""

from __future__ import annotations

import html as html_lib

import ipywidgets as widgets


def _escape(value) -> str:
    return html_lib.escape(str(value))


def build_right_inspector(
    *,
    title,
    mode_section,
    navigation_section,
    entry_content_out,
    close_button,
    pin_button,
    visible=True,
    pinned=False,
    compact_header=False,
):
    if not visible:
        return widgets.VBox([], layout=widgets.Layout(display="none"))

    pin_label = "Pinned" if pinned else "Temporary"
    if compact_header:
        header = widgets.HTML(
            "<div style='display:flex;align-items:center;justify-content:space-between;"
            "border-bottom:1px solid #dde7e4;padding-bottom:6px;'>"
            f"<div style='font-weight:900;font-size:15px;color:#172f2a;'>{_escape(title)}</div>"
            "</div>"
        )
    else:
        header = widgets.HTML(
            "<div style='display:flex;align-items:center;justify-content:space-between;"
            "border-bottom:1px solid #dde7e4;padding-bottom:8px;'>"
            "<div>"
            f"<div style='font-weight:900;font-size:16px;color:#172f2a;'>{_escape(title)}</div>"
            "<div style='font-size:12px;color:#60736e;'>"
            "Settings and controls for the active ribbon tool."
            "</div>"
            "</div>"
            "<div style='font-size:11px;color:#607d8b;border:1px solid #d8e3e6;border-radius:999px;"
            f"padding:3px 8px;background:#f8fbfa;'>{_escape(pin_label)}</div>"
            "</div>"
        )
    return widgets.VBox(
        [
            header,
            widgets.HBox([pin_button, close_button], layout=widgets.Layout(gap="8px", justify_content="flex-end")),
            mode_section,
            navigation_section,
            entry_content_out,
        ],
        layout=widgets.Layout(
            width="520px",
            min_width="400px",
            max_height="78vh",
            gap="10px",
            border="1px solid #b8c7cc",
            padding="12px",
            overflow_y="auto",
            overflow_x="hidden",
        ),
    )


__all__ = ["build_right_inspector"]
