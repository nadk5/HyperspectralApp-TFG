"""GIS-like contents/object tree for the active workspace.

This component is intentionally read-only for now. It surfaces the current
active objects without creating a second source of truth beside ``APP_STATE``.
"""

from __future__ import annotations

import html as html_lib
from collections.abc import Iterable

import ipywidgets as widgets


def _escape(value) -> str:
    return html_lib.escape(str(value))


def _item(label: str, value: str, *, active: bool = False) -> str:
    marker_fill = "#2f6f4e" if active else "transparent"
    marker_border = "#2f6f4e" if active else "#90a4ae"
    weight = "700" if active else "400"
    row_background = "#edf7f0" if active else "transparent"
    row_border = "#cfe5d7" if active else "transparent"
    return (
        "<div style='display:grid;grid-template-columns:18px 1fr;gap:7px;"
        f"align-items:start;margin:3px 0;padding:5px 6px;border-radius:6px;"
        f"border:1px solid {row_border};background:{row_background};'>"
        f"<div style='width:9px;height:9px;margin-top:4px;border-radius:50%;"
        f"border:2px solid {marker_border};background:{marker_fill};'></div>"
        f"<div><span style='font-weight:{weight};color:#1f2d2b;'>{_escape(label)}</span><br>"
        f"<span style='font-size:12px;color:#555;'>{_escape(value)}</span></div>"
        "</div>"
    )


def _section(title: str, rows: Iterable[str]) -> str:
    return (
        "<div style='margin-bottom:13px;'>"
        "<div style='font-size:11px;font-weight:800;letter-spacing:.08em;"
        f"text-transform:uppercase;color:#546e7a;margin-bottom:5px;'>{_escape(title)}</div>"
        f"{''.join(rows)}"
        "</div>"
    )


def build_object_tree(context, *, mask_options=None, saved_analysis_options=None):
    """Build a persistent object/contents sidebar.

    ``mask_options`` and ``saved_analysis_options`` are optional labels from the
    existing dropdowns. They make project objects visible without changing how
    selection currently works.
    """
    mask_options = list(mask_options or [])
    saved_analysis_options = list(saved_analysis_options or [])

    mask_rows = [_item("Active mask", context.active_mask_label, active=context.has_mask)]
    for mask_name in mask_options[:8]:
        if str(mask_name).strip():
            mask_rows.append(_item("Available mask", mask_name))
    if len(mask_options) > 8:
        mask_rows.append(_item("More masks", f"{len(mask_options) - 8} additional masks in project"))

    result_rows = [_item("Current result", context.active_analysis_label, active=context.has_results)]
    for run_name in saved_analysis_options[:6]:
        if str(run_name).strip():
            result_rows.append(_item("Saved analysis", run_name))
    if len(saved_analysis_options) > 6:
        result_rows.append(_item("More analyses", f"{len(saved_analysis_options) - 6} additional saved runs"))

    body = "".join([
        _section("Dataset", [
            _item("Active dataset", context.active_dataset_label, active=context.has_dataset),
        ]),
        _section("Masks", mask_rows),
        _section("Despiking", [
            _item("Spectra source", context.active_prepared_input_label, active=context.has_prepared_input),
        ]),
        _section("Clustering", [
            _item("Active clustering", context.active_clustering_label, active=context.has_clustering),
            _item("Analysis selection", context.active_prepared_input_label, active=context.has_clustering),
        ]),
        _section("Results", result_rows),
    ])

    return widgets.HTML(
        "<div style='padding:12px;border:1px solid #b8c7cc;border-radius:10px;background:#fbfcfb;'>"
        "<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;'>"
        "<div style='font-weight:900;font-size:15px;'>Contents</div>"
        "<div style='font-size:10px;color:#607d8b;border:1px solid #d8e3e6;border-radius:999px;"
        "padding:2px 7px;background:#fff;'>objects</div>"
        "</div>"
        f"{body}"
        "<div style='font-size:11px;color:#666;border-top:1px solid #e0e0e0;padding-top:8px;'>"
        "Read-only object map. Use the tool panes to change active objects."
        "</div>"
        "</div>"
    )


def build_tool_context_selector(*, selected_tool, on_tool_selected, disabled_tools=None):
    """Build the clickable sidebar tool selector.

    This selector changes which existing inspector tab is shown. It does not
    directly activate datasets, masks, or saved results.
    """
    disabled_tools = set(disabled_tools or [])
    tool_rows = [
        ("data", "Data", "Load or switch datasets"),
        ("mask", "Masks", "Create, edit, save, or choose the active region"),
        ("despiking", "Despiking", "Inspect, detect, and correct spectral spikes"),
        ("clustering", "Clustering", "Cluster active pixels"),
        ("analysis", "Analysis", "Choose analyses and run them"),
        ("results", "Results", "Review saved/current outputs"),
    ]
    buttons = []
    for tool_id, label, description in tool_rows:
        button = widgets.Button(
            description=label,
            disabled=tool_id in disabled_tools,
            layout=widgets.Layout(width="100%"),
            button_style="success" if tool_id == selected_tool else "",
            tooltip=description,
        )

        def _on_click(_, tid=tool_id):
            on_tool_selected(tid)

        button.on_click(_on_click)
        buttons.append(widgets.VBox([
            button,
            widgets.HTML(f"<div style='font-size:11px;color:#60736e;margin:-4px 0 4px 2px;'>{_escape(description)}</div>"),
        ]))

    return widgets.VBox(
        [
            widgets.HTML(
                "<div style='padding:12px;border:1px solid #b8c7cc;border-radius:10px;background:#fbfcfb;'>"
                "<div style='font-weight:900;font-size:15px;margin-bottom:8px;'>Tool contexts</div>"
                "<div style='font-size:12px;color:#60736e;margin-bottom:8px;'>"
                "Open the right-side inspector for the object you want to work on."
                "</div>"
                "</div>"
            ),
            widgets.VBox(buttons, layout=widgets.Layout(gap="5px")),
        ],
        layout=widgets.Layout(gap="8px"),
    )


__all__ = ["build_object_tree", "build_tool_context_selector"]
