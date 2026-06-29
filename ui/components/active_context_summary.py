"""Active object summary component for toolbox panels."""

import html as html_lib

import ipywidgets as widgets


def _escape(value):
    return html_lib.escape(str(value))


def build_active_context_summary(context):
    """Render the active objects that toolbox actions currently operate on."""

    rows = [
        ("Active dataset", context.active_dataset_label),
        ("Active mask", context.active_mask_label),
        ("Prepared input", context.active_prepared_input_label),
        ("Clustering", context.active_clustering_label),
        ("Analysis/results", context.active_analysis_label),
    ]
    body = "".join(
        f"<div><b>{_escape(label)}</b></div><div>{_escape(value)}</div>"
        for label, value in rows
    )
    return widgets.HTML(
        "<div style='padding:12px;border:1px solid #b8c7cc;border-radius:10px;background:#f8fbfc;'>"
        "<div style='font-weight:900;margin-bottom:8px;'>Active context</div>"
        "<div style='display:grid;grid-template-columns:170px 1fr;gap:4px 12px;'>"
        f"{body}"
        "</div>"
        "</div>"
    )


__all__ = ["build_active_context_summary"]
