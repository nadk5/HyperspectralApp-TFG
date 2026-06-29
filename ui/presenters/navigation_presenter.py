"""Navigation and shell presentation helpers."""

from __future__ import annotations


WORKFLOW_LABELS = ["Data", "Masks", "Despiking", "Clustering", "Spectral Cleanup", "Analysis", "Results"]


def build_workflow_review_html() -> str:
    return (
        "<div style='padding:12px;border:1px solid #d6e2df;background:#fff;'>"
        "<b>Review</b><br><span style='font-size:12px;color:#60736e;'>Saved item browser active.</span>"
        "</div>"
    )


def get_next_step_button_state(current_step: int, can_advance: bool) -> dict[str, object]:
    if current_step >= len(WORKFLOW_LABELS) - 1:
        return {"description": "Results ready", "disabled": True}
    return {
        "description": f"Open {WORKFLOW_LABELS[current_step + 1]}",
        "disabled": not can_advance,
    }


def build_workflow_nav_html(current_label: str, helper_text: str) -> str:
    return (
        "<div style='padding:10px;border:1px solid #ddd;border-radius:8px;background:#fff;'>"
        f"<b>Active tool:</b> {current_label}<br>"
        f"{helper_text}"
        "</div>"
    )


def build_workflow_rail_html(current_step: int, max_step: int) -> str:
    rows = []
    for index, label in enumerate(WORKFLOW_LABELS):
        if index == current_step:
            marker = "#1976d2"
            state = "Active"
            weight = "900"
            bg = "#eaf3ff"
        elif index <= max_step:
            marker = "#2e7d32"
            state = "Available"
            weight = "700"
            bg = "#f7fbf8"
        else:
            marker = "#b0bec5"
            state = "Locked"
            weight = "500"
            bg = "#fafafa"
        rows.append(
            "<div style='display:grid;grid-template-columns:24px 1fr;gap:8px;align-items:center;"
            f"padding:7px 8px;margin:4px 0;border:1px solid #d9e2e6;background:{bg};'>"
            f"<div style='width:18px;height:18px;border-radius:50%;background:{marker};color:#fff;"
            f"font-size:11px;text-align:center;line-height:18px;'>{index + 1}</div>"
            f"<div><b style='font-weight:{weight};'>{label}</b><br>"
            f"<span style='font-size:11px;color:#60736e;'>{state}</span></div>"
            "</div>"
        )
    return (
        "<div style='padding:12px;border:1px solid #d6e2df;background:#fff;'>"
        "<div style='font-weight:900;margin-bottom:8px;'>Workflow</div>"
        f"{''.join(rows)}"
        "</div>"
    )


def get_inspector_title(current_step: int) -> str:
    return f"{WORKFLOW_LABELS[min(current_step, len(WORKFLOW_LABELS) - 1)]} Inspector"


def get_contents_toggle_state(contents_visible: bool) -> dict[str, str]:
    return {
        "description": "Hide contents" if contents_visible else "Show contents",
        "icon": "folder" if contents_visible else "folder-open",
    }
