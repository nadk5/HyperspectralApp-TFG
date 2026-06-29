"""UI presentation helpers."""

from .navigation_presenter import (
    WORKFLOW_LABELS,
    build_workflow_nav_html,
    build_workflow_rail_html,
    build_workflow_review_html,
    get_contents_toggle_state,
    get_inspector_title,
    get_next_step_button_state,
)
from .results_presenter import (
    build_auto_download_payload,
    build_results_action_html,
    build_results_action_unavailable_html,
    build_review_mode_notice_html,
)
from .summary_presenter import (
    build_analysis_step_summary_html,
    build_no_analysis_run_html,
    build_prepare_base_summary_html,
    build_session_summary_html,
)

__all__ = [
    "WORKFLOW_LABELS",
    "build_analysis_step_summary_html",
    "build_auto_download_payload",
    "build_no_analysis_run_html",
    "build_prepare_base_summary_html",
    "build_results_action_html",
    "build_results_action_unavailable_html",
    "build_review_mode_notice_html",
    "build_session_summary_html",
    "build_workflow_nav_html",
    "build_workflow_rail_html",
    "build_workflow_review_html",
    "get_contents_toggle_state",
    "get_inspector_title",
    "get_next_step_button_state",
]
