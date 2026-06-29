"""Report bundle assembly helpers."""

from __future__ import annotations

import os


def sanitize_report_name(value, default="item"):
    text = str(value).strip()
    if text == "":
        return default
    allowed = []
    for char in text:
        if char.isalnum() or char in ("-", "_"):
            allowed.append(char)
        elif char in (" ", "/", "\\", "|", ":"):
            allowed.append("_")
    sanitized = "".join(allowed).strip("_")
    return sanitized or default


def collect_result_bundle(
    analysis_result,
    analysis_context,
    workflow_mode,
    project_name=None,
    mask_name=None,
    saved_run_dir=None,
    spike_outlier_df=None,
    correction_df=None,
    waves=None,
    cube_original=None,
    cube_corrected=None,
):
    context = dict(analysis_context or {})
    analysis_result = analysis_result or {}
    run_id = str(context.get("run_id") or "analysis_run")
    spectra_source = str(context.get("spectra_source") or "raw")
    source_kind = context.get("source_kind", "current_workflow")
    source_label = "previously saved analysis run" if workflow_mode == "review_analysis" else "current workflow results"

    return {
        "run_id": run_id,
        "project_name": project_name,
        "mask_name": mask_name,
        "mask_mode": context.get("mask_mode"),
        "spectra_source": spectra_source,
        "area_mode": context.get("area_mode"),
        "n_regions": context.get("n_regions"),
        "selected_analyses": list(context.get("selected_analyses", [])),
        "saved_at": context.get("saved_at"),
        "workflow_mode": workflow_mode,
        "source_kind": source_kind,
        "source_label": source_label,
        "saved_run_dir": saved_run_dir,
        "analysis_result": analysis_result,
        "spike_info": analysis_result.get("spike_info", {}),
        "spike_outlier_df": spike_outlier_df,
        "correction_df": correction_df,
        "waves": waves,
        "cube_original": cube_original,
        "cube_corrected": cube_corrected,
    }


def get_report_path(run_dir, run_id):
    filename = f"report_{sanitize_report_name(run_id, default='analysis_run')}.pdf"
    return os.path.join(run_dir, "report", filename)
