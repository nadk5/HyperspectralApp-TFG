"""Application-level helpers for saved results and review workflows."""

from storage.project_paths import get_new_york_timestamp


def build_saved_run_metadata(state, save_result, mask_name):
    """Build the compact saved-run state record used by the Results UI."""

    return {
        "project_name": state.get("current_project"),
        "mask_name": mask_name,
        "run_id": save_result.get("run_id"),
        "run_dir": save_result.get("run_dir"),
        "report_path": save_result.get("report_path"),
        "saved_at": save_result.get("saved_at") or get_new_york_timestamp(),
    }


def apply_saved_run_state(state, save_result, *, mask_name):
    """Install saved analysis-run metadata into application state."""

    saved_meta = build_saved_run_metadata(state, save_result, mask_name)
    state["current_analysis_run_id"] = save_result["run_id"]
    state["current_analysis_saved"] = True
    state["current_analysis_saved_meta"] = saved_meta
    state["current_analysis_saved_dir"] = save_result["run_dir"]
    state["current_analysis_report_path"] = save_result.get("report_path")
    state["last_export_dir"] = save_result["run_dir"]
    state["last_export_file"] = save_result.get("report_path")
    context = dict(state.get("current_analysis_context") or {})
    context["run_id"] = save_result["run_id"]
    context["saved_at"] = saved_meta["saved_at"]
    state["current_analysis_context"] = context
    return saved_meta


def apply_report_path(state, report_path):
    """Update state after regenerating or locating a saved analysis report."""

    state["current_analysis_report_path"] = report_path
    saved_meta = dict(state.get("current_analysis_saved_meta") or {})
    if saved_meta:
        saved_meta["report_path"] = report_path
        state["current_analysis_saved_meta"] = saved_meta
    return saved_meta


def apply_report_download_state(state, report_path):
    """Record the most recent exported report target."""

    state["last_export_dir"] = state.get("current_analysis_saved_dir")
    state["last_export_file"] = report_path


def prepare_results_project_save(
    *,
    set_pending_project_action,
    recovery_project_name_text,
    results_project_name,
):
    """Prepare and immediately run project save recovery from the Results panel."""

    set_pending_project_action("save_analysis_run", origin_tool="results")
    recovery_project_name_text.value = str(results_project_name or "").strip()


def prepare_results_mask_save(*, mask_name_text, results_mask_name):
    """Copy the Results-panel mask name into the mask save workflow."""

    mask_name_text.value = str(results_mask_name or "").strip()


def prepare_results_cluster_artifact_save(
    *,
    set_pending_project_action,
    cluster_artifact_name_text,
    results_artifact_name,
):
    """Copy Results-panel artifact name into the clustering save workflow."""

    set_pending_project_action("save_analysis_run", origin_tool="results")
    cluster_artifact_name_text.value = str(results_artifact_name or "").strip()


def _saved_analysis_context(loaded, project_name):
    manifest = loaded.get("manifest", {})
    context = dict(loaded.get("context", {}))
    context.setdefault("run_id", loaded.get("run_id"))
    context.setdefault("selected_analyses", manifest.get("selected_analyses", []))
    context.setdefault("area_mode", manifest.get("area_mode"))
    context.setdefault("n_regions", manifest.get("n_regions"))
    context.setdefault("mask_mode", manifest.get("mask_mode"))
    context.setdefault(
        "analysis_target_mode",
        "whole_image" if str(manifest.get("mask_name", "")).strip().lower() == "whole_image" else "mask",
    )
    context.setdefault("spectra_source", manifest.get("spectra_source"))
    context.setdefault("saved_at", manifest.get("saved_at"))
    context.setdefault("analysis_input", manifest.get("analysis_input"))
    context["source_kind"] = "saved_analysis_run"
    context["project_name"] = project_name
    context["mask_name"] = manifest.get("mask_name")
    return context


def _saved_analysis_result(loaded):
    return {
        "figures": {},
        "figure_paths": loaded.get("figure_paths", {}),
        "tables": loaded.get("tables", {}),
        "metadata": loaded.get("metadata", {}),
        "artifacts": loaded.get("artifacts", {}),
        "spike_info": loaded.get("spike_info", {}),
        "region_data": loaded.get("region_data", {}),
    }


def enter_saved_analysis_review(state, loaded, project_name):
    """Install a loaded saved-analysis bundle as the current review state."""

    context = _saved_analysis_context(loaded, project_name)
    analysis_result = _saved_analysis_result(loaded)
    state.set_saved_analysis_review(
        project_name=project_name,
        analysis_result=analysis_result,
        context=context,
        run_id=loaded.get("run_id"),
        saved_meta={
            "project_name": project_name,
            "mask_name": context.get("mask_name"),
            "run_id": loaded.get("run_id"),
            "run_dir": loaded.get("run_dir"),
            "report_path": loaded.get("report_path"),
            "saved_at": context.get("saved_at"),
        },
        saved_dir=loaded.get("run_dir"),
        report_path=loaded.get("report_path"),
        spike_outlier_df=loaded.get("spike_outlier_df"),
        correction_df=loaded.get("correction_df"),
        false_rgb=loaded.get("artifacts", {}).get("false_rgb"),
    )
    return {
        "context": context,
        "analysis_result": analysis_result,
        "run_id": loaded.get("run_id"),
        "run_dir": loaded.get("run_dir"),
        "report_path": loaded.get("report_path"),
    }
