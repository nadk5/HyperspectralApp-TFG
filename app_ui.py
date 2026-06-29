import os
from contextlib import contextmanager

from IPython import get_ipython
from IPython.display import clear_output, display
import ipywidgets as widgets
import matplotlib
import numpy as np


def _configure_matplotlib_backend():
    shell = get_ipython()
    if shell is None:
        return matplotlib.get_backend()

    for backend_name in ("widget", "notebook"):
        try:
            shell.run_line_magic("matplotlib", backend_name)
            return backend_name
        except Exception:
            continue
    return matplotlib.get_backend()


APP_MATPLOTLIB_BACKEND = _configure_matplotlib_backend()

import matplotlib.pyplot as plt

import app.analysis_context as app_analysis_context
import app.cluster_workflow as app_cluster_workflow
import app.cleanup_workflow as app_cleanup_workflow
import app.despike_state as app_despike_state
import app.mask_workflow as app_mask_workflow
import app.results_workflow as app_results_workflow
import app.selectors as app_selectors
import app.workflow as app_workflow
import clustering.service as cluster_service
from reporting import files as report_files
from preprocess.despike import summarize_spikes
from storage.analysis_store import load_saved_analysis_run
from storage.mask_store import list_masks
from storage.project_paths import get_new_york_timestamp
import ui.actions as ui_actions
import controllers as ui_controllers
import ui.layout as ui_layout
import ui.presenters as ui_presenters
from ui.output_manager import OutputManager
from app.refresh import RefreshManager
from app.save_rules import (
    get_analysis_save_status,
    get_cleanup_cluster_artifact_save_status,
    get_mask_save_status,
)
from app.state import AppState
from ui.active_context import ActiveContext
from ui.widgets.registry import create_app_widgets
from core.state import app_state_snapshot


def build_app(project_root="./projects", raw_browser_root="/projects/project-uo-vapor_water/share/data"):
    PROJECT_ROOT = project_root
    RAW_BROWSER_ROOT = raw_browser_root
    os.makedirs(PROJECT_ROOT, exist_ok=True)
    # Terminology model:
    # - Project: persistent container for masks, cluster artifacts, and analyses.
    # - Mask: the saved facade selection used by preparation and analysis steps.
    # - Analysis run: a Step 4/5 saved result bundle derived from one dataset + mask + config.
    # - Workflow session: the live editable session used to create or continue work.
    # - Review mode: inspection-only mode for a previously saved analysis bundle.
    APP_STATE = AppState()
    APP_STATE.set_matplotlib_backend(APP_MATPLOTLIB_BACKEND)
    app_widgets = create_app_widgets(RAW_BROWSER_ROOT)
    shell_widgets = app_widgets.shell
    data_widgets = app_widgets.data
    mask_widgets = app_widgets.mask
    clustering_widgets = app_widgets.clustering
    cleanup_widgets = app_widgets.cleanup
    despiking_widgets = app_widgets.despiking
    analysis_widgets = app_widgets.analysis
    results_widgets = app_widgets.results
    saved_widgets = app_widgets.saved

    main_view_out = shell_widgets.main_view_out
    tool_output_out = shell_widgets.tool_output_out
    tool_output_out.layout.display = "none"
    status_html = shell_widgets.status_html
    summary_html = shell_widgets.summary_html
    top_ribbon_out = shell_widgets.top_ribbon_out
    left_sidebar_out = shell_widgets.left_sidebar_out
    active_context_out = shell_widgets.active_context_out
    object_tree_out = shell_widgets.object_tree_out
    right_inspector_out = shell_widgets.right_inspector_out
    workspace_header_out = shell_widgets.workspace_header_out
    contents_toggle = shell_widgets.contents_toggle
    mode_notice_html = shell_widgets.mode_notice_html
    workflow_nav_html = shell_widgets.workflow_nav_html
    workflow_rail_html = shell_widgets.workflow_rail_html
    entry_content_out = shell_widgets.entry_content_out
    prepare_out = shell_widgets.prepare_out
    analyze_run_out = shell_widgets.analyze_run_out
    results_out = shell_widgets.results_out
    results_action_out = shell_widgets.results_action_out
    saved_run_preview_out = shell_widgets.saved_run_preview_out
    mask_editor_controls_out = widgets.Output(layout=widgets.Layout(width="100%"))
    next_step_btn = shell_widgets.next_step_btn
    close_inspector_btn = shell_widgets.close_inspector_btn
    pin_inspector_btn = shell_widgets.pin_inspector_btn
    mode_section = shell_widgets.mode_section
    navigation_section = shell_widgets.navigation_section
    loading_button_state = {}
    mask_overlay_cmap = shell_widgets.mask_overlay_cmap

    output_manager = OutputManager(
        state=APP_STATE,
        main_view_out=main_view_out,
        tool_output_out=tool_output_out,
        workspace_header_out=workspace_header_out,
        mask_overlay_cmap=mask_overlay_cmap,
        figure_size_provider=lambda image_shape: get_ui_figure_size(image_shape),
    )


    def get_app_state_snapshot():
        """Typed read-only view of the current app state."""
        return app_state_snapshot(APP_STATE)


    def get_active_context():
        """Toolbox-oriented read-only adapter over the current APP_STATE."""
        return ActiveContext(APP_STATE)


    def disconnect_active_selector():
        output_manager.disconnect_active_selector()
        with mask_editor_controls_out:
            clear_output(wait=True)


    def close_workspace_figure():
        output_manager.close_workspace_figure()


    def clear_tool_output():
        output_manager.clear_tool_output()


    def display_tool_figures(title, figures, owner=None, signature=None):
        output_manager.display_tool_figures(title, figures, owner=owner, signature=signature)


    def _display_tool_output_item(output):
        output_manager._display_tool_output_item(output)


    def clear_tool_output_for_tool(tool_id):
        output_manager.clear_tool_output_for_tool(tool_id)


    def ensure_workspace_renderer(image):
        return output_manager.ensure_workspace_renderer(image)


    def render_workspace_image(image, mask=None, title="Current dataset view", include_spectral_envelope=True):
        workspace_display_controller.render_workspace_image(
            image,
            mask=mask,
            title=title,
            include_spectral_envelope=include_spectral_envelope,
        )


    def set_status(message):
        shell_controller.set_status(message)


    def suggest_new_project_name():
        return f"project_{get_new_york_timestamp()}"


    def sync_project_dropdowns(project_name=None):
        refresh_manager.sync_project_dropdowns(project_name=project_name)


    def select_project_mask(mask_name):
        refresh_manager.select_project_mask(mask_name)


    def sync_saved_artifact_selection(*, project_name=None, mask_name=None, artifact_id=None):
        refresh_manager.sync_saved_artifact_selection(
            project_name=project_name,
            mask_name=mask_name,
            artifact_id=artifact_id,
        )


    def get_pending_project_action():
        return project_recovery_controller.get_pending_project_action()


    def set_pending_project_action(kind, origin_tool, payload=None):
        project_recovery_controller.set_pending_project_action(kind, origin_tool, payload=payload)


    def clear_pending_project_action():
        project_recovery_controller.clear_pending_project_action()


    def build_project_workflow_metadata(origin_tool=None):
        return project_recovery_controller.build_project_workflow_metadata(origin_tool=origin_tool)


    def build_corrected_cube_metadata(*, source):
        return app_despike_state.build_corrected_cube_metadata(
            APP_STATE,
            source=source,
            threshold=float(spike_threshold.value),
        )


    def bootstrap_project(project_name, origin_tool=None):
        return project_recovery_controller.bootstrap_project(project_name, origin_tool=origin_tool)


    def persist_project_despike_state():
        return app_despike_state.persist_project_despike_state(
            APP_STATE,
            PROJECT_ROOT,
            threshold=float(spike_threshold.value),
        )


    def restore_project_despike_state(project_name):
        return app_despike_state.restore_project_despike_state(
            APP_STATE,
            PROJECT_ROOT,
            project_name,
            set_active_cube_version=set_active_cube_version,
            update_spike_stats=lambda spike_df: despiking_controller.update_spike_stats(spike_df),
        )


    def queue_project_recovery_for_clustering(action_key):
        project_recovery_controller.queue_project_recovery_for_clustering(action_key)


    def queue_project_recovery(action_key, origin_tool, *, project_name_widget, status_message):
        project_recovery_controller.queue_project_recovery(
            action_key,
            origin_tool,
            project_name_widget=project_name_widget,
            status_message=status_message,
        )


    def _pending_project_action_handlers():
        return project_recovery_handlers()


    def resume_pending_project_action():
        return project_recovery_controller.resume_pending_project_action()


    def complete_project_bootstrap(project_name, *, origin_tool=None, post_refresh_callback=None):
        return project_recovery_controller.complete_project_bootstrap(
            project_name,
            origin_tool=origin_tool,
            post_refresh_callback=post_refresh_callback,
        )


    def save_project_and_resume_action(_=None):
        project_recovery_controller.save_project_and_resume_action(_)


    def save_current_project_from_status(project_name=None):
        project_recovery_controller.save_current_project_from_status(project_name)


    def save_project_for_clustering_action(_=None):
        project_recovery_controller.save_project_for_clustering_action(_)


    def set_workflow_mode(mode, review_item_kind=None):
        """Explicitly track whether the app is editing a workflow or only reviewing saved outputs."""
        APP_STATE.set_workflow_mode(mode, review_item_kind=review_item_kind)


    def set_loading(button, text="Loading..."):
        if button is None:
            return False
        state = loading_button_state.get(id(button))
        if state and state.get("active"):
            return False
        loading_button_state[id(button)] = {
            "active": True,
            "description": button.description,
            "disabled": button.disabled,
        }
        button.description = text
        button.disabled = True
        return True


    def clear_loading(button):
        if button is None:
            return
        state = loading_button_state.pop(id(button), None)
        if state is None:
            return
        button.description = state["description"]
        button.disabled = state["disabled"]


    @contextmanager
    def button_loading(button, text):
        if not set_loading(button, text=text):
            yield False
            return
        try:
            yield True
        finally:
            clear_loading(button)


    def uses_whole_image():
        return app_selectors.uses_whole_image(APP_STATE)


    def sync_analysis_target_mode():
        return app_workflow.sync_analysis_target_mode(APP_STATE)


    def set_current_cluster_scope(source_scope, source_name=None):
        app_cluster_workflow.set_current_cluster_scope(APP_STATE, source_scope, source_name)


    def sync_current_cluster_scope_from_context():
        app_cluster_workflow.sync_current_cluster_scope_from_context(APP_STATE)


    def get_current_cluster_scope():
        return app_cluster_workflow.get_current_cluster_scope(APP_STATE)


    def get_full_image_mask():
        return app_selectors.get_full_image_mask(APP_STATE)


    def get_image_mask_shape():
        return app_selectors.get_image_mask_shape(APP_STATE)


    def normalize_mask_for_current_image(mask, label="Mask", require_pixels=True):
        return app_selectors.normalize_mask_for_current_image(
            APP_STATE,
            mask,
            label=label,
            require_pixels=require_pixels,
        )


    def set_base_mask(mask, *, source, name=None, dirty=False):
        if source not in {"loaded", "cluster_artifact_parent"}:
            raise ValueError("Save this mask before applying it to the active workflow.")
        normalized = normalize_mask_for_current_image(mask, label=name or "Mask")
        APP_STATE.set_base_mask(normalized, source=source, name=name, dirty=dirty)
        sync_current_cluster_scope_from_context()
        return normalized


    def set_active_masks_from_names(mask_names):
        context = app_mask_workflow.activate_saved_masks(
            APP_STATE,
            project_root=PROJECT_ROOT,
            mask_names=mask_names,
        )
        sync_current_cluster_scope_from_context()
        return context


    def clear_active_masks_selection():
        app_mask_workflow.clear_active_and_base_masks(APP_STATE)
        sync_analysis_target_mode()
        sync_current_cluster_scope_from_context()


    def clear_base_mask():
        APP_STATE.clear_base_mask()
        sync_analysis_target_mode()
        sync_current_cluster_scope_from_context()


    def get_base_mask():
        return app_selectors.get_base_mask(APP_STATE)


    def get_base_preparation_mask():
        return app_selectors.get_base_preparation_mask(APP_STATE)


    def get_display_mask():
        return app_selectors.get_display_mask(APP_STATE)


    def get_active_mask():
        return app_selectors.get_active_mask(APP_STATE)


    def get_active_cube():
        return app_selectors.get_active_cube(APP_STATE)


    def get_active_cube_version():
        return app_selectors.get_active_cube_version(APP_STATE)


    def set_active_cube_version(mode):
        return app_selectors.set_active_cube_version(APP_STATE, mode)


    def has_loaded_dataset():
        return app_selectors.has_loaded_dataset(APP_STATE)


    def has_mask():
        return app_selectors.has_mask(APP_STATE)


    def has_clustered_roi():
        return app_selectors.has_clustered_roi(APP_STATE)


    def get_current_roi_mask():
        return get_base_preparation_mask()


    def has_analysis_area():
        return app_selectors.has_analysis_area(APP_STATE)


    def has_corrected_cube():
        return app_selectors.has_corrected_cube(APP_STATE)


    def active_mask_has_pixels():
        return app_selectors.active_mask_has_pixels(APP_STATE)


    def mask_needs_save():
        return app_selectors.mask_needs_save(APP_STATE)


    def get_active_mask_pixels():
        return app_selectors.get_active_mask_pixels(APP_STATE)


    def get_analysis_area_label():
        return app_selectors.get_analysis_area_label(APP_STATE)


    def get_analysis_storage_name():
        return app_selectors.get_analysis_storage_name(APP_STATE)


    def get_selected_cluster_ids():
        return app_selectors.get_selected_cluster_ids(APP_STATE)


    def get_cluster_state():
        return app_selectors.get_cluster_state(APP_STATE)


    def has_cluster_state():
        return app_selectors.has_cluster_state(APP_STATE)


    def set_analysis_area_mode(value):
        valid_values = {option_value for _, option_value in analysis_area_mode.options}
        if value not in valid_values or analysis_area_mode.value == value:
            return False
        analysis_area_mode.value = value
        return True


    def sync_analysis_area_mode_default(prefer_clusters=False):
        valid_values = {option_value for _, option_value in analysis_area_mode.options}
        if analysis_area_mode.value not in valid_values:
            set_analysis_area_mode("whole")
        if has_cluster_state():
            if prefer_clusters and "selected_clusters" in valid_values:
                set_analysis_area_mode("selected_clusters")
            return analysis_area_mode.value
        if analysis_area_mode.value == "selected_clusters":
            set_analysis_area_mode("whole")
        return analysis_area_mode.value


    def get_cluster_registry(cluster_state=None):
        return app_selectors.get_cluster_registry(APP_STATE, cluster_state)


    def get_active_cluster_ids(cluster_state=None):
        return app_selectors.get_active_cluster_ids(APP_STATE, cluster_state)


    def get_working_cluster_ids(cluster_state=None):
        return app_selectors.get_working_cluster_ids(APP_STATE, cluster_state)


    def get_analysis_cluster_ids(cluster_state=None):
        return app_selectors.get_analysis_cluster_ids(APP_STATE, cluster_state)


    def get_visible_cluster_ids(cluster_state=None):
        return app_selectors.get_visible_cluster_ids(APP_STATE, cluster_state)


    def get_cluster_node(cluster_id, cluster_state=None):
        return app_selectors.get_cluster_node(APP_STATE, cluster_id, cluster_state)


    def get_cluster_display_name(cluster_id, cluster_state=None):
        return app_selectors.get_cluster_display_name(APP_STATE, cluster_id, cluster_state)


    def get_cluster_color(cluster_id, cluster_state=None):
        return app_selectors.get_cluster_color(APP_STATE, cluster_id, cluster_state)


    def get_cluster_colors(cluster_ids, cluster_state=None):
        return app_selectors.get_cluster_colors(APP_STATE, cluster_ids, cluster_state)


    def build_cluster_state_from_initial_result(cluster_result):
        return cluster_service.build_cluster_state_from_initial_result(cluster_result)


    def refresh_cluster_means_from_state():
        app_cluster_workflow.refresh_cluster_spectra(
            APP_STATE,
            cluster_service,
            cluster_state=get_cluster_state(),
            spectra_cube=get_active_cube(),
            spectra_mode=get_active_cube_version(),
        )


    def apply_cluster_state(cluster_state, mark_dirty=True):
        if not cluster_state:
            clear_cluster_state(reset_mode=False)
            return
        app_cluster_workflow.apply_cluster_state(
            APP_STATE,
            cluster_service,
            cluster_state,
            normalize_mask=lambda value, label: normalize_mask_for_current_image(value, label=label),
            spectra_cube=get_active_cube(),
            spectra_mode=get_active_cube_version(),
            sync_analysis_target_mode=sync_analysis_target_mode,
            mark_dirty=mark_dirty,
        )
        refresh_cluster_action_options()
        sync_analysis_area_mode_default(prefer_clusters=True)


    def clear_cluster_state(reset_mode=False):
        APP_STATE.clear_cluster_state(reset_mode=reset_mode)
        sync_current_cluster_scope_from_context()
        sync_analysis_area_mode_default(prefer_clusters=False)


    def sync_analysis_mask_from_clusters(mark_dirty=True):
        app_cluster_workflow.sync_analysis_mask_from_clusters(
            APP_STATE,
            cluster_service,
            normalize_mask=lambda value, label: normalize_mask_for_current_image(value, label=label),
            sync_analysis_target_mode=sync_analysis_target_mode,
            mark_dirty=mark_dirty,
        )


    def get_ui_figure_size(image_shape, base_width=10.0, min_height=3.5, max_height=8.0):
        rows, cols = image_shape[:2]
        if rows <= 0 or cols <= 0:
            return (base_width, min_height)
        height = base_width * (rows / cols)
        height = max(min_height, min(max_height, height))
        return (base_width, height)


    def get_max_unlocked_workflow_step():
        return app_workflow.get_max_unlocked_workflow_step(APP_STATE)


    def get_next_step_guidance():
        return shell_controller.get_next_step_guidance()


    def update_navigation():
        shell_controller.update_navigation()


    def clear_prepare_cache(*, retain_corrected_cube=False):
        clear_plan = app_workflow.clear_prepare_cache(APP_STATE, retain_corrected_cube=retain_corrected_cube)
        if clear_plan["clear_spike_stats"]:
            spike_stats_html.value = "<i>No spike statistics yet.</i>"
        if clear_plan["clear_tool_output"]:
            clear_tool_output()
        clear_analysis_outputs(clear_plan)


    def clear_analysis_outputs(clear_plan):
        if clear_plan["clear_analysis_output"]:
            with analyze_run_out:
                clear_output(wait=True)
        if clear_plan["clear_results_output"]:
            with results_out:
                clear_output(wait=True)
        if clear_plan["clear_tool_output"]:
            clear_tool_output()
        if clear_plan["clear_results_action_feedback"]:
            results_controller.clear_action_feedback()


    def clear_analysis_cache():
        clear_analysis_outputs(app_workflow.clear_analysis_cache(APP_STATE))


    def clear_workflow_objects_for_review():
        clear_plan = app_workflow.clear_workflow_objects_for_review(APP_STATE)
        if clear_plan["disconnect_active_selector"]:
            disconnect_active_selector()
        if clear_plan["close_workspace_figure"]:
            close_workspace_figure()
        if clear_plan["clear_tool_output"]:
            clear_tool_output()


    def reset_tool_view(previous_tool_id=None, next_tool_id=None):
        shell_controller.reset_tool_view(previous_tool_id=previous_tool_id, next_tool_id=next_tool_id)


    def restore_cluster_bundle(cluster_bundle, mark_dirty=False):
        if not cluster_bundle:
            clear_cluster_state(reset_mode=False)
            return
        source_scope, source_name, cluster_state, roi_mask = app_cluster_workflow.restore_cluster_bundle_state(
            APP_STATE,
            cluster_bundle,
        )
        set_base_mask(roi_mask.copy(), source="cluster_artifact_parent", name=source_name, dirty=False)
        if source_name is None:
            APP_STATE["current_mask_name"] = None
        if cluster_bundle.get("active_mask_context"):
            APP_STATE["active_mask_context"] = cluster_bundle.get("active_mask_context")
            APP_STATE["active_mask_origin_map"] = cluster_bundle.get("active_mask_origin_map")
            APP_STATE["active_mask_overlap_mask"] = cluster_bundle.get("active_mask_overlap_mask")
        apply_cluster_state(cluster_state, mark_dirty=mark_dirty)
        set_current_cluster_scope(source_scope, source_name)


    def get_cluster_operation_history(cluster_state=None):
        return cluster_service.get_cluster_operation_history(cluster_state or get_cluster_state() or {})


    def get_cluster_counts_by_id(cluster_state=None):
        return cluster_service.get_cluster_counts_by_id(cluster_state or get_cluster_state() or {})


    def refresh_cluster_action_options():
        return


    def recluster_cluster_subset(
        cluster_ids,
        n_clusters,
        normalize,
        mode,
        method=None,
        included_band_mask=None,
        wavelength_exclusion_metadata=None,
    ):
        state = get_cluster_state()
        if not state:
            raise ValueError("No cluster preparation is available.")
        return cluster_service.recluster_cluster_subset(
            state,
            get_active_cube(),
            cluster_ids,
            n_clusters=int(n_clusters),
            normalize=bool(normalize),
            mode=mode,
            method=method,
            included_band_mask=included_band_mask,
            wavelength_exclusion_metadata=wavelength_exclusion_metadata,
        )


    def get_checked_cluster_ids(cluster_state=None):
        state = cluster_state or get_cluster_state()
        if not state:
            return []
        active_ids = set(get_active_cluster_ids(state))
        pending = APP_STATE.get("pending_cluster_selection")
        if pending is None:
            pending = get_visible_cluster_ids(state)
        return [int(cid) for cid in pending if int(cid) in active_ids]


    def compute_buffered_mask(*args):
        app_mask_workflow.reset_buffered_mask_state(APP_STATE)
        update_summary()


    def update_spectra_selector():
        options = [("Raw cube", "raw")]
        if APP_STATE["corrected_cube_data"] is not None:
            options.append(("Corrected cube", "corrected"))
        spectra_source_selector.options = options
        allowed = [v for _, v in options]
        if get_active_cube_version() not in allowed:
            set_active_cube_version("raw")
        else:
            set_active_cube_version(APP_STATE["spectra_mode"])
        spectra_source_selector.value = APP_STATE["spectra_mode"]


    def update_summary():
        cube = get_active_cube()
        source_label = "Not selected"
        session_kind = "Current workflow session"
        view_context = "Working dataset"
        if APP_STATE["workflow_mode"] == "review_analysis":
            session_kind = "Reviewing saved analysis"
            view_context = "Saved analysis results"
            source_label = f"Saved analysis: {APP_STATE['current_analysis_run_id'] or 'Not selected'}"
        elif APP_STATE["source_mode"] == "new_raw" and APP_STATE["raw_file_path"]:
            source_label = f"Raw path: {APP_STATE['raw_file_path']}"
        elif APP_STATE["current_project"]:
            source_label = f"Project: {APP_STATE['current_project']}"
        cube_text = str(cube.shape) if cube is not None else "Not loaded"
        mask_pixels = get_active_mask_pixels()
        mask_pixels_text = str(mask_pixels) if mask_pixels is not None else "Not available"
        mask_workflow_label = "Whole image" if uses_whole_image() else "Base mask"
        cluster_summary = "Not applicable"
        if APP_STATE["mask_selection_mode"] == "clustered":
            if has_cluster_state():
                active_count = len(get_active_cluster_ids())
                cluster_summary = (
                    f"{len(get_analysis_cluster_ids())} analysis-selected / "
                    f"{len(get_working_cluster_ids())} in working subset / "
                    f"{active_count} active clusters"
                )
            else:
                cluster_summary = "ROI clustering not created yet"
        if APP_STATE["workflow_mode"] == "review_analysis":
            next_step = "Inspect saved results or download the saved report."
        elif not has_loaded_dataset():
            next_step = "Load a dataset to activate mask and preparation tools."
        elif not has_analysis_area():
            next_step = "Choose a mask or switch to whole-image processing in the Masks tool."
        elif not APP_STATE["prepare_started"] and not has_cluster_state():
            next_step = "Use Despiking or Clustering if the active region needs preparation."
        elif not APP_STATE["results_ready"]:
            next_step = "Configure analyses in the Analysis tool and run them."
        else:
            next_step = "Review outputs in the Results tool, then save the analysis run to store its report and assets."
        summary_html.value = ui_presenters.build_session_summary_html(
            session_kind=session_kind,
            view_context=view_context,
            source_label=source_label,
            current_project=APP_STATE["current_project"],
            analysis_area_label=get_analysis_area_label(),
            region_source_label=mask_workflow_label,
            mask_mode_label=("Whole image" if uses_whole_image() else APP_STATE["active_mask_mode"]),
            cluster_summary=cluster_summary,
            spectra_source=APP_STATE["spectra_mode"],
            active_pixels_text=mask_pixels_text,
            active_cube_text=cube_text,
            next_step=next_step,
        )
        render_top_ribbon()
        update_mode_notice()
        render_active_context_summary()


    def render_active_context_summary():
        workspace_display_controller.render_active_context_summary()


    def render_object_tree(context=None):
        workspace_display_controller.render_object_tree(context)


    def get_selected_tool_id():
        return shell_controller.get_selected_tool_id()


    def open_results_view():
        shell_controller.open_results_view()


    def select_tool_context(tool_id):
        shell_controller.select_tool_context(tool_id)


    def get_disabled_tools():
        return shell_controller.get_disabled_tools()


    def select_primary_tab(tab_label):
        shell_controller.select_primary_tab(tab_label)


    def toggle_inspector():
        shell_controller.toggle_inspector()


    def toggle_inspector_pin():
        shell_controller.toggle_inspector_pin()


    def close_inspector(_=None):
        shell_controller.close_inspector(_)


    def render_top_ribbon():
        shell_controller.render_top_ribbon()


    def render_right_inspector():
        shell_controller.render_right_inspector()


    def update_contents_toggle_label(*args):
        shell_controller.update_contents_toggle_label(*args)


    def render_left_sidebar():
        shell_controller.render_left_sidebar()


    def update_mode_notice():
        mode_notice_html.value = ui_presenters.build_review_mode_notice_html(APP_STATE["workflow_mode"])


    def set_workspace_header(title="Image workspace", subtitle=None, badge="canvas"):
        workspace_display_controller.set_workspace_header(title=title, subtitle=subtitle, badge=badge)


    def render_analysis_step_summary():
        results_controller.render_analysis_step_summary()


    def render_results_view():
        results_controller.render_results_view()


    def redraw_current_view(title=None):
        workspace_display_controller.redraw_current_view(title)


    # -------------------------------------------------
    # Widgets — entry / load
    # -------------------------------------------------
    source_mode = data_widgets.source_mode
    load_btn = data_widgets.load_btn
    load_controls_out = data_widgets.load_controls_out
    browser_dir_text = data_widgets.browser_dir_text
    folder_dd = data_widgets.folder_dd
    refresh_folders_btn = data_widgets.refresh_folders_btn
    go_into_btn = data_widgets.go_into_btn
    go_up_btn = data_widgets.go_up_btn
    use_raw_btn = data_widgets.use_raw_btn
    raw_path_text = data_widgets.raw_path_text
    project_dd = data_widgets.project_dd
    mask_dd = data_widgets.mask_dd
    load_project_mask_btn = data_widgets.load_project_mask_btn
    excluded_wavelength_ranges_text = data_widgets.excluded_wavelength_ranges_text
    apply_wavelength_exclusions_btn = data_widgets.apply_wavelength_exclusions_btn
    clear_wavelength_exclusions_btn = data_widgets.clear_wavelength_exclusions_btn
    wavelength_exclusions_status_html = data_widgets.wavelength_exclusions_status_html

    # -------------------------------------------------
    # Mask tool
    # -------------------------------------------------
    mask_help = mask_widgets.mask_help
    create_mask_btn = mask_widgets.create_mask_btn
    edit_mask_btn = mask_widgets.edit_mask_btn
    clear_roi_mask_btn = mask_widgets.clear_roi_mask_btn
    mask_selection_mode_toggle = mask_widgets.mask_selection_mode_toggle
    mask_mode_toggle = mask_widgets.mask_mode_toggle
    buffer_pixels_slider = mask_widgets.buffer_pixels_slider
    recompute_buffer_btn = mask_widgets.recompute_buffer_btn
    save_project_mode = mask_widgets.save_project_mode
    save_project_dd = mask_widgets.save_project_dd
    new_project_name_text = mask_widgets.new_project_name_text
    mask_name_text = mask_widgets.mask_name_text
    save_mask_btn = mask_widgets.save_mask_btn
    import_group_toggle = mask_widgets.import_group_toggle
    import_project_dd = mask_widgets.import_project_dd
    import_mask_dd = mask_widgets.import_mask_dd
    import_mask_name_text = mask_widgets.import_mask_name_text
    import_mask_details_html = mask_widgets.import_mask_details_html
    external_import_confirm_check = mask_widgets.external_import_confirm_check
    align_import_mask_btn = mask_widgets.align_import_mask_btn
    align_left_btn = mask_widgets.align_left_btn
    align_right_btn = mask_widgets.align_right_btn
    align_reset_btn = mask_widgets.align_reset_btn
    align_confirm_btn = mask_widgets.align_confirm_btn
    align_cancel_btn = mask_widgets.align_cancel_btn
    alignment_status_html = mask_widgets.alignment_status_html
    refresh_import_projects_btn = mask_widgets.refresh_import_projects_btn
    preview_import_mask_btn = mask_widgets.preview_import_mask_btn
    import_mask_btn = mask_widgets.import_mask_btn
    active_masks_select = mask_widgets.active_masks_select
    activate_masks_btn = mask_widgets.activate_masks_btn
    clear_active_masks_btn = mask_widgets.clear_active_masks_btn
    active_masks_status_html = mask_widgets.active_masks_status_html
    save_preview_mask_btn = mask_widgets.save_preview_mask_btn
    save_preview_apply_btn = mask_widgets.save_preview_apply_btn
    save_preview_add_btn = mask_widgets.save_preview_add_btn
    import_project_name_text = widgets.Text(
        value="",
        placeholder="New project name",
        description="Project:",
        layout=widgets.Layout(width="100%"),
        style={"description_width": "68px"},
    )
    save_project_for_import_btn = widgets.Button(
        description="Save project",
        button_style="primary",
        layout=widgets.Layout(width="auto", min_width="0"),
    )
    create_rectangle_mask_btn = widgets.Button(description="Rectangle", button_style="primary")
    create_polygon_mask_btn = widgets.Button(description="Polygon")
    create_brush_mask_btn = widgets.Button(description="Brush")
    cluster_project_name_text = clustering_widgets.cluster_project_name_text
    recovery_project_name_text = clustering_widgets.recovery_project_name_text
    cluster_count_slider = clustering_widgets.cluster_count_slider
    cluster_method_dropdown = clustering_widgets.cluster_method_dropdown
    cluster_method_help_html = clustering_widgets.cluster_method_help_html
    cluster_normalize_checkbox = clustering_widgets.cluster_normalize_checkbox
    cluster_view_toggle = clustering_widgets.cluster_view_toggle
    cluster_show_mean_checkbox = clustering_widgets.cluster_show_mean_checkbox
    cluster_show_mode_checkbox = clustering_widgets.cluster_show_mode_checkbox
    cluster_overlay_alpha_slider = clustering_widgets.cluster_overlay_alpha_slider
    cluster_overlay_alpha_slider.value = float(APP_STATE.get("cluster_overlay_alpha", 0.8) or 0.8)
    cluster_roi_btn = clustering_widgets.cluster_roi_btn
    merge_selected_clusters_btn = clustering_widgets.merge_selected_clusters_btn
    recluster_subset_btn = clustering_widgets.recluster_subset_btn
    discard_clusters_btn = clustering_widgets.discard_clusters_btn
    apply_cluster_selection_btn = clustering_widgets.apply_cluster_selection_btn
    apply_cluster_name_changes_btn = clustering_widgets.apply_cluster_name_changes_btn
    use_selected_subset_btn = clustering_widgets.use_selected_subset_btn
    reset_working_subset_btn = clustering_widgets.reset_working_subset_btn
    reset_clustering_btn = clustering_widgets.reset_clustering_btn
    derived_mask_name_text = clustering_widgets.derived_mask_name_text
    set_selection_as_active_mask_btn = clustering_widgets.set_selection_as_active_mask_btn
    replace_selection_subset_btn = clustering_widgets.replace_selection_subset_btn
    selection_replace_mask_dd = clustering_widgets.selection_replace_mask_dd
    update_prepared_mask_btn = clustering_widgets.update_prepared_mask_btn
    save_prepared_mask_btn = clustering_widgets.save_prepared_mask_btn
    saved_cluster_artifact_dd = clustering_widgets.saved_cluster_artifact_dd
    cluster_artifact_name_text = clustering_widgets.cluster_artifact_name_text
    load_saved_clustering_btn = clustering_widgets.load_saved_clustering_btn
    save_clustering_snapshot_btn = clustering_widgets.save_clustering_snapshot_btn
    update_clustering_snapshot_btn = clustering_widgets.update_clustering_snapshot_btn
    save_project_for_cluster_btn = clustering_widgets.save_project_for_cluster_btn
    save_pending_project_btn = clustering_widgets.save_pending_project_btn
    cluster_controls_out = clustering_widgets.cluster_controls_out
    cleanup_help = cleanup_widgets.cleanup_help
    cleanup_mode_toggle = cleanup_widgets.cleanup_mode_toggle
    cleanup_source_mask_dd = cleanup_widgets.cleanup_source_mask_dd
    cleanup_cluster_select = cleanup_widgets.cleanup_cluster_select
    cleanup_select_all_clusters_btn = cleanup_widgets.cleanup_select_all_clusters_btn
    cleanup_deselect_all_clusters_btn = cleanup_widgets.cleanup_deselect_all_clusters_btn
    cleanup_threshold_mode_toggle = cleanup_widgets.cleanup_threshold_mode_toggle
    cleanup_remove_percent_slider = cleanup_widgets.cleanup_remove_percent_slider
    cleanup_absolute_threshold_text = cleanup_widgets.cleanup_absolute_threshold_text
    cleanup_apply_step_btn = cleanup_widgets.cleanup_apply_step_btn
    cleanup_undo_btn = cleanup_widgets.cleanup_undo_btn
    cleanup_reset_btn = cleanup_widgets.cleanup_reset_btn
    cleanup_mask_name_text = cleanup_widgets.cleanup_mask_name_text
    cleanup_update_mask_btn = cleanup_widgets.cleanup_update_mask_btn
    cleanup_set_active_mask_btn = cleanup_widgets.cleanup_set_active_mask_btn
    cleanup_save_mask_btn = cleanup_widgets.cleanup_save_mask_btn
    cleanup_replace_subset_btn = cleanup_widgets.cleanup_replace_subset_btn
    cleanup_cluster_artifact_name_text = cleanup_widgets.cleanup_cluster_artifact_name_text
    cleanup_save_cluster_artifact_btn = cleanup_widgets.cleanup_save_cluster_artifact_btn
    cleanup_update_cluster_artifact_btn = cleanup_widgets.cleanup_update_cluster_artifact_btn
    cleanup_project_name_text = cleanup_widgets.cleanup_project_name_text
    save_project_for_cleanup_btn = cleanup_widgets.save_project_for_cleanup_btn

    # -------------------------------------------------
    # Prepare tool
    # -------------------------------------------------
    despiking_help = despiking_widgets.despiking_help
    clustering_help = clustering_widgets.clustering_help
    view_raw_btn = despiking_widgets.view_raw_btn
    run_despiking_btn = despiking_widgets.run_despiking_btn
    load_saved_spikes_btn = despiking_widgets.load_saved_spikes_btn
    spike_threshold = despiking_widgets.spike_threshold
    spike_threshold_hint = despiking_widgets.spike_threshold_hint
    spike_stats_html = despiking_widgets.spike_stats_html
    spectra_source_selector = despiking_widgets.spectra_source_selector
    # -------------------------------------------------
    # Analysis setup tool
    # -------------------------------------------------
    analysis_help = analysis_widgets.analysis_help
    analysis_area_mode = analysis_widgets.analysis_area_mode
    analysis_orientation = analysis_widgets.analysis_orientation
    regions_slider = analysis_widgets.regions_slider
    cluster_regions_html = analysis_widgets.cluster_regions_html
    analysis_area_controls_out = analysis_widgets.analysis_area_controls_out
    analysis_checks = analysis_widgets.analysis_checks
    run_selected_analyses_btn = analysis_widgets.run_selected_analyses_btn

    # -------------------------------------------------
    # Results tool
    # -------------------------------------------------
    results_help = results_widgets.results_help
    save_analysis_run_btn = results_widgets.save_analysis_run_btn
    save_analysis_as_new_btn = results_widgets.save_analysis_as_new_btn
    download_report_btn = results_widgets.download_report_btn
    open_output_folder_btn = results_widgets.open_output_folder_btn
    results_project_name_text = widgets.Text(
        value="",
        placeholder="new project name",
        description="",
        layout=widgets.Layout(width="100%"),
    )
    results_save_project_btn = widgets.Button(
        description="Save project and continue",
        button_style="primary",
        layout=widgets.Layout(width="auto", min_width="0"),
    )
    results_mask_name_text = widgets.Text(
        value="",
        placeholder="mask name",
        description="",
        layout=widgets.Layout(width="100%"),
    )
    results_save_mask_btn = widgets.Button(
        description="Save mask and continue",
        button_style="primary",
        layout=widgets.Layout(width="auto", min_width="0"),
    )
    results_artifact_name_text = widgets.Text(
        value="",
        placeholder="cluster artifact name",
        description="",
        layout=widgets.Layout(width="100%"),
    )
    results_save_artifact_btn = widgets.Button(
        description="Save artifact and continue",
        button_style="primary",
        layout=widgets.Layout(width="auto", min_width="0"),
    )

    # -------------------------------------------------
    # Saved items browser
    # -------------------------------------------------
    saved_project_dd = saved_widgets.saved_project_dd
    saved_analysis_run_dd = saved_widgets.saved_analysis_run_dd
    open_saved_analysis_btn = saved_widgets.open_saved_analysis_btn
    saved_runs_info_html = saved_widgets.saved_runs_info_html

    compact_action_buttons = [
        load_btn,
        apply_wavelength_exclusions_btn,
        clear_wavelength_exclusions_btn,
        refresh_folders_btn,
        go_into_btn,
        go_up_btn,
        use_raw_btn,
        load_project_mask_btn,
        create_mask_btn,
        edit_mask_btn,
        clear_roi_mask_btn,
        save_mask_btn,
        refresh_import_projects_btn,
        preview_import_mask_btn,
        import_mask_btn,
        align_import_mask_btn,
        align_left_btn,
        align_right_btn,
        align_reset_btn,
        align_confirm_btn,
        align_cancel_btn,
        save_project_for_import_btn,
        activate_masks_btn,
        clear_active_masks_btn,
        save_preview_mask_btn,
        save_preview_apply_btn,
        save_preview_add_btn,
        cluster_roi_btn,
        merge_selected_clusters_btn,
        recluster_subset_btn,
        discard_clusters_btn,
        apply_cluster_selection_btn,
        reset_working_subset_btn,
        reset_clustering_btn,
        set_selection_as_active_mask_btn,
        replace_selection_subset_btn,
        update_prepared_mask_btn,
        load_saved_clustering_btn,
        save_clustering_snapshot_btn,
        update_clustering_snapshot_btn,
        save_prepared_mask_btn,
        view_raw_btn,
        run_despiking_btn,
        run_selected_analyses_btn,
        save_analysis_run_btn,
        save_analysis_as_new_btn,
        download_report_btn,
        open_output_folder_btn,
        open_saved_analysis_btn,
        cleanup_replace_subset_btn,
        cleanup_update_mask_btn,
        cleanup_save_cluster_artifact_btn,
        cleanup_update_cluster_artifact_btn,
    ]
    for button in compact_action_buttons:
        button.layout.width = "auto"
        button.layout.min_width = "0"
    load_btn.layout.width = "150px"
    refresh_folders_btn.layout.width = "92px"
    go_up_btn.layout.width = "72px"
    go_into_btn.layout.width = "82px"
    use_raw_btn.layout.width = "150px"
    refresh_manager = RefreshManager(
        state=APP_STATE,
        project_root=PROJECT_ROOT,
        project_dd=project_dd,
        save_project_dd=save_project_dd,
        saved_project_dd=saved_project_dd,
        mask_dd=mask_dd,
        saved_cluster_artifact_dd=saved_cluster_artifact_dd,
        saved_analysis_run_dd=saved_analysis_run_dd,
        browser_dir_text=browser_dir_text,
        folder_dd=folder_dd,
        raw_path_text=raw_path_text,
        render_object_tree=lambda: render_object_tree(),
        get_current_cluster_scope=lambda: get_current_cluster_scope(),
    )

    # -------------------------------------------------
    # Refresh helpers
    # -------------------------------------------------
    def refresh_projects(*args):
        refresh_manager.refresh_projects(*args)


    def refresh_masks(*args):
        refresh_manager.refresh_masks(*args)
        refresh_active_mask_widgets()


    def _mask_option_values(options):
        values = []
        for option in list(options or []):
            if isinstance(option, tuple) and len(option) >= 2:
                values.append(option[1])
            else:
                values.append(option)
        return [value for value in values if value not in (None, "")]


    def refresh_active_mask_widgets():
        project_name = APP_STATE.get("current_project") or project_dd.value
        mask_names = []
        if project_name:
            try:
                mask_names = list_masks(PROJECT_ROOT, project_name)
            except Exception:
                mask_names = _mask_option_values(getattr(mask_dd, "options", []))
        active_context = APP_STATE.get("active_mask_context") or {}
        active_names = list(active_context.get("active_mask_names") or [])
        active_masks_select.options = [(name, name) for name in mask_names]
        valid_active = tuple(name for name in active_names if name in mask_names)
        if valid_active:
            active_masks_select.value = valid_active
        else:
            active_masks_select.value = tuple()
        cleanup_names = list((APP_STATE.get("active_masks") or {}).keys())
        cleanup_options = [(name, name) for name in cleanup_names]
        selection_replace_mask_dd.options = cleanup_options
        if cleanup_options:
            replace_values = [value for _, value in cleanup_options]
            if selection_replace_mask_dd.value not in replace_values:
                selection_replace_mask_dd.value = replace_values[0]
        else:
            selection_replace_mask_dd.value = None
        cleanup_source_mask_dd.options = cleanup_options
        valid_values = [value for _, value in cleanup_options]
        cleanup_source_state = app_cleanup_workflow.sync_cleanup_source_options(APP_STATE, valid_values)
        cleanup_source_mask_dd.value = cleanup_source_state["selected_value"]
        if cleanup_source_state["undo_reset"]:
            cleanup_undo_btn.disabled = True
        if active_names:
            joint_pixels = int(active_context.get("joint_pixel_count", 0) or 0)
            overlap = dict(active_context.get("overlap") or {})
            overlap_pixels = int(overlap.get("overlap_pixel_count", 0) or 0)
            warning = ""
            if overlap_pixels > 0:
                warning = (
                    f"<br><span style='color:#8a5a00;'><b>Overlap warning:</b> "
                    f"{overlap_pixels:,} pixels belong to more than one active mask and are labeled as __overlap__ in provenance.</span>"
                )
            active_masks_status_html.value = (
                "<div style='padding:8px;border:1px solid #d6e2df;border-radius:8px;background:#fbfcfd;'>"
                f"<b>{len(active_names)} active mask{'s' if len(active_names) != 1 else ''}</b><br>"
                f"{', '.join(active_names)}<br>"
                f"Joint pixels: {joint_pixels:,}{warning}</div>"
            )
        else:
            active_masks_status_html.value = "<i>No saved masks are active for joint analysis.</i>"


    def refresh_cluster_artifacts(*args):
        refresh_manager.refresh_cluster_artifacts(*args)


    def refresh_saved_analysis_runs(*args):
        refresh_manager.refresh_saved_analysis_runs(*args)


    # -------------------------------------------------
    # Render helpers
    # -------------------------------------------------
    def render_load_controls(*args):
        shell_controller.render_load_controls(*args)


    def render_mask_save_controls(*args):
        shell_controller.render_mask_save_controls(*args)


    def render_cluster_controls(*args):
        shell_controller.render_cluster_controls(*args)


    def render_analysis_area_controls(*args):
        shell_controller.render_analysis_area_controls(*args)


    def build_prepare_base_summary_html():
        base_mask = get_base_mask()
        prepared_mask = get_active_mask()
        prepared_pixels = int(np.asarray(prepared_mask).astype(bool).sum()) if prepared_mask is not None else 0
        mask_label = "Whole image" if uses_whole_image() else (APP_STATE["current_mask_name"] or "Unsaved mask")
        spectra_label = "Corrected cube" if APP_STATE["spectra_mode"] == "corrected" else "Raw cube"
        despike_label = "Despiked/corrected cube available" if has_corrected_cube() else "No corrected cube yet"
        return ui_presenters.build_prepare_base_summary_html(
            mask_label=mask_label,
            prepared_pixels=prepared_pixels,
            spectra_label=spectra_label,
            despike_label=despike_label,
        )


    def sync_spectral_cleanup_mode_controls():
        options = [("Active mask", "mask")]
        cluster_state = get_cluster_state()
        if has_cluster_state():
            selected_cluster_ids = get_analysis_cluster_ids(cluster_state)
            cluster_label = "Selected clusters" if selected_cluster_ids else "Cluster artifact"
            options.append((cluster_label, "clusters"))
        cleanup_mode_toggle.options = options
        valid_values = {value for _, value in options}
        if cleanup_mode_toggle.value not in valid_values:
            cleanup_mode_toggle.value = "clusters" if "clusters" in valid_values else "mask"


    def get_spectral_cleanup_source_signature():
        mode = cleanup_mode_toggle.value
        cube = get_active_cube()
        cluster_state = get_cluster_state()
        cleanup_source = cleanup_source_mask_dd.value if cleanup_source_mask_dd.value is not None else APP_STATE.get("cleanup_source_mask_name")
        if mode == "clusters" and has_cluster_state():
            cleanup_region_options = app_cleanup_workflow.build_cleanup_cluster_region_options(
                APP_STATE,
                cluster_state=cluster_state,
                active_cluster_ids=get_active_cluster_ids(cluster_state),
                cluster_name_provider=get_cluster_display_name,
            )
            app_cleanup_workflow.sync_cleanup_cluster_region_selection(APP_STATE, cleanup_region_options)
        return app_cleanup_workflow.build_cleanup_source_signature(
            APP_STATE,
            mode=mode,
            cube=cube,
            active_mask=get_active_mask(),
            uses_whole_image=uses_whole_image(),
            cleanup_source_name=cleanup_source,
            cluster_state=cluster_state,
            analysis_cluster_ids=get_analysis_cluster_ids(cluster_state),
            active_cluster_ids=get_active_cluster_ids(cluster_state),
        )


    def build_spectral_cleanup_input_summary_html():
        mode = cleanup_mode_toggle.value
        cluster_state = get_cluster_state()
        return app_cleanup_workflow.build_input_summary_html(
            APP_STATE,
            mode=mode,
            has_cluster_state=has_cluster_state(),
            cluster_state=cluster_state,
            selected_cluster_ids=get_analysis_cluster_ids(cluster_state),
            cleanup_source_name=cleanup_source_mask_dd.value or APP_STATE.get("cleanup_source_mask_name"),
            cluster_name_provider=get_cluster_display_name,
            cluster_color_provider=get_cluster_color,
        )


    def build_spectral_cleanup_preview_summary_html():
        return app_cleanup_workflow.build_preview_summary_html(
            APP_STATE,
            preview_stale=is_spectral_cleanup_preview_stale(),
            cluster_state=get_cluster_state(),
            cluster_name_provider=get_cluster_display_name,
        )


    def is_spectral_cleanup_preview_stale():
        return app_cleanup_workflow.is_preview_stale(
            APP_STATE.get("spectral_cleanup_state"),
            threshold_mode=cleanup_threshold_mode_toggle.value,
            threshold_value=float(
                cleanup_absolute_threshold_text.value
                if cleanup_threshold_mode_toggle.value == "absolute"
                else cleanup_remove_percent_slider.value
            ),
        )


    def workflow_view():
        return shell_controller.workflow_view()


    def saved_runs_view():
        return shell_controller.saved_runs_view()

    def render_entry_content(*args):
        shell_controller.render_entry_content(*args)


    def go_to_next_step(_=None):
        shell_controller.go_to_next_step(_)


    def refresh_visible_ui():
        shell_controller.refresh_visible_ui()


    workspace_display_controller = ui_controllers.WorkspaceDisplayController(
        state=APP_STATE,
        active_context_output=active_context_out,
        object_tree_output=object_tree_out,
        main_view_output=main_view_out,
        output_manager=output_manager,
        get_active_context=get_active_context,
        render_top_ribbon=render_top_ribbon,
        get_display_mask=get_display_mask,
        uses_whole_image=uses_whole_image,
        mask_options_provider=lambda: getattr(mask_dd, "options", []),
        saved_analysis_options_provider=lambda: getattr(saved_analysis_run_dd, "options", []),
    )


    shell_controller = ui_controllers.AppShellController(
        state=APP_STATE,
        clear_tool_output=clear_tool_output,
        disconnect_active_selector=disconnect_active_selector,
        close_workspace_figure=close_workspace_figure,
        set_workspace_header=set_workspace_header,
        close_all_figures=lambda: plt.close("all"),
        redraw_current_view=redraw_current_view,
        get_max_unlocked_workflow_step=get_max_unlocked_workflow_step,
        has_loaded_dataset=has_loaded_dataset,
        workflow_controls={
            "source_mode": source_mode,
            "load_controls_out": load_controls_out,
            "load_btn": load_btn,
            "raw_path_text": raw_path_text,
            "browser_dir_text": browser_dir_text,
            "refresh_folders_btn": refresh_folders_btn,
            "folder_dd": folder_dd,
            "go_up_btn": go_up_btn,
            "go_into_btn": go_into_btn,
            "use_raw_btn": use_raw_btn,
            "project_dd": project_dd,
            "excluded_wavelength_ranges_text": excluded_wavelength_ranges_text,
            "apply_wavelength_exclusions_btn": apply_wavelength_exclusions_btn,
            "clear_wavelength_exclusions_btn": clear_wavelength_exclusions_btn,
            "wavelength_exclusions_status_html": wavelength_exclusions_status_html,
            "mask_help": mask_help,
            "edit_mask_btn": edit_mask_btn,
            "clear_roi_mask_btn": clear_roi_mask_btn,
            "save_project_mode": save_project_mode,
            "save_project_dd": save_project_dd,
            "new_project_name_text": new_project_name_text,
            "mask_name_text": mask_name_text,
            "save_mask_btn": save_mask_btn,
            "import_group_toggle": import_group_toggle,
            "create_mask_btn": create_mask_btn,
            "create_rectangle_mask_btn": create_rectangle_mask_btn,
            "create_polygon_mask_btn": create_polygon_mask_btn,
            "create_brush_mask_btn": create_brush_mask_btn,
            "mask_editor_controls_out": mask_editor_controls_out,
            "mask_dd": mask_dd,
            "load_project_mask_btn": load_project_mask_btn,
            "import_project_dd": import_project_dd,
            "import_mask_dd": import_mask_dd,
            "import_mask_name_text": import_mask_name_text,
            "import_mask_details_html": import_mask_details_html,
            "external_import_confirm_check": external_import_confirm_check,
            "align_import_mask_btn": align_import_mask_btn,
            "align_left_btn": align_left_btn,
            "align_right_btn": align_right_btn,
            "align_reset_btn": align_reset_btn,
            "align_confirm_btn": align_confirm_btn,
            "align_cancel_btn": align_cancel_btn,
            "alignment_status_html": alignment_status_html,
            "refresh_import_projects_btn": refresh_import_projects_btn,
            "preview_import_mask_btn": preview_import_mask_btn,
            "import_mask_btn": import_mask_btn,
            "import_project_name_text": import_project_name_text,
            "save_project_for_import_btn": save_project_for_import_btn,
            "active_masks_select": active_masks_select,
            "activate_masks_btn": activate_masks_btn,
            "clear_active_masks_btn": clear_active_masks_btn,
            "active_masks_status_html": active_masks_status_html,
            "save_preview_mask_btn": save_preview_mask_btn,
            "save_preview_apply_btn": save_preview_apply_btn,
            "save_preview_add_btn": save_preview_add_btn,
            "despiking_help": despiking_help,
            "spike_threshold": spike_threshold,
            "spike_threshold_hint": spike_threshold_hint,
            "view_raw_btn": view_raw_btn,
            "run_despiking_btn": run_despiking_btn,
            "load_saved_spikes_btn": load_saved_spikes_btn,
            "spike_stats_html": spike_stats_html,
            "spectra_source_selector": spectra_source_selector,
            "clustering_help": clustering_help,
            "cluster_controls_out": cluster_controls_out,
            "cluster_count_slider": cluster_count_slider,
            "cluster_method_dropdown": cluster_method_dropdown,
            "cluster_method_help_html": cluster_method_help_html,
            "cluster_normalize_checkbox": cluster_normalize_checkbox,
            "cluster_view_toggle": cluster_view_toggle,
            "cluster_show_mean_checkbox": cluster_show_mean_checkbox,
            "cluster_show_mode_checkbox": cluster_show_mode_checkbox,
            "cluster_overlay_alpha_slider": cluster_overlay_alpha_slider,
            "cluster_roi_btn": cluster_roi_btn,
            "merge_selected_clusters_btn": merge_selected_clusters_btn,
            "recluster_subset_btn": recluster_subset_btn,
            "discard_clusters_btn": discard_clusters_btn,
            "reset_working_subset_btn": reset_working_subset_btn,
            "reset_clustering_btn": reset_clustering_btn,
            "derived_mask_name_text": derived_mask_name_text,
            "set_selection_as_active_mask_btn": set_selection_as_active_mask_btn,
            "replace_selection_subset_btn": replace_selection_subset_btn,
            "selection_replace_mask_dd": selection_replace_mask_dd,
            "update_prepared_mask_btn": update_prepared_mask_btn,
            "save_prepared_mask_btn": save_prepared_mask_btn,
            "saved_cluster_artifact_dd": saved_cluster_artifact_dd,
            "cluster_artifact_name_text": cluster_artifact_name_text,
            "load_saved_clustering_btn": load_saved_clustering_btn,
            "save_clustering_snapshot_btn": save_clustering_snapshot_btn,
            "update_clustering_snapshot_btn": update_clustering_snapshot_btn,
            "cluster_project_name_text": cluster_project_name_text,
            "save_project_for_cluster_btn": save_project_for_cluster_btn,
            "apply_cluster_selection_btn": apply_cluster_selection_btn,
            "apply_cluster_name_changes_btn": apply_cluster_name_changes_btn,
            "cleanup_mode_toggle": cleanup_mode_toggle,
            "cleanup_help": cleanup_help,
            "cleanup_source_mask_dd": cleanup_source_mask_dd,
            "cleanup_cluster_select": cleanup_cluster_select,
            "cleanup_select_all_clusters_btn": cleanup_select_all_clusters_btn,
            "cleanup_deselect_all_clusters_btn": cleanup_deselect_all_clusters_btn,
            "cleanup_threshold_mode_toggle": cleanup_threshold_mode_toggle,
            "cleanup_remove_percent_slider": cleanup_remove_percent_slider,
            "cleanup_absolute_threshold_text": cleanup_absolute_threshold_text,
            "cleanup_apply_step_btn": cleanup_apply_step_btn,
            "cleanup_undo_btn": cleanup_undo_btn,
            "cleanup_reset_btn": cleanup_reset_btn,
            "cleanup_mask_name_text": cleanup_mask_name_text,
            "cleanup_update_mask_btn": cleanup_update_mask_btn,
            "cleanup_set_active_mask_btn": cleanup_set_active_mask_btn,
            "cleanup_save_mask_btn": cleanup_save_mask_btn,
            "cleanup_replace_subset_btn": cleanup_replace_subset_btn,
            "cleanup_cluster_artifact_name_text": cleanup_cluster_artifact_name_text,
            "cleanup_save_cluster_artifact_btn": cleanup_save_cluster_artifact_btn,
            "cleanup_update_cluster_artifact_btn": cleanup_update_cluster_artifact_btn,
            "cleanup_project_name_text": cleanup_project_name_text,
            "save_project_for_cleanup_btn": save_project_for_cleanup_btn,
            "analysis_help": analysis_help,
            "analysis_area_mode": analysis_area_mode,
            "analysis_area_controls_out": analysis_area_controls_out,
            "analysis_orientation": analysis_orientation,
            "regions_slider": regions_slider,
            "cluster_regions_html": cluster_regions_html,
            "analysis_checks": analysis_checks,
            "run_selected_analyses_btn": run_selected_analyses_btn,
            "analyze_run_out": analyze_run_out,
            "saved_project_dd": saved_project_dd,
            "saved_analysis_run_dd": saved_analysis_run_dd,
            "open_saved_analysis_btn": open_saved_analysis_btn,
            "saved_run_preview_out": saved_run_preview_out,
            "saved_runs_info_html": saved_runs_info_html,
            "recovery_project_name_text": recovery_project_name_text,
            "save_pending_project_btn": save_pending_project_btn,
            "results_project_name_text": results_project_name_text,
            "results_save_project_btn": results_save_project_btn,
            "results_mask_name_text": results_mask_name_text,
            "results_save_mask_btn": results_save_mask_btn,
            "results_artifact_name_text": results_artifact_name_text,
            "results_save_artifact_btn": results_save_artifact_btn,
            "results_help": results_help,
            "save_analysis_run_btn": save_analysis_run_btn,
            "save_analysis_as_new_btn": save_analysis_as_new_btn,
            "download_report_btn": download_report_btn,
            "open_output_folder_btn": open_output_folder_btn,
            "results_action_out": results_action_out,
            "results_out": results_out,
        },
        workflow_callbacks={
            "get_active_context": get_active_context,
            "get_analysis_save_status": lambda: get_analysis_save_status(APP_STATE),
            "suggest_new_project_name": suggest_new_project_name,
            "sync_spectral_cleanup_mode_controls": sync_spectral_cleanup_mode_controls,
            "get_image_mask_shape": get_image_mask_shape,
            "has_mask": has_mask,
            "mask_needs_save": mask_needs_save,
            "get_mask_save_status": lambda: get_mask_save_status(APP_STATE),
            "get_analysis_area_label": get_analysis_area_label,
            "get_active_mask_pixels": get_active_mask_pixels,
            "has_analysis_area": has_analysis_area,
            "build_prepare_base_summary_html": build_prepare_base_summary_html,
            "cleanup_auto_refresh_preview": lambda: spectral_cleanup_controller.auto_refresh_preview(),
            "build_spectral_cleanup_input_summary_html": build_spectral_cleanup_input_summary_html,
            "build_spectral_cleanup_preview_summary_html": build_spectral_cleanup_preview_summary_html,
            "is_spectral_cleanup_preview_stale": is_spectral_cleanup_preview_stale,
            "get_cleanup_cluster_artifact_save_status": lambda: get_cleanup_cluster_artifact_save_status(APP_STATE),
            "get_pending_project_action": get_pending_project_action,
            "has_cluster_state": has_cluster_state,
            "refresh_cluster_means_from_state": refresh_cluster_means_from_state,
            "get_cluster_state": get_cluster_state,
            "get_active_cluster_ids": get_active_cluster_ids,
            "get_visible_cluster_ids": get_visible_cluster_ids,
            "update_cluster_name_apply_button": lambda: clustering_controller.update_name_apply_button(),
            "get_base_preparation_mask": get_base_preparation_mask,
            "get_working_cluster_ids": get_working_cluster_ids,
            "get_cluster_counts_by_id": get_cluster_counts_by_id,
            "get_cluster_operation_history": get_cluster_operation_history,
            "get_cluster_display_name": get_cluster_display_name,
            "get_cluster_color": get_cluster_color,
            "get_cluster_colors": get_cluster_colors,
            "update_pending_cluster_selection": lambda change: clustering_controller.update_pending_selection(change),
            "update_pending_cluster_name": lambda cluster_id, change: clustering_controller.update_pending_name(cluster_id, change),
            "get_ui_figure_size": get_ui_figure_size,
            "render_cluster_output_figures": lambda: clustering_controller.render_cluster_output_figures(),
            "get_analysis_cluster_ids": get_analysis_cluster_ids,
            "get_current_cluster_scope": get_current_cluster_scope,
        },
        render_analysis_step_summary=render_analysis_step_summary,
        render_results_view=render_results_view,
        top_ribbon_output=top_ribbon_out,
        right_inspector_output=right_inspector_out,
        left_sidebar_output=left_sidebar_out,
        main_view_output=main_view_out,
        status_html=status_html,
        transient_output_widgets=(
            prepare_out,
            analyze_run_out,
            results_out,
            results_action_out,
            saved_run_preview_out,
            tool_output_out,
            main_view_out,
        ),
        workflow_nav_html=workflow_nav_html,
        workflow_rail_html=workflow_rail_html,
        next_step_button=next_step_btn,
        close_inspector_button=close_inspector_btn,
        pin_inspector_button=pin_inspector_btn,
        contents_toggle=contents_toggle,
        mode_section=mode_section,
        navigation_section=navigation_section,
        entry_content_output=entry_content_out,
        object_tree_output=object_tree_out,
        active_context_output=active_context_out,
        on_save_project=save_current_project_from_status,
    )


    def project_recovery_handlers():
        return {
            "save_clustering_snapshot": clustering_controller.save_clustering_snapshot,
            "save_prepared_selection_as_mask": clustering_controller.save_prepared_selection_as_mask,
            "save_prepared_selection_as_mask_apply_current": clustering_controller.save_prepared_selection_and_apply_as_current,
            "save_prepared_selection_as_mask_replace_subset": clustering_controller.save_prepared_selection_and_replace_active_subset,
            "save_analysis_run": save_analysis_run_action,
            "save_spectral_cleanup_mask": spectral_cleanup_controller.save_current_result_as_mask,
            "save_spectral_cleanup_mask_apply_current": spectral_cleanup_controller.save_current_result_and_apply_as_current,
            "save_spectral_cleanup_mask_replace_subset": spectral_cleanup_controller.save_current_result_and_replace_active_subset,
            "save_spectral_cleanup_cluster_artifact": spectral_cleanup_controller.save_current_result_as_cluster_artifact,
        }


    project_recovery_controller = ui_controllers.ProjectRecoveryController(
        state=APP_STATE,
        project_root=PROJECT_ROOT,
        button_loading=button_loading,
        set_status=set_status,
        get_selected_tool_id=get_selected_tool_id,
        select_tool_context=select_tool_context,
        refresh_projects=refresh_projects,
        refresh_masks=refresh_masks,
        refresh_cluster_artifacts=refresh_cluster_artifacts,
        sync_project_dropdowns=sync_project_dropdowns,
        update_summary=update_summary,
        refresh_visible_ui=refresh_visible_ui,
        render_cluster_controls=render_cluster_controls,
        get_cluster_state=get_cluster_state,
        spike_threshold=spike_threshold,
        recovery_project_name_text=recovery_project_name_text,
        new_project_name_text=new_project_name_text,
        cluster_project_name_text=cluster_project_name_text,
        save_pending_project_button=save_pending_project_btn,
        save_project_for_cluster_button=save_project_for_cluster_btn,
        handlers_provider=project_recovery_handlers,
    )


    clustering_controller = ui_controllers.ClusteringController(
        state=APP_STATE,
        project_root=PROJECT_ROOT,
        cluster_service=cluster_service,
        cluster_button=cluster_roi_btn,
        merge_clusters_button=merge_selected_clusters_btn,
        recluster_subset_button=recluster_subset_btn,
        reset_clustering_button=reset_clustering_btn,
        cluster_count_slider=cluster_count_slider,
        cluster_method_dropdown=cluster_method_dropdown,
        cluster_normalize_checkbox=cluster_normalize_checkbox,
        cluster_show_mean_checkbox=cluster_show_mean_checkbox,
        cluster_show_mode_checkbox=cluster_show_mode_checkbox,
        cluster_view_toggle=cluster_view_toggle,
        cluster_overlay_alpha_slider=cluster_overlay_alpha_slider,
        apply_cluster_selection_button=apply_cluster_selection_btn,
        apply_cluster_name_changes_button=apply_cluster_name_changes_btn,
        save_prepared_mask_button=save_prepared_mask_btn,
        save_cluster_artifact_button=save_clustering_snapshot_btn,
        update_cluster_artifact_button=update_clustering_snapshot_btn,
        load_cluster_artifact_button=load_saved_clustering_btn,
        button_loading=button_loading,
        set_status=set_status,
        get_active_cube=get_active_cube,
        get_base_preparation_mask=get_base_preparation_mask,
        get_checked_cluster_ids=get_checked_cluster_ids,
        build_cluster_state_from_initial_result=build_cluster_state_from_initial_result,
        apply_cluster_state=apply_cluster_state,
        clear_analysis_cache=clear_analysis_cache,
        apply_spectrum_display_mode=lambda mode: apply_spectrum_display_mode(mode),
        render_cluster_controls=lambda: render_cluster_controls(),
        display_tool_figures=display_tool_figures,
        get_selected_tool_id=get_selected_tool_id,
        has_loaded_dataset=has_loaded_dataset,
        has_analysis_area=has_analysis_area,
        queue_project_recovery_for_clustering=queue_project_recovery_for_clustering,
        has_cluster_state=has_cluster_state,
        get_active_mask=get_active_mask,
        get_cluster_state=get_cluster_state,
        sync_analysis_mask_from_clusters=sync_analysis_mask_from_clusters,
        get_active_cluster_ids=get_active_cluster_ids,
        get_visible_cluster_ids=get_visible_cluster_ids,
        get_analysis_cluster_ids=get_analysis_cluster_ids,
        get_cluster_display_name=get_cluster_display_name,
        get_cluster_color=get_cluster_color,
        get_cluster_colors=get_cluster_colors,
        get_cluster_operation_history=get_cluster_operation_history,
        get_base_mask=get_base_mask,
        get_current_cluster_scope=get_current_cluster_scope,
        get_ui_figure_size=get_ui_figure_size,
        refresh_cluster_action_options=refresh_cluster_action_options,
        set_base_mask=set_base_mask,
        clear_prepare_cache=clear_prepare_cache,
        compute_buffered_mask=compute_buffered_mask,
        update_spectra_selector=update_spectra_selector,
        update_summary=update_summary,
        refresh_visible_ui=refresh_visible_ui,
        redraw_current_view=redraw_current_view,
        sync_analysis_target_mode=sync_analysis_target_mode,
        sync_analysis_area_mode_default=sync_analysis_area_mode_default,
        restore_cluster_bundle=restore_cluster_bundle,
        get_pending_project_action=get_pending_project_action,
        clear_pending_project_action=clear_pending_project_action,
        refresh_masks=refresh_masks,
        refresh_cluster_artifacts=refresh_cluster_artifacts,
        sync_saved_artifact_selection=sync_saved_artifact_selection,
        set_active_masks_from_names=lambda names: set_active_masks_from_names(names),
        refresh_active_mask_widgets=refresh_active_mask_widgets,
        continue_save_analysis_run=lambda: save_analysis_run_action(),
        derived_mask_name_text=derived_mask_name_text,
        selection_replace_mask_dd=selection_replace_mask_dd,
        update_prepared_mask_button=update_prepared_mask_btn,
        cluster_artifact_name_text=cluster_artifact_name_text,
        saved_cluster_artifact_dd=saved_cluster_artifact_dd,
        mask_selection_mode_toggle=mask_selection_mode_toggle,
    )
    spectral_cleanup_controller = ui_controllers.SpectralCleanupController(
        state=APP_STATE,
        project_root=PROJECT_ROOT,
        apply_step_button=cleanup_apply_step_btn,
        undo_button=cleanup_undo_btn,
        reset_button=cleanup_reset_btn,
        button_loading=button_loading,
        set_status=set_status,
        get_active_cube=get_active_cube,
        get_active_mask=get_active_mask,
        uses_whole_image=uses_whole_image,
        has_cluster_state=has_cluster_state,
        get_cluster_state=get_cluster_state,
        get_analysis_cluster_ids=get_analysis_cluster_ids,
        get_active_cluster_ids=get_active_cluster_ids,
        get_cluster_display_name=get_cluster_display_name,
        get_cluster_color=get_cluster_color,
        get_current_cluster_scope=get_current_cluster_scope,
        get_cleanup_source_signature=get_spectral_cleanup_source_signature,
        display_tool_figures=display_tool_figures,
        refresh_visible_ui=refresh_visible_ui,
        render_entry_content=render_entry_content,
        update_summary=update_summary,
        redraw_current_view=redraw_current_view,
        set_base_mask=set_base_mask,
        clear_prepare_cache=clear_prepare_cache,
        compute_buffered_mask=compute_buffered_mask,
        sync_analysis_target_mode=sync_analysis_target_mode,
        queue_project_recovery=queue_project_recovery,
        refresh_masks=refresh_masks,
        refresh_cluster_artifacts=refresh_cluster_artifacts,
        sync_saved_artifact_selection=sync_saved_artifact_selection,
        clear_pending_project_action=clear_pending_project_action,
        clear_cluster_state=clear_cluster_state,
        set_active_masks_from_names=lambda names: set_active_masks_from_names(names),
        refresh_active_mask_widgets=refresh_active_mask_widgets,
        cleanup_mode_toggle=cleanup_mode_toggle,
        cleanup_source_mask_dd=cleanup_source_mask_dd,
        cleanup_cluster_select=cleanup_cluster_select,
        cleanup_select_all_clusters_btn=cleanup_select_all_clusters_btn,
        cleanup_deselect_all_clusters_btn=cleanup_deselect_all_clusters_btn,
        cleanup_threshold_mode_toggle=cleanup_threshold_mode_toggle,
        cleanup_remove_percent_slider=cleanup_remove_percent_slider,
        cleanup_absolute_threshold_text=cleanup_absolute_threshold_text,
        cleanup_mask_name_text=cleanup_mask_name_text,
        cleanup_update_mask_button=cleanup_update_mask_btn,
        cleanup_cluster_artifact_name_text=cleanup_cluster_artifact_name_text,
        cleanup_update_cluster_artifact_button=cleanup_update_cluster_artifact_btn,
        cleanup_project_name_text=cleanup_project_name_text,
        mask_selection_mode_toggle=mask_selection_mode_toggle,
    )
    results_controller = ui_controllers.ResultsController(
        state=APP_STATE,
        project_root=PROJECT_ROOT,
        reporting=report_files,
        save_button=save_analysis_run_btn,
        save_as_new_button=save_analysis_as_new_btn,
        download_button=download_report_btn,
        results_action_output=results_action_out,
        analysis_output=analyze_run_out,
        results_output=results_out,
        button_loading=button_loading,
        recovery_project_name_text=recovery_project_name_text,
        set_status=set_status,
        queue_project_recovery=queue_project_recovery,
        get_analysis_save_status=lambda: get_analysis_save_status(APP_STATE),
        get_analysis_storage_name=get_analysis_storage_name,
        get_active_mask=get_active_mask,
        get_active_context=get_active_context,
        get_analysis_area_label=get_analysis_area_label,
        get_selected_tool_id=get_selected_tool_id,
        display_tool_figures=display_tool_figures,
        refresh_saved_analysis_runs=refresh_saved_analysis_runs,
        refresh_visible_ui=refresh_visible_ui,
        clear_pending_project_action=clear_pending_project_action,
        set_pending_project_action=set_pending_project_action,
        save_project_and_resume=save_project_and_resume_action,
        save_mask=lambda: mask_controller.save_mask(),
        save_cluster_artifact=lambda: clustering_controller.save_clustering_snapshot(),
        results_project_name_text=results_project_name_text,
        results_mask_name_text=results_mask_name_text,
        results_artifact_name_text=results_artifact_name_text,
        mask_name_text=mask_name_text,
        cluster_artifact_name_text=cluster_artifact_name_text,
    )
    mask_controller = ui_controllers.MaskController(
        state=APP_STATE,
        project_root=PROJECT_ROOT,
        load_mask_button=load_project_mask_btn,
        save_mask_button=save_mask_btn,
        button_loading=button_loading,
        project_dd=project_dd,
        mask_dd=mask_dd,
        import_project_dd=import_project_dd,
        import_mask_dd=import_mask_dd,
        import_mask_name_text=import_mask_name_text,
        import_group_toggle=import_group_toggle,
        import_mask_details_html=import_mask_details_html,
        external_import_confirm_check=external_import_confirm_check,
        align_import_mask_button=align_import_mask_btn,
        align_left_button=align_left_btn,
        align_right_button=align_right_btn,
        align_reset_button=align_reset_btn,
        align_confirm_button=align_confirm_btn,
        align_cancel_button=align_cancel_btn,
        alignment_status_html=alignment_status_html,
        refresh_import_projects_button=refresh_import_projects_btn,
        preview_import_mask_button=preview_import_mask_btn,
        import_mask_button=import_mask_btn,
        active_masks_select=active_masks_select,
        activate_masks_button=activate_masks_btn,
        new_project_name_text=new_project_name_text,
        mask_name_text=mask_name_text,
        mask_selection_mode_toggle=mask_selection_mode_toggle,
        mask_mode_toggle=mask_mode_toggle,
        set_status=set_status,
        disconnect_active_selector=disconnect_active_selector,
        clear_cluster_state=clear_cluster_state,
        clear_base_mask=clear_base_mask,
        clear_active_masks_selection=clear_active_masks_selection,
        set_base_mask=set_base_mask,
        clear_prepare_cache=clear_prepare_cache,
        clear_analysis_cache=clear_analysis_cache,
        restore_project_despike_state=restore_project_despike_state,
        update_spectra_selector=update_spectra_selector,
        update_summary=update_summary,
        refresh_visible_ui=refresh_visible_ui,
        refresh_projects=refresh_projects,
        refresh_masks=refresh_masks,
        refresh_cluster_artifacts=refresh_cluster_artifacts,
        sync_saved_artifact_selection=sync_saved_artifact_selection,
        display_tool_figures=display_tool_figures,
        sync_project_dropdowns=sync_project_dropdowns,
        select_project_mask=select_project_mask,
        set_active_masks_from_names=lambda names: set_active_masks_from_names(names),
        has_cluster_state=has_cluster_state,
        close_workspace_figure=close_workspace_figure,
        render_workspace_image=render_workspace_image,
        set_workspace_header=set_workspace_header,
        redraw_current_view=redraw_current_view,
        set_workflow_mode=set_workflow_mode,
        sync_analysis_target_mode=sync_analysis_target_mode,
        compute_buffered_mask=compute_buffered_mask,
        get_pending_project_action=get_pending_project_action,
        clear_pending_project_action=clear_pending_project_action,
        bootstrap_project=bootstrap_project,
        save_prepared_selection_as_mask_action=lambda: clustering_controller.save_prepared_selection_as_mask(),
        save_clustering_snapshot_action=lambda: clustering_controller.save_clustering_snapshot(),
        get_base_mask=get_base_mask,
        refresh_active_mask_widgets=refresh_active_mask_widgets,
        main_view_out=main_view_out,
        mask_editor_controls_out=mask_editor_controls_out,
        normalize_mask_for_current_image=normalize_mask_for_current_image,
    )
    analysis_controller = ui_controllers.AnalysisController(
        state=APP_STATE,
        analysis_button=run_selected_analyses_btn,
        button_loading=button_loading,
        analysis_checks=analysis_checks,
        spike_threshold=spike_threshold,
        set_status=set_status,
        get_active_cube=get_active_cube,
        get_active_mask=get_active_mask,
        active_mask_has_pixels=active_mask_has_pixels,
        build_current_area_definition=lambda: build_current_area_definition(),
        get_analysis_storage_name=get_analysis_storage_name,
        uses_whole_image=uses_whole_image,
        has_cluster_state=has_cluster_state,
        get_analysis_cluster_ids=get_analysis_cluster_ids,
        get_visible_cluster_ids=get_visible_cluster_ids,
        get_cluster_display_name=get_cluster_display_name,
        get_cluster_color=get_cluster_color,
        show_analysis_message=results_controller.show_analysis_message,
        update_summary=update_summary,
        open_results_view=open_results_view,
        refresh_visible_ui=refresh_visible_ui,
        set_active_analysis_result=lambda result, export_result, context, **kwargs: APP_STATE.set_active_analysis_result(
            result, export_result, context, **kwargs
        ),
        summarize_spikes=summarize_spikes,
    )
    data_controller = ui_controllers.DataController(
        state=APP_STATE,
        project_root=PROJECT_ROOT,
        load_button=load_btn,
        source_mode=source_mode,
        browser_dir_text=browser_dir_text,
        folder_dd=folder_dd,
        raw_path_text=raw_path_text,
        project_dd=project_dd,
        mask_selection_mode_toggle=mask_selection_mode_toggle,
        button_loading=button_loading,
        set_status=set_status,
        disconnect_active_selector=disconnect_active_selector,
        clear_base_mask=clear_base_mask,
        restore_cluster_bundle=restore_cluster_bundle,
        clear_cluster_state=clear_cluster_state,
        clear_pending_project_action=clear_pending_project_action,
        clear_prepare_cache=clear_prepare_cache,
        restore_project_despike_state=restore_project_despike_state,
        update_spectra_selector=update_spectra_selector,
        update_summary=update_summary,
        refresh_masks=refresh_masks,
        refresh_cluster_artifacts=refresh_cluster_artifacts,
        sync_project_dropdowns=sync_project_dropdowns,
        render_mask_save_controls=render_mask_save_controls,
        render_cluster_controls=render_cluster_controls,
        render_analysis_area_controls=render_analysis_area_controls,
        render_entry_content=render_entry_content,
        render_object_tree=render_object_tree,
        update_navigation=update_navigation,
        refresh_visible_ui=refresh_visible_ui,
        redraw_current_view=redraw_current_view,
        set_workflow_mode=set_workflow_mode,
        sync_analysis_target_mode=sync_analysis_target_mode,
        compute_buffered_mask=compute_buffered_mask,
        excluded_wavelength_ranges_text=excluded_wavelength_ranges_text,
        wavelength_exclusions_status_html=wavelength_exclusions_status_html,
    )
    despiking_controller = ui_controllers.DespikingController(
        state=APP_STATE,
        view_raw_button=view_raw_btn,
        run_despiking_button=run_despiking_btn,
        load_saved_spikes_button=load_saved_spikes_btn,
        button_loading=button_loading,
        spike_threshold=spike_threshold,
        spike_stats_html=spike_stats_html,
        prepare_output=prepare_out,
        set_status=set_status,
        get_active_mask=get_active_mask,
        active_mask_has_pixels=active_mask_has_pixels,
        display_tool_figures=display_tool_figures,
        build_corrected_cube_metadata=build_corrected_cube_metadata,
        update_summary=update_summary,
        refresh_visible_ui=refresh_visible_ui,
        clear_analysis_cache=clear_analysis_cache,
        set_active_cube_version=set_active_cube_version,
        persist_project_despike_state=persist_project_despike_state,
        load_project_spike_diagnostics=lambda: app_despike_state.load_project_spike_diagnostics(
            APP_STATE,
            PROJECT_ROOT,
        ),
        update_spectra_selector=update_spectra_selector,
    )


    # -------------------------------------------------
    # Dataset / mask actions
    # -------------------------------------------------
    def open_project_context(_=None):
        data_controller.open_project_context(_)


    def load_project_mask_dataset(_=None):
        mask_controller.load_project_mask_dataset(_)


    def load_dataset(_=None):
        data_controller.load_dataset(_)


    def apply_spectra_mode(mode):
        despiking_controller.apply_spectra_mode(mode)


    def apply_spectrum_display_mode(mode):
        despiking_controller.apply_spectrum_display_mode(mode)
        clustering_controller.sync_spectrum_display_checkboxes()


    # -------------------------------------------------
    # Prepare callbacks — backend-driven
    # -------------------------------------------------
    def open_saved_analysis_run(_=None):
        with button_loading(open_saved_analysis_btn, "Loading analysis...") as active:
            if not active:
                return
            project_name = saved_project_dd.value
            run_key = saved_analysis_run_dd.value
            if not project_name or not run_key:
                set_status("Select a project and a saved analysis run first.")
                return
            try:
                loaded = load_saved_analysis_run(PROJECT_ROOT, project_name, run_key)
                clear_workflow_objects_for_review()
                review = app_results_workflow.enter_saved_analysis_review(APP_STATE, loaded, project_name)
                context = review["context"]
                sync_project_dropdowns(project_name)
                clear_pending_project_action()
                refresh_visible_ui()
                set_status(f"Reviewing saved analysis run '{review.get('run_id')}'.")
                with saved_run_preview_out:
                    clear_output(wait=True)
                    display(widgets.HTML(
                        "<div style='padding:10px;border:1px solid #ccc;border-radius:8px;'>"
                        f"<b>Opened saved analysis run</b><br>"
                        f"Project: {project_name}<br>"
                        f"Run: {review.get('run_id')}<br>"
                        f"Mask: {context.get('mask_name', 'n/a')}<br>"
                        f"Spectra source: {context.get('spectra_source', 'n/a')}<br>"
                        f"Analyses: {', '.join(context.get('selected_analyses', [])) or 'n/a'}<br>"
                        f"Saved folder: {review.get('run_dir')}<br>"
                        f"Saved report: {review.get('report_path') or 'n/a'}<br>"
                        "</div>"
                    ))
            except Exception as e:
                set_status(f"Could not open saved analysis run: {type(e).__name__}: {e}")


    def build_current_area_definition():
        return app_analysis_context.build_area_definition_for_current_selection(
            APP_STATE,
            cluster_service,
            mask=get_active_mask(),
            area_mode=analysis_area_mode.value,
            orientation=analysis_orientation.value,
            n_regions=regions_slider.value,
            cluster_scope_provider=get_current_cluster_scope,
        )


    def run_selected_analyses_action(_=None):
        analysis_controller.run_selected_analyses(_)


    def save_analysis_run_action(_=None):
        results_controller.save_analysis_run(_)


    def save_analysis_as_new_action(_=None):
        results_controller.save_analysis_as_new_run(_)

    def download_report_action(_=None):
        results_controller.download_report(_)


    def open_output_folder_action(_=None):
        results_controller.open_output_folder(_)


    def save_project_for_import_action(_=None):
        project_name = import_project_name_text.value.strip()
        if project_name:
            new_project_name_text.value = project_name
        with button_loading(save_project_for_import_btn, "Saving project...") as active:
            if not active:
                return
            save_current_project_from_status()
        if APP_STATE.get("current_project"):
            import_project_name_text.value = APP_STATE["current_project"]
        elif not import_project_name_text.value.strip():
            import_project_name_text.value = new_project_name_text.value

    # -------------------------------------------------
    # Events
    # -------------------------------------------------
    data_actions = ui_actions.DataActions(load_dataset=load_dataset)
    mask_actions = ui_actions.MaskActions(
        create_mask=mask_controller.create_mask,
        edit_mask=mask_controller.edit_mask,
        clear_mask=mask_controller.clear_roi_and_mask,
        save_mask=mask_controller.save_mask,
    )
    prepare_actions = ui_actions.PrepareActions(
        view_raw_spectra=despiking_controller.view_raw_spectra,
        run_despiking=despiking_controller.run_despiking,
        run_clustering=clustering_controller.cluster_roi,
        merge_clusters=clustering_controller.merge_selected_clusters,
        recluster_subset=lambda _: clustering_controller.recluster_selected_subset(recluster_cluster_subset, _),
        discard_clusters=clustering_controller.discard_selected_clusters,
        reset_working_subset=clustering_controller.reset_working_subset,
        reset_clustering=clustering_controller.reset_clustering,
        set_selection_as_active_mask=clustering_controller.save_prepared_selection_and_apply_as_current,
        save_selection_as_mask=clustering_controller.save_prepared_selection_as_mask,
        update_selection_mask=clustering_controller.update_current_mask_from_prepared_selection,
        save_clustering_snapshot=clustering_controller.save_clustering_snapshot,
        update_clustering_snapshot=clustering_controller.update_current_cluster_artifact,
        load_saved_clustering=clustering_controller.load_saved_clustering,
    )
    analysis_actions = ui_actions.AnalysisActions(run_analysis=run_selected_analyses_action)
    results_actions = ui_actions.ResultsActions(
        save_analysis_run=save_analysis_run_action,
        download_report=download_report_action,
        open_output_folder=open_output_folder_action,
    )

    project_dd.observe(refresh_masks, names="value")
    mask_dd.observe(refresh_cluster_artifacts, names="value")
    import_group_toggle.observe(lambda change: mask_controller.refresh_import_projects(change) if change["name"] == "value" else None, names="value")
    import_project_dd.observe(lambda change: mask_controller.refresh_import_masks(change) if change["name"] == "value" else None, names="value")
    import_mask_dd.observe(lambda change: mask_controller.prefill_import_mask_name(change) if change["name"] == "value" else None, names="value")
    saved_project_dd.observe(refresh_saved_analysis_runs, names="value")
    source_mode.observe(render_load_controls, names="value")
    mask_selection_mode_toggle.observe(mask_controller.apply_mask_selection_mode, names="value")
    mask_mode_toggle.observe(mask_controller.apply_mask_mode, names="value")
    save_project_mode.observe(render_mask_save_controls, names="value")
    analysis_area_mode.observe(render_analysis_area_controls, names="value")
    cleanup_mode_toggle.observe(spectral_cleanup_controller.apply_input_mode, names="value")
    cleanup_source_mask_dd.observe(spectral_cleanup_controller.apply_source_mask, names="value")
    cleanup_cluster_select.observe(spectral_cleanup_controller.apply_cluster_region_selection, names="value")
    cleanup_threshold_mode_toggle.observe(spectral_cleanup_controller.handle_threshold_change, names="value")
    cleanup_remove_percent_slider.observe(spectral_cleanup_controller.handle_threshold_change, names="value")
    cleanup_absolute_threshold_text.observe(spectral_cleanup_controller.handle_threshold_change, names="value")
    cluster_view_toggle.observe(render_cluster_controls, names="value")
    cluster_method_dropdown.observe(render_cluster_controls, names="value")
    cluster_show_mean_checkbox.observe(clustering_controller.apply_spectrum_display_selection, names="value")
    cluster_show_mode_checkbox.observe(clustering_controller.apply_spectrum_display_selection, names="value")
    cluster_overlay_alpha_slider.observe(clustering_controller.apply_overlay_alpha, names="value")
    contents_toggle.observe(lambda change: (update_contents_toggle_label(), render_left_sidebar()) if change["name"] == "value" else None, names="value")

    refresh_folders_btn.on_click(data_controller.refresh_folder_browser)
    go_into_btn.on_click(data_controller.go_into_folder)
    go_up_btn.on_click(data_controller.go_up_folder)
    use_raw_btn.on_click(data_controller.use_selected_folder_as_raw)
    load_btn.on_click(data_actions.load_dataset)
    apply_wavelength_exclusions_btn.on_click(data_controller.apply_wavelength_exclusions)
    clear_wavelength_exclusions_btn.on_click(data_controller.clear_wavelength_exclusions)
    load_project_mask_btn.on_click(load_project_mask_dataset)
    refresh_import_projects_btn.on_click(mask_controller.refresh_import_projects)
    preview_import_mask_btn.on_click(mask_controller.preview_selected_import_mask)
    import_mask_btn.on_click(mask_controller.import_selected_mask)
    align_import_mask_btn.on_click(mask_controller.start_alignment_import)
    align_left_btn.on_click(mask_controller.move_alignment_left)
    align_right_btn.on_click(mask_controller.move_alignment_right)
    align_reset_btn.on_click(mask_controller.reset_alignment)
    align_confirm_btn.on_click(mask_controller.confirm_alignment_import)
    align_cancel_btn.on_click(mask_controller.cancel_alignment_import)
    save_project_for_import_btn.on_click(save_project_for_import_action)
    activate_masks_btn.on_click(mask_controller.activate_selected_masks)
    clear_active_masks_btn.on_click(mask_controller.clear_active_masks)
    next_step_btn.on_click(go_to_next_step)
    create_mask_btn.on_click(mask_actions.create_mask)
    create_rectangle_mask_btn.on_click(lambda _: mask_controller.launch_mask_creation_editor(default_tool="rectangle", title="Create a mask/base region, then apply it"))
    create_polygon_mask_btn.on_click(lambda _: mask_controller.launch_mask_creation_editor(default_tool="polygon", title="Create a polygon mask/base region, then apply it"))
    create_brush_mask_btn.on_click(lambda _: mask_controller.launch_mask_creation_editor(default_tool="brush", title="Create a brushed mask/base region, then apply it"))
    edit_mask_btn.on_click(mask_actions.edit_mask)
    clear_roi_mask_btn.on_click(mask_actions.clear_mask)
    save_mask_btn.on_click(mask_actions.save_mask)
    save_preview_mask_btn.on_click(mask_controller.save_pending_mask_preview)
    save_preview_apply_btn.on_click(mask_controller.save_pending_mask_preview_apply)
    save_preview_add_btn.on_click(mask_controller.save_pending_mask_preview_add)
    cluster_roi_btn.on_click(prepare_actions.run_clustering)
    apply_cluster_selection_btn.on_click(clustering_controller.apply_pending_selection)
    apply_cluster_name_changes_btn.on_click(clustering_controller.apply_pending_name_changes)
    merge_selected_clusters_btn.on_click(prepare_actions.merge_clusters)
    recluster_subset_btn.on_click(prepare_actions.recluster_subset)
    discard_clusters_btn.on_click(prepare_actions.discard_clusters)
    set_selection_as_active_mask_btn.on_click(prepare_actions.set_selection_as_active_mask)
    replace_selection_subset_btn.on_click(clustering_controller.save_prepared_selection_and_replace_active_subset)
    update_prepared_mask_btn.on_click(clustering_controller.update_current_mask_from_prepared_selection)
    save_clustering_snapshot_btn.on_click(prepare_actions.save_clustering_snapshot)
    update_clustering_snapshot_btn.on_click(prepare_actions.update_clustering_snapshot)
    load_saved_clustering_btn.on_click(prepare_actions.load_saved_clustering)
    save_project_for_cluster_btn.on_click(save_project_for_clustering_action)
    save_project_for_cleanup_btn.on_click(save_project_and_resume_action)
    save_pending_project_btn.on_click(save_project_and_resume_action)
    save_prepared_mask_btn.on_click(prepare_actions.save_selection_as_mask)
    reset_working_subset_btn.on_click(prepare_actions.reset_working_subset)
    reset_clustering_btn.on_click(prepare_actions.reset_clustering)
    cleanup_apply_step_btn.on_click(spectral_cleanup_controller.apply_cleanup_step)
    cleanup_undo_btn.on_click(spectral_cleanup_controller.undo_last_cleanup)
    cleanup_reset_btn.on_click(spectral_cleanup_controller.reset_to_original_input)
    cleanup_select_all_clusters_btn.on_click(spectral_cleanup_controller.select_all_cluster_regions)
    cleanup_deselect_all_clusters_btn.on_click(spectral_cleanup_controller.deselect_all_cluster_regions)
    cleanup_set_active_mask_btn.on_click(spectral_cleanup_controller.save_current_result_and_apply_as_current)
    cleanup_save_mask_btn.on_click(spectral_cleanup_controller.save_current_result_as_mask)
    cleanup_update_mask_btn.on_click(spectral_cleanup_controller.update_current_mask_from_result)
    cleanup_replace_subset_btn.on_click(spectral_cleanup_controller.save_current_result_and_replace_active_subset)
    cleanup_save_cluster_artifact_btn.on_click(spectral_cleanup_controller.save_current_result_as_cluster_artifact)
    cleanup_update_cluster_artifact_btn.on_click(spectral_cleanup_controller.update_current_cluster_artifact_from_result)
    recompute_buffer_btn.on_click(compute_buffered_mask)
    view_raw_btn.on_click(prepare_actions.view_raw_spectra)
    run_despiking_btn.on_click(prepare_actions.run_despiking)
    load_saved_spikes_btn.on_click(despiking_controller.load_saved_spike_diagnostics)
    spectra_source_selector.observe(lambda change: apply_spectra_mode(change["new"]) if change["name"] == "value" else None, names="value")
    open_saved_analysis_btn.on_click(open_saved_analysis_run)
    run_selected_analyses_btn.on_click(analysis_actions.run_analysis)
    save_analysis_run_btn.on_click(results_actions.save_analysis_run)
    results_save_project_btn.on_click(results_controller.save_project_from_results)
    results_save_mask_btn.on_click(results_controller.save_mask_from_results)
    results_save_artifact_btn.on_click(results_controller.save_cluster_artifact_from_results)
    save_analysis_as_new_btn.on_click(save_analysis_as_new_action)
    download_report_btn.on_click(results_actions.download_report)
    open_output_folder_btn.on_click(results_actions.open_output_folder)
    close_inspector_btn.on_click(close_inspector)
    pin_inspector_btn.on_click(lambda _: toggle_inspector_pin())


    # -------------------------------------------------
    # Init
    # -------------------------------------------------
    refresh_projects()
    refresh_masks()
    data_controller.refresh_folder_browser()
    clustering_controller.sync_spectrum_display_checkboxes()
    render_load_controls()
    render_mask_save_controls()
    render_cluster_controls()
    render_analysis_area_controls()
    update_contents_toggle_label()
    render_left_sidebar()
    render_entry_content()
    update_spectra_selector()
    update_summary()
    update_navigation()
    redraw_current_view()
    set_status("UI ready.")

    ui = ui_layout.build_arcgis_shell(
        summary_html=summary_html,
        contents_toggle=contents_toggle,
        top_ribbon=top_ribbon_out,
        left_sidebar=left_sidebar_out,
        mode_notice_html=mode_notice_html,
        right_inspector=right_inspector_out,
        workspace_header_out=workspace_header_out,
        status_html=status_html,
        main_view_out=main_view_out,
        tool_output_out=tool_output_out,
    )

    return ui
