"""Prepare-data toolbox panel builders."""

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import clear_output, display

from clustering.algorithms import SAM_MINIBATCH_SAMPLE_SIZE, SAM_MINIBATCH_THRESHOLD
from ui.widget_lifecycle import close_transient_widgets, remember_transient_widgets
from ._shared import html, project_recovery_prompt, section_divider, section_header, toolbox_panel, vbox


def _full_width(widget):
    widget.layout.width = "100%"
    widget.layout.min_width = "0"
    return widget


def _cluster_row(*, checkbox, swatch, name_text, status_html, count_html):
    name_text.layout.width = "100%"
    name_text.layout.min_width = "0"
    status_html.layout = widgets.Layout(width="92px")
    count_html.layout = widgets.Layout(width="74px")
    return widgets.GridBox(
        [checkbox, swatch, name_text, status_html, count_html],
        layout=widgets.Layout(
            width="100%",
            grid_template_columns="30px 18px minmax(0, 1fr) 92px 74px",
            align_items="center",
            column_gap="6px",
        ),
    )


def build_prepare_tab(
    *,
    has_analysis_area,
    prepare_help,
    base_summary_html,
    spike_threshold,
    spike_threshold_hint,
    view_raw_btn,
    run_despiking_btn,
    spike_stats_html,
    spectra_source_selector,
    cluster_controls_out,
    prepare_out,
    context=None,
):
    if not has_analysis_area:
        return toolbox_panel([
            prepare_help,
            html("<i>Load a dataset before preparing spectra. Without a mask, preparation uses the whole image.</i>"),
        ])

    return toolbox_panel([
        prepare_help,
        html(base_summary_html),
        vbox([
            html("<b>B. Despiking</b><br><span style='font-size:12px;color:#555;'>Inspect raw spectra, detect spikes, run despiking, and choose whether analysis uses raw or corrected spectra.</span>"),
            spike_threshold,
            spike_threshold_hint,
            vbox([view_raw_btn, run_despiking_btn], gap="6px"),
            spike_stats_html,
            spectra_source_selector,
        ], gap="8px"),
        cluster_controls_out,
        prepare_out,
    ])


def render_cluster_controls(
    *,
    output,
    has_loaded_dataset,
    has_analysis_area,
    base_preparation_mask,
    has_cluster_state,
    cluster_state,
    active_cluster_ids,
    working_cluster_ids,
    visible_cluster_ids,
    cluster_counts,
    suggested_main_cluster,
    operation_history,
    cluster_display_name,
    cluster_color,
    cluster_colors,
    pending_cluster_selection,
    on_pending_clusters_change,
    apply_cluster_selection_btn,
    pending_cluster_name_edits,
    on_pending_cluster_name_change,
    apply_cluster_name_changes_btn,
    false_rgb,
    roi_mask,
    cluster_label_map,
    cluster_mean_spectra,
    cluster_mode_spectra,
    waves,
    spectrum_display_mode,
    excluded_wavelength_ranges=None,
    figure_size_for_image,
    plot_cluster_overlay_figure,
    plot_cluster_mean_spectra_figure,
    on_render_cluster_figures,
    render_outputs=True,
    cluster_count_slider,
    cluster_normalize_checkbox,
    cluster_method_dropdown=None,
    cluster_method_help_html=None,
    cluster_view_toggle,
    cluster_show_mean_checkbox,
    cluster_show_mode_checkbox,
    cluster_overlay_alpha_slider,
    cluster_roi_btn,
    merge_selected_clusters_btn,
    recluster_subset_btn,
    discard_clusters_btn,
    reset_working_subset_btn,
    reset_clustering_btn,
    derived_mask_name_text,
    set_selection_as_active_mask_btn,
    replace_selection_subset_btn=None,
    selection_replace_mask_dd=None,
    update_prepared_mask_btn=None,
    save_prepared_mask_btn,
    saved_cluster_artifact_dd,
    cluster_artifact_name_text,
    load_saved_clustering_btn,
    save_clustering_snapshot_btn,
    update_clustering_snapshot_btn,
    current_project,
    current_mask_name=None,
    current_cluster_artifact_id=None,
    cluster_dirty=False,
    pending_project_action_kind,
    cluster_project_name_text,
    save_project_for_cluster_btn,
    can_replace_active_subset=False,
):
    """Render the clustering toolbox.

    The panel owns widget composition, while the app shell still owns state
    mutation through the injected callbacks.
    """
    transient_widgets = []
    close_transient_widgets(output)
    with output:
        clear_output(wait=True)
        if not has_loaded_dataset or not has_analysis_area:
            remember_transient_widgets(output, transient_widgets)
            return

        cluster_blocks = []

        base_mask = base_preparation_mask
        if base_mask is None or not np.asarray(base_mask).astype(bool).any():
            cluster_blocks.append(html("<i>Load a dataset before clustering.</i>"))
        else:
            roi_pixels = int(np.asarray(base_mask).astype(bool).sum())
            cluster_count_slider.description = "Clusters:"
            cluster_count_slider.style.description_width = "58px"
            cluster_count_slider.layout.width = "220px"
            cluster_count_slider.layout.min_width = "0"
            if cluster_method_dropdown is not None:
                cluster_method_dropdown.layout.width = "220px"
                cluster_method_dropdown.layout.min_width = "0"
                selected_method = str(cluster_method_dropdown.value or "kmeans")
                if selected_method == "sam":
                    cluster_normalize_checkbox.value = True
                    cluster_normalize_checkbox.disabled = True
                    cluster_normalize_checkbox.tooltip = "SAM internally L2-normalizes spectra before angular clustering."
                    if cluster_method_help_html is not None:
                        optimization_note = ""
                        if roi_pixels >= int(SAM_MINIBATCH_THRESHOLD):
                            optimization_note = (
                                f" Large mask detected: optimized SAM will fit centroids on up to "
                                f"{int(SAM_MINIBATCH_SAMPLE_SIZE):,} sampled pixels and assign all pixels afterward."
                            )
                        cluster_method_help_html.value = (
                            "<span style='font-size:12px;color:#555;'>SAM groups pixels by spectral angle. "
                            "It emphasizes spectral shape and is less sensitive to illumination intensity; "
                            f"L2 normalization is applied internally.{optimization_note}</span>"
                        )
                else:
                    cluster_normalize_checkbox.disabled = False
                    cluster_normalize_checkbox.tooltip = ""
                    if cluster_method_help_html is not None:
                        cluster_method_help_html.value = (
                            "<span style='font-size:12px;color:#555;'>K-Means groups pixels by Euclidean distance "
                            "in spectral space. Intensity differences can influence results unless normalization is enabled.</span>"
                        )
            cluster_normalize_checkbox.layout.width = "120px"
            cluster_roi_btn.layout.width = "150px"
            method_items = []
            if cluster_method_dropdown is not None:
                method_items.append(cluster_method_dropdown)
            control_items = [cluster_count_slider]
            control_items.extend([cluster_normalize_checkbox, cluster_roi_btn])
            cluster_blocks.extend([
                html(f"Pixels: <b>{roi_pixels:,}</b>"),
                *(
                    [
                        section_header("Clustering method"),
                        widgets.HBox(
                            method_items,
                            layout=widgets.Layout(flex_flow="row wrap", gap="8px", align_items="center"),
                        ),
                    ]
                    if method_items else []
                ),
                widgets.HBox([
                    *control_items,
                ], layout=widgets.Layout(flex_flow="row wrap", gap="8px", align_items="center")),
            ])
            if cluster_method_help_html is not None:
                cluster_blocks.append(cluster_method_help_html)

        if has_cluster_state:
            state = cluster_state or {}
            update_clustering_snapshot_btn.disabled = not bool(current_cluster_artifact_id)
            update_clustering_snapshot_btn.description = "Update Current Artifact" if current_cluster_artifact_id else "No Current Artifact"
            save_clustering_snapshot_btn.description = "Save Artifact As..."
            if update_prepared_mask_btn is not None:
                update_prepared_mask_btn.disabled = not bool(current_project and current_mask_name)
                update_prepared_mask_btn.description = "Update current mask" if current_project and current_mask_name else "No current mask"
            save_prepared_mask_btn.description = "Save Mask As..."
            active_ids = list(active_cluster_ids or [])
            working_ids = set(working_cluster_ids or [])
            visible_ids = set(visible_cluster_ids or [])
            pending_ids = set(pending_cluster_selection or visible_ids)
            pending_state = {"ids": set(pending_ids)}
            counts = cluster_counts or {}
            history_lines = [
                f"<li>{operation.get('notes', operation.get('type', 'operation'))}: "
                f"k={operation.get('n_clusters', 'n/a')}"
                f"{', method=' + str(operation.get('clustering_method')) if operation.get('clustering_method') else ''}</li>"
                for operation in (operation_history or [])
            ]
            working_summary = ", ".join(cluster_display_name(cid, state) for cid in (working_cluster_ids or [])) or "None"
            visible_summary = ", ".join(cluster_display_name(cid, state) for cid in (visible_cluster_ids or [])) or "None"
            checkbox_rows = []
            pending_name_map = dict(pending_cluster_name_edits or {})

            for cluster_id in active_ids:
                cluster_name = cluster_display_name(cluster_id, state)
                color = cluster_color(cluster_id, state)
                count_value = counts.get(cluster_id, 0)
                checkbox = widgets.Checkbox(
                    value=cluster_id in pending_ids,
                    indent=False,
                    layout=widgets.Layout(width="34px"),
                )
                swatch = widgets.HTML(
                    f"<span style='display:inline-block;width:14px;height:14px;border:1px solid #555;"
                    f"background:{color};border-radius:2px;'></span>"
                )
                name_text = widgets.Text(
                    value=str(pending_name_map.get(int(cluster_id), cluster_name)),
                    continuous_update=True,
                    layout=widgets.Layout(width="100%"),
                )
                status_html = widgets.HTML(
                    "<span style='font-size:11px;color:#a46812;'>Pending</span>"
                    if str(name_text.value).strip() != str(cluster_name).strip()
                    else "<span style='font-size:11px;color:#4d6b57;'>Saved</span>"
                )
                count_html = widgets.HTML(f"<span style='color:#555;'>{count_value} px</span>")
                transient_widgets.extend([checkbox, swatch, name_text, status_html, count_html])

                def _on_checkbox_change(change, cid=cluster_id):
                    if change["name"] != "value":
                        return
                    if change["new"]:
                        pending_state["ids"].add(cid)
                    else:
                        pending_state["ids"].discard(cid)
                    on_pending_clusters_change(sorted(pending_state["ids"]))

                def _on_name_change(change, cid=cluster_id, committed_name=cluster_name, status_widget=status_html):
                    if change["name"] != "value":
                        return
                    pending_value = str(change["new"])
                    on_pending_cluster_name_change(cid, pending_value)
                    is_pending = str(pending_value).strip() != str(committed_name).strip()
                    status_widget.value = (
                        "<span style='font-size:11px;color:#a46812;'>Pending</span>"
                        if is_pending
                        else "<span style='font-size:11px;color:#4d6b57;'>Saved</span>"
                    )

                checkbox.observe(_on_checkbox_change, names="value")
                name_text.observe(_on_name_change, names="value")
                checkbox_rows.append(_cluster_row(
                    checkbox=checkbox,
                    swatch=swatch,
                    name_text=name_text,
                    status_html=status_html,
                    count_html=count_html,
                ))

            # Side-by-side layout for paired buttons
            for _btn in (apply_cluster_name_changes_btn, apply_cluster_selection_btn,
                         merge_selected_clusters_btn, recluster_subset_btn,
                         discard_clusters_btn, reset_working_subset_btn, reset_clustering_btn):
                _btn.layout.width = "auto"
                _btn.layout.min_width = "0"
                _btn.layout.flex = "1 1 auto"

            cluster_blocks.extend([
                html(
                    "<b>Cluster manager</b>"
                    + (
                        f" &nbsp;<span style='font-size:11px;color:#667;'>· main: "
                        f"{cluster_display_name(suggested_main_cluster, state)}</span>"
                        if suggested_main_cluster is not None else ""
                    )
                    + f"<br><span style='font-size:11px;color:#778;'>"
                    f"{len(visible_ids)} of {len(active_ids)} clusters visible</span>"
                ),
                vbox(checkbox_rows, gap="6px"),
                section_divider(),
                widgets.Box(
                    [apply_cluster_name_changes_btn, apply_cluster_selection_btn],
                    layout=widgets.Layout(display="flex", flex_flow="row wrap", gap="6px", width="100%"),
                ),
                section_divider(),
                section_header("Operations"),
                widgets.Box(
                    [merge_selected_clusters_btn, recluster_subset_btn],
                    layout=widgets.Layout(display="flex", flex_flow="row wrap", gap="6px", width="100%"),
                ),
                section_divider(),
                section_header("Reset"),
                widgets.Box(
                    [discard_clusters_btn, reset_working_subset_btn, reset_clustering_btn],
                    layout=widgets.Layout(display="flex", flex_flow="row wrap", gap="6px", width="100%"),
                ),
                *(
                    [
                        project_recovery_prompt(
                            description=(
                                "This cluster artifact belongs to an unsaved session. "
                                "Save the project first, then the cluster artifact save will continue here."
                            ),
                            project_name_widget=cluster_project_name_text,
                            save_project_button=save_project_for_cluster_btn,
                        ),
                    ]
                    if (current_project in (None, "") and pending_project_action_kind in {
                        "save_clustering_snapshot",
                        "save_prepared_selection_as_mask",
                        "save_prepared_selection_as_mask_apply_current",
                        "save_prepared_selection_as_mask_replace_subset",
                    })
                    else []
                ),
                section_divider(),
                html(
                    f"<b>Artifacts</b>"
                    f"<span style='font-size:11px;color:#778;'> · updating: {current_cluster_artifact_id or 'none'}</span>"
                ),
                vbox([saved_cluster_artifact_dd, cluster_artifact_name_text, load_saved_clustering_btn, update_clustering_snapshot_btn, save_clustering_snapshot_btn], gap="6px"),
                html(f"<details><summary style='font-weight:700;'>Operation history</summary><ol>{''.join(history_lines)}</ol></details>" if history_lines else ""),
                section_divider(),
                html(
                    f"<b>Mask</b>"
                    f"<span style='font-size:11px;color:#778;'> · updating: {current_mask_name or 'none'}</span>"
                ),
                vbox([
                    derived_mask_name_text,
                    *([update_prepared_mask_btn] if update_prepared_mask_btn is not None else []),
                    save_prepared_mask_btn,
                    set_selection_as_active_mask_btn,
                    *([selection_replace_mask_dd, replace_selection_subset_btn] if can_replace_active_subset and selection_replace_mask_dd is not None and replace_selection_subset_btn is not None else []),
                ], gap="6px"),
            ])
            display(vbox([block for block in cluster_blocks if not (hasattr(block, "value") and block.value == "")], gap="6px"))
            if render_outputs:
                figures = []
                figures.append(plot_cluster_overlay_figure(
                    false_rgb,
                    roi_mask,
                    cluster_label_map,
                    cluster_names=[cluster_display_name(cid, state) for cid in visible_cluster_ids],
                    selected_clusters=visible_cluster_ids,
                    cluster_colors=cluster_colors(visible_cluster_ids, state),
                    overlay_alpha=float(cluster_overlay_alpha_slider.value),
                    full_view=(cluster_view_toggle.value == "full"),
                ))
                if cluster_mean_spectra is not None and waves is not None:
                    active_index_by_id = {cluster_id: idx for idx, cluster_id in enumerate(active_ids)}
                    visible_indices = [active_index_by_id[cid] for cid in visible_cluster_ids if cid in active_index_by_id]
                    visible_spectra = (
                        cluster_mean_spectra[visible_indices]
                        if len(visible_indices) > 0
                        else np.empty((0, len(waves)))
                    )
                    visible_mode_spectra = (
                        cluster_mode_spectra[visible_indices]
                        if cluster_mode_spectra is not None and len(visible_indices) > 0
                        else None
                    )
                    figures.append(plot_cluster_mean_spectra_figure(
                        waves,
                        visible_spectra,
                        cluster_names=[cluster_display_name(cid, state) for cid in visible_cluster_ids],
                        cluster_colors=cluster_colors(visible_cluster_ids, state),
                        cluster_mode_spectra=visible_mode_spectra,
                        display_mode=spectrum_display_mode,
                        excluded_wavelength_ranges=excluded_wavelength_ranges,
                    ))
                on_render_cluster_figures("Clustering output", figures)
            remember_transient_widgets(output, transient_widgets)
            return

        update_clustering_snapshot_btn.disabled = True
        update_clustering_snapshot_btn.description = "No Current Artifact"
        save_clustering_snapshot_btn.description = "Save Artifact As..."
        if update_prepared_mask_btn is not None:
            update_prepared_mask_btn.disabled = True
            update_prepared_mask_btn.description = "No current mask"
        cluster_blocks.extend([
            *(
                [
                    project_recovery_prompt(
                        description=(
                            "This cluster artifact belongs to an unsaved session. "
                            "Save the project first, then the cluster artifact save will continue here."
                        ),
                        project_name_widget=cluster_project_name_text,
                        save_project_button=save_project_for_cluster_btn,
                    ),
                ]
                if (current_project in (None, "") and pending_project_action_kind in {
                    "save_clustering_snapshot",
                    "save_prepared_selection_as_mask",
                    "save_prepared_selection_as_mask_apply_current",
                    "save_prepared_selection_as_mask_replace_subset",
                })
                else []
            ),
            section_header("Artifacts"),
            vbox([saved_cluster_artifact_dd, cluster_artifact_name_text, load_saved_clustering_btn, update_clustering_snapshot_btn, save_clustering_snapshot_btn], gap="6px"),
        ])
        display(vbox(cluster_blocks, gap="6px"))
        if render_outputs and false_rgb is not None and base_mask is not None:
            with plt.ioff():
                fig, ax = plt.subplots(figsize=figure_size_for_image(false_rgb.shape))
            ax.imshow(false_rgb, interpolation="nearest")
            ax.imshow(np.where(np.asarray(base_mask).astype(bool), 1.0, np.nan), cmap="Greens", alpha=0.25, interpolation="nearest")
            ax.set_title("Active mask")
            ax.axis("off")
            fig.tight_layout()
            on_render_cluster_figures("Clustering output", [fig])
        remember_transient_widgets(output, transient_widgets)


__all__ = ["build_prepare_tab", "render_cluster_controls"]
