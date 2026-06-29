"""Despiking-stage controller callbacks."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
import time
from typing import Any

import numpy as np
from IPython.display import clear_output

from preprocess.despike import detect_spikes_on_mask, run_despike_workflow, summarize_spikes
from ui.widgets.spike_viewer import (
    build_lazy_spike_diagnostics_tables,
    build_lazy_spike_viewer,
    render_spike_stats_html,
)
from visualization.despike import (
    plot_detected_spike_map,
    plot_original_corrected_comparison,
    plot_spectral_envelope,
    plot_spike_row_summary_figure,
    plot_spike_wavelength_summary_figure,
)


class DespikingController:
    """Own despiking and spectra-mode workflows."""

    def __init__(
        self,
        *,
        state,
        view_raw_button,
        run_despiking_button,
        load_saved_spikes_button,
        button_loading: Callable[[Any, str], AbstractContextManager],
        spike_threshold,
        spike_stats_html,
        prepare_output,
        set_status: Callable[[str], None],
        get_active_mask: Callable[[], Any],
        active_mask_has_pixels: Callable[[], bool],
        display_tool_figures: Callable[..., None],
        build_corrected_cube_metadata: Callable[..., dict[str, Any]],
        update_summary: Callable[[], None],
        refresh_visible_ui: Callable[[], None],
        clear_analysis_cache: Callable[[], None],
        set_active_cube_version: Callable[[str], str],
        persist_project_despike_state: Callable[[], dict[str, Any] | None],
        load_project_spike_diagnostics: Callable[[], dict[str, Any]],
        update_spectra_selector: Callable[[], None],
    ) -> None:
        self.state = state
        self.view_raw_button = view_raw_button
        self.run_despiking_button = run_despiking_button
        self.load_saved_spikes_button = load_saved_spikes_button
        self.button_loading = button_loading
        self.spike_threshold = spike_threshold
        self.spike_stats_html = spike_stats_html
        self.prepare_output = prepare_output
        self.set_status = set_status
        self.get_active_mask = get_active_mask
        self.active_mask_has_pixels = active_mask_has_pixels
        self.display_tool_figures = display_tool_figures
        self.build_corrected_cube_metadata = build_corrected_cube_metadata
        self.update_summary = update_summary
        self.refresh_visible_ui = refresh_visible_ui
        self.clear_analysis_cache = clear_analysis_cache
        self.set_active_cube_version = set_active_cube_version
        self.persist_project_despike_state = persist_project_despike_state
        self.load_project_spike_diagnostics = load_project_spike_diagnostics
        self.update_spectra_selector = update_spectra_selector

    def update_spike_stats(self, spike_df) -> None:
        stats = summarize_spikes(spike_df)
        self.spike_stats_html.value = render_spike_stats_html(stats)

    def _prepare_view_metadata(self):
        metadata = dict(
            self.state.get("corrected_cube_metadata")
            or self.state.get("despike_persistence_metadata")
            or self.build_corrected_cube_metadata(source="in_memory")
        )
        metadata["wavelength_exclusion_metadata"] = self.state.get("excluded_wavelength_metadata")
        return metadata

    @staticmethod
    def _record_timing(timings, label, started):
        elapsed = time.perf_counter() - started
        timings.append((label, elapsed))
        return time.perf_counter()

    @staticmethod
    def _format_timings(timings):
        return ", ".join(f"{label} {elapsed:.2f}s" for label, elapsed in timings)

    def render_prepare_view(self) -> None:
        view = self.state.get("last_prepare_view")
        if not view:
            return
        kind = view.get("kind")
        waves = self.state.get("waves")
        if waves is None:
            return
        timings = []
        step_started = time.perf_counter()
        with self.prepare_output:
            clear_output(wait=True)
            if kind == "raw":
                figures = [
                    plot_spectral_envelope(
                        waves, view["facade_spectra"], title="Facade spectral envelope",
                        display_mode="both",
                        excluded_wavelength_ranges=self.state.get("excluded_wavelength_ranges"),
                    ),
                    plot_detected_spike_map(
                        self.state["false_rgb"], view["analysis_mask"], view["spike_outlier_df"],
                        title="All detected spike pixels",
                    ),
                    build_lazy_spike_viewer(
                        cube_original=self.state["cube_data"],
                        cube_corrected=None,
                        waves=waves,
                        false_rgb=self.state["false_rgb"],
                        analysis_mask=view["analysis_mask"],
                        spike_df=view["spike_outlier_df"],
                        correction_df=None,
                        half_window=5,
                        metadata=self._prepare_view_metadata(),
                    ),
                ]
                step_started = self._record_timing(timings, "preview_base", step_started)
                spike_df = view.get("spike_outlier_df")
                if spike_df is not None:
                    figures.insert(
                        2,
                        plot_spike_wavelength_summary_figure(
                            spike_df,
                            correction_df=None,
                            metadata=self._prepare_view_metadata(),
                        ),
                    )
                    figures.insert(
                        3,
                        plot_spike_row_summary_figure(
                            spike_df,
                            analysis_mask=view["analysis_mask"],
                            metadata=self._prepare_view_metadata(),
                        ),
                    )
                    figures.insert(
                        4,
                        build_lazy_spike_diagnostics_tables(spike_df, analysis_mask=view["analysis_mask"]),
                    )
                    step_started = self._record_timing(timings, "summary_plots_and_lazy_diagnostics", step_started)
                self.display_tool_figures("Despiking output", figures, owner="despiking")
                self._record_timing(timings, "ui_display", step_started)
            elif kind == "despiked":
                figures = [
                    plot_spectral_envelope(
                        waves, view["facade_spectra_corrected"], title="Corrected facade spectral envelope",
                        display_mode="both",
                        excluded_wavelength_ranges=self.state.get("excluded_wavelength_ranges"),
                    ),
                    plot_detected_spike_map(
                        self.state["false_rgb"], view["analysis_mask"], view["spike_outlier_df"],
                        title="Detected spike pixels",
                    ),
                    plot_original_corrected_comparison(
                        waves, view["facade_spectra"], view["facade_spectra_corrected"],
                        display_mode="both",
                        excluded_wavelength_ranges=self.state.get("excluded_wavelength_ranges"),
                    ),
                    build_lazy_spike_viewer(
                        cube_original=self.state["cube_data"],
                        cube_corrected=view["cube_corrected"],
                        waves=waves,
                        false_rgb=self.state["false_rgb"],
                        analysis_mask=view["analysis_mask"],
                        spike_df=view["spike_outlier_df"],
                        correction_df=view["correction_df"],
                        half_window=5,
                        metadata=self._prepare_view_metadata(),
                    ),
                ]
                step_started = self._record_timing(timings, "preview_base", step_started)
                spike_df = view.get("spike_outlier_df")
                if spike_df is not None:
                    figures.insert(
                        2,
                        plot_spike_wavelength_summary_figure(
                            spike_df,
                            correction_df=view.get("correction_df"),
                            metadata=self._prepare_view_metadata(),
                        ),
                    )
                    figures.insert(
                        3,
                        plot_spike_row_summary_figure(
                            spike_df,
                            analysis_mask=view["analysis_mask"],
                            metadata=self._prepare_view_metadata(),
                        ),
                    )
                    figures.insert(
                        4,
                        build_lazy_spike_diagnostics_tables(spike_df, analysis_mask=view["analysis_mask"]),
                    )
                    step_started = self._record_timing(timings, "summary_plots_and_lazy_diagnostics", step_started)
                self.display_tool_figures("Despiking output", figures, owner="despiking")
                self._record_timing(timings, "ui_display", step_started)
            elif kind == "saved_spikes":
                spike_df = view.get("spike_outlier_df")
                analysis_mask = view.get("analysis_mask")
                correction_df = view.get("correction_df")
                figures = [
                    plot_detected_spike_map(
                        self.state["false_rgb"], analysis_mask, spike_df,
                        title="Saved detected spike pixels",
                    ),
                    plot_spike_wavelength_summary_figure(
                        spike_df,
                        correction_df=correction_df,
                        metadata=self._prepare_view_metadata(),
                    ),
                    plot_spike_row_summary_figure(
                        spike_df,
                        analysis_mask=analysis_mask,
                        metadata=self._prepare_view_metadata(),
                    ),
                    build_lazy_spike_diagnostics_tables(spike_df, analysis_mask=analysis_mask),
                    build_lazy_spike_viewer(
                        cube_original=self.state["cube_data"],
                        cube_corrected=self.state.get("corrected_cube_data"),
                        waves=waves,
                        false_rgb=self.state["false_rgb"],
                        analysis_mask=analysis_mask,
                        spike_df=spike_df,
                        correction_df=correction_df,
                        half_window=5,
                        metadata=self._prepare_view_metadata(),
                    ),
                ]
                step_started = self._record_timing(timings, "saved_preview_and_lazy_diagnostics", step_started)
                self.display_tool_figures("Despiking output", figures, owner="despiking")
                self._record_timing(timings, "ui_display", step_started)
        self.state["last_prepare_render_timing"] = timings

    def _sync_saved_spike_button(self):
        saved_state = self.state.get("despike_saved_state") or {}
        has_saved_spikes = bool(saved_state.get("has_spike_table"))
        self.load_saved_spikes_button.disabled = not has_saved_spikes
        if has_saved_spikes:
            count = (saved_state.get("metadata") or {}).get("spike_count")
            suffix = f" ({int(count):,})" if count not in (None, "") else ""
            self.load_saved_spikes_button.description = f"Load saved spike diagnostics{suffix}"
            self.load_saved_spikes_button.tooltip = "Load saved detected-spike records and render diagnostics without rerunning detection."
        else:
            self.load_saved_spikes_button.description = "No saved spike diagnostics"
            self.load_saved_spikes_button.tooltip = "Run View raw spectra or Run despiking to create spike diagnostics."

    def load_saved_spike_diagnostics(self, _=None) -> None:
        self._sync_saved_spike_button()
        if self.load_saved_spikes_button.disabled:
            self.set_status("No saved spike diagnostics are available for this project.")
            return
        with self.button_loading(self.load_saved_spikes_button, "Loading saved spikes...") as active:
            if not active:
                return
            cube = self.state.get("cube_data")
            waves = self.state.get("waves")
            false_rgb = self.state.get("false_rgb")
            if cube is None or waves is None or false_rgb is None:
                self.set_status("Load a project dataset before loading saved spike diagnostics.")
                return
            try:
                result = self.load_project_spike_diagnostics()
                spike_df = result["spike_df"]
                analysis_mask = self.get_active_mask()
                if analysis_mask is None:
                    analysis_mask = np.ones(tuple(cube.shape[1:]), dtype=bool)
                self.state["last_prepare_view"] = {
                    "kind": "saved_spikes",
                    "analysis_mask": np.asarray(analysis_mask).astype(bool).copy(),
                    "spike_outlier_df": spike_df,
                    "correction_df": self.state.get("correction_df"),
                }
                self.update_spike_stats(spike_df)
                self.render_prepare_view()
                self.update_summary()
                self.refresh_visible_ui()
                self._sync_saved_spike_button()
                self.set_status(f"Loaded saved spike diagnostics: {int(len(spike_df)):,} records.")
            except Exception as e:
                self.set_status(f"Load saved spike diagnostics failed: {type(e).__name__}: {e}")

    def view_raw_spectra(self, _=None) -> None:
        with self.button_loading(self.view_raw_button, "Loading spectra...") as active:
            if not active:
                return
            cube = self.state["cube_data"]
            mask = self.get_active_mask()
            waves = self.state["waves"]
            if cube is None or waves is None or mask is None:
                self.set_status("Load a dataset first.")
                return
            if not self.active_mask_has_pixels():
                self.set_status(
                    "The current analysis area is empty. Create or edit the mask so it contains at least one pixel before viewing spectra."
                )
                return
            try:
                timings = []
                step_started = time.perf_counter()
                result = detect_spikes_on_mask(
                    cube_data=cube,
                    waves=waves,
                    analysis_mask=mask,
                    threshold=float(self.spike_threshold.value),
                )
                step_started = self._record_timing(timings, "detection", step_started)
                self.state["prepare_started"] = True
                self.state["spike_outlier_df"] = result["spike_outlier_df"]
                self.state["robust_z"] = result["robust_z"]
                self.state["correction_df"] = None
                self.state["last_prepare_view"] = {
                    "kind": "raw",
                    "analysis_mask": mask.copy(),
                    "facade_spectra": result["facade_spectra"],
                    "spike_outlier_df": result["spike_outlier_df"],
                }
                self.update_spike_stats(result["spike_outlier_df"])
                step_started = self._record_timing(timings, "state_update", step_started)
                self.render_prepare_view()
                step_started = self._record_timing(timings, "preview_render", step_started)
                persisted = self.persist_project_despike_state()
                step_started = self._record_timing(timings, "persistence", step_started)
                self.update_summary()
                self.refresh_visible_ui()
                self._record_timing(timings, "summary_refresh", step_started)
                self.state["last_view_raw_timing"] = timings
                status_message = "Raw spectra inspected. Detected spikes are now available in the browser."
                if persisted and persisted.get("warning"):
                    status_message += f" Persistence warning: {persisted['warning']}"
                status_message += f" Timing: {self._format_timings(timings)}."
                render_timing = self.state.get("last_prepare_render_timing") or []
                if render_timing:
                    status_message += f" Render: {self._format_timings(render_timing)}."
                self.set_status(status_message)
            except Exception as e:
                self.set_status(f"Raw inspection failed: {type(e).__name__}: {e}")

    def run_despiking(self, _=None) -> None:
        with self.button_loading(self.run_despiking_button, "Running despiking...") as active:
            if not active:
                return
            cube = self.state["cube_data"]
            mask = self.get_active_mask()
            waves = self.state["waves"]
            if cube is None or waves is None or mask is None:
                self.set_status("Load a dataset first.")
                return
            if not self.active_mask_has_pixels():
                self.set_status(
                    "The current analysis area is empty. Create or edit the mask so it contains at least one pixel before running despiking."
                )
                return
            try:
                result = run_despike_workflow(
                    cube_data=cube,
                    waves=waves,
                    analysis_mask=mask,
                    threshold=float(self.spike_threshold.value),
                    max_degree=5,
                    half_window=5,
                )
                self.state["prepare_started"] = True
                self.state["last_prepare_result"] = result
                self.state["corrected_cube_data"] = result["cube_corrected"]
                self.state["spike_outlier_df"] = result["spike_outlier_df"]
                self.state["correction_df"] = result["correction_df"]
                self.state["robust_z"] = result["robust_z"]
                self.state["corrected_cube_metadata"] = {
                    "schema_version": 1,
                    "source": "in_memory",
                    "method": "manchev_polynomial_reconstruction",
                    "parameters": {
                        "threshold": float(self.spike_threshold.value),
                        "max_degree": 5,
                        "half_window": 5,
                    },
                }
                self.state["last_prepare_view"] = {
                    "kind": "despiked",
                    "analysis_mask": mask.copy(),
                    "facade_spectra": result["facade_spectra"],
                    "facade_spectra_corrected": result["facade_spectra_corrected"],
                    "cube_corrected": result["cube_corrected"],
                    "spike_outlier_df": result["spike_outlier_df"],
                    "correction_df": result["correction_df"],
                }
                self.update_spike_stats(result["spike_outlier_df"])
                self.set_active_cube_version("corrected")
                persisted = self.persist_project_despike_state()
                self.update_spectra_selector()
                self.render_prepare_view()
                self.clear_analysis_cache()
                self.update_summary()
                self.refresh_visible_ui()
                status_message = "Despiking completed. Corrected cube is now active for downstream tools."
                if persisted and persisted.get("warning"):
                    status_message += f" Persistence warning: {persisted['warning']}"
                self.set_status(status_message)
            except Exception as e:
                self.set_status(f"Despiking failed: {type(e).__name__}: {e}")

    def apply_spectra_mode(self, mode) -> None:
        if mode == "corrected" and self.state["corrected_cube_data"] is None:
            self.set_status("Run despiking first to create the corrected cube.")
            self.update_spectra_selector()
            return
        applied_mode = self.set_active_cube_version(mode)
        self.clear_analysis_cache()
        self.update_spectra_selector()
        self.update_summary()
        self.refresh_visible_ui()
        self.set_status(f"Active cube set to '{applied_mode}'.")

    def apply_spectrum_display_mode(self, mode) -> None:
        self.state["spectrum_display_mode"] = mode
        self.clear_analysis_cache()
        self.render_prepare_view()
        self.update_summary()
        self.refresh_visible_ui()
        self.set_status(
            "Spectrum display set to Mean only."
            if mode == "mean"
            else ("Spectrum display set to Mode only." if mode == "mode" else "Spectrum display set to Mean + Mode.")
        )
