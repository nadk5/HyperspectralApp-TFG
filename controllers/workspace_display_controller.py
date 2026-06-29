"""Workspace canvas and left-sidebar display controller."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ipywidgets as widgets
import numpy as np
from IPython.display import clear_output, display

from ui.components import build_active_context_summary, build_object_tree
from visualization.despike import plot_cube_spectral_envelope
from ._rgb_cache import downsample_workspace_mask, get_workspace_false_rgb


class WorkspaceDisplayController:
    """Own active-context, object-tree, and workspace redraw rendering."""

    def __init__(
        self,
        *,
        state,
        active_context_output,
        object_tree_output,
        main_view_output,
        output_manager,
        get_active_context: Callable[[], Any],
        render_top_ribbon: Callable[[], None],
        get_display_mask: Callable[[], Any],
        uses_whole_image: Callable[[], bool],
        mask_options_provider: Callable[[], Any],
        saved_analysis_options_provider: Callable[[], Any],
    ) -> None:
        self.state = state
        self.active_context_output = active_context_output
        self.object_tree_output = object_tree_output
        self.main_view_output = main_view_output
        self.output_manager = output_manager
        self.get_active_context = get_active_context
        self.render_top_ribbon = render_top_ribbon
        self.get_display_mask = get_display_mask
        self.uses_whole_image = uses_whole_image
        self.mask_options_provider = mask_options_provider
        self.saved_analysis_options_provider = saved_analysis_options_provider

    @staticmethod
    def _option_labels(options):
        labels = []
        for option in options:
            if isinstance(option, tuple) and len(option) >= 2:
                labels.append(option[0])
            else:
                labels.append(option)
        return labels

    def render_active_context_summary(self) -> None:
        context = self.get_active_context()
        with self.active_context_output:
            clear_output(wait=True)
            display(build_active_context_summary(context))
        self.render_object_tree(context)
        self.render_top_ribbon()

    def render_object_tree(self, context=None) -> None:
        context = context or self.get_active_context()
        mask_options = self._option_labels(self.mask_options_provider())
        saved_analysis_options = self._option_labels(self.saved_analysis_options_provider())
        with self.object_tree_output:
            clear_output(wait=True)
            display(build_object_tree(
                context,
                mask_options=mask_options,
                saved_analysis_options=saved_analysis_options,
            ))

    def set_workspace_header(self, title="Image workspace", subtitle=None, badge="canvas") -> None:
        self.output_manager.set_workspace_header(title=title, subtitle=subtitle, badge=badge)

    def _active_workspace_cube(self):
        if self.state.get("spectra_mode") == "corrected" and self.state.get("corrected_cube_data") is not None:
            return self.state.get("corrected_cube_data")
        return self.state.get("cube_data")

    def _workspace_spectral_envelope(self, mask=None):
        cube = self._active_workspace_cube()
        waves = self.state.get("waves")
        if cube is None or waves is None:
            return None
        cube = np.asarray(cube)
        waves = np.asarray(waves, dtype=float)
        if cube.ndim != 3 or cube.shape[0] != waves.shape[0]:
            return None
        mask_array = None
        mask_pixel_count = 0
        if mask is not None:
            mask_array = np.asarray(mask)
            if mask_array.dtype != bool:
                mask_array = mask_array.astype(bool)
            if tuple(mask_array.shape) != tuple(cube.shape[1:]):
                mask_array = None
            elif mask_array.any():
                mask_pixel_count = int(mask_array.sum())
            else:
                mask_array = None
        cache_key = (
            id(cube),
            tuple(cube.shape),
            str(cube.dtype),
            id(waves),
            tuple(waves.shape),
            id(mask_array) if mask_array is not None else None,
            tuple(mask_array.shape) if mask_array is not None else None,
            mask_pixel_count,
        )
        cache = self.state.get("workspace_spectral_envelope_cache") or {}
        if cache.get("key") != cache_key:
            spectra_source = cube[:, mask_array] if mask_array is not None else cube.reshape(cube.shape[0], -1)
            cache = {
                "key": cache_key,
                "min_spectrum": spectra_source.min(axis=1),
                "max_spectrum": spectra_source.max(axis=1),
                "mean_spectrum": spectra_source.mean(axis=1),
                "mask_pixel_count": mask_pixel_count,
            }
            self.state["workspace_spectral_envelope_cache"] = cache
        title = (
            f"Masked spectral envelope ({int(cache.get('mask_pixel_count', 0)):,} pixels)"
            if int(cache.get("mask_pixel_count", 0) or 0) > 0
            else "Whole-scene spectral envelope"
        )
        return plot_cube_spectral_envelope(
            waves,
            cache["min_spectrum"],
            cache["max_spectrum"],
            cache["mean_spectrum"],
            title=title,
            excluded_wavelength_ranges=self.state.get("excluded_wavelength_ranges"),
        )

    def render_workspace_image(self, image, mask=None, title="Current dataset view", include_spectral_envelope=True) -> None:
        workspace_image = image
        workspace_mask = mask
        extra_figures = []
        if include_spectral_envelope:
            envelope_fig = self._workspace_spectral_envelope(mask=mask)
            if envelope_fig is not None:
                extra_figures.append(envelope_fig)
        if image is not None and self.state.get("false_rgb") is image:
            workspace_image, preview_step = get_workspace_false_rgb(self.state, image)
            workspace_mask = downsample_workspace_mask(mask, preview_step)
        self.output_manager.render_workspace_image(
            workspace_image,
            mask=workspace_mask,
            title=title,
            extra_figures=extra_figures,
        )

    def redraw_current_view(self, title=None) -> None:
        if self.state["false_rgb"] is None:
            self.output_manager.close_workspace_figure()
            self.output_manager.clear_tool_output()
            self.set_workspace_header("Data workspace", "Load a raw dataset or open a project workspace to begin.", "data")
            with self.main_view_output:
                clear_output(wait=True)
                display(widgets.HTML(
                    "<div style='padding:28px;border:1px solid #d6e2df;background:#fbfcfd;'>"
                    "<div style='font-size:18px;font-weight:900;color:#172f2a;margin-bottom:8px;'>"
                    "No dataset loaded</div>"
                    "<div style='font-size:13px;color:#465a61;line-height:1.5;max-width:760px;'>"
                    "Start from the <b>Data</b> tab. Use the inspector to load a raw dataset "
                    "or open a project workspace. Project masks are selected later from the <b>Masks</b> tab. Image, mask, despiking, clustering, "
                    "analysis, and results views will appear here after data is loaded."
                    "</div>"
                    "</div>"
                ))
            return

        mask = self.get_display_mask()
        view_title = title or "Current dataset view"
        if self.uses_whole_image():
            self.set_workspace_header(view_title, "Whole-image processing view. No mask overlay is applied.", "whole image")
        elif mask is not None:
            pixel_count = int(np.asarray(mask).astype(bool).sum())
            self.set_workspace_header(view_title, f"Showing active mask overlay ({pixel_count} pixels).", "mask")
        else:
            self.set_workspace_header(view_title, "Showing loaded dataset without an active mask.", "dataset")
        self.render_workspace_image(
            self.state["false_rgb"],
            mask=mask,
            title=view_title,
        )
