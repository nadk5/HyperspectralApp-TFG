"""Interactive analysis result viewers."""

from __future__ import annotations

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output, display
from matplotlib import colors as mcolors

from visualization.masks import apply_mask_zoom


def build_spatial_result_viewer(plot_callback, title, add_background=False, export_variants=None):
    view_toggle = widgets.ToggleButtons(
        options=[("Zoom to mask", "zoom"), ("Full image", "full")],
        value="zoom",
        description="View:",
    )
    background_toggle = widgets.ToggleButtons(
        options=[("No background", False), ("Add background", True)],
        value=False,
        description="Background:",
    )
    output = widgets.Output()
    state = {"figure": None}

    def close_current_figure():
        previous = state.get("figure")
        if previous is not None:
            try:
                plt.close(previous)
            except Exception:
                pass
            state["figure"] = None
        with output:
            clear_output(wait=True)

    def render(*args):
        close_current_figure()
        with output:
            clear_output(wait=True)
            figure = plot_callback(
                full_view=(view_toggle.value == "full"),
                show_background=background_toggle.value if add_background else False,
            )
            state["figure"] = figure
            display(figure.canvas if hasattr(figure, "canvas") else figure)

    view_toggle.observe(lambda change: render() if change["name"] == "value" else None, names="value")
    if add_background:
        background_toggle.observe(lambda change: render() if change["name"] == "value" else None, names="value")
        controls = widgets.HBox([view_toggle, background_toggle])
    else:
        controls = widgets.HBox([view_toggle])

    render()
    viewer = widgets.VBox([
        widgets.HTML(f"<b>{title}</b>"),
        controls,
        output,
    ], layout=widgets.Layout(gap="8px"))
    viewer._hyperspectral_close = close_current_figure
    viewer._hyperspectral_refresh = render

    if export_variants is None:
        export_variants = [
            {
                "name": "zoom-mask",
                "full_view": False,
                "show_background": False,
            },
            {
                "name": "full-image",
                "full_view": True,
                "show_background": False,
            },
        ]
        if add_background:
            export_variants.extend([
                {
                    "name": "zoom-mask__with-background",
                    "full_view": False,
                    "show_background": True,
                },
                {
                    "name": "full-image__with-background",
                    "full_view": True,
                    "show_background": True,
                },
            ])

    viewer._hyperspectral_export_variants = list(export_variants)
    viewer._hyperspectral_export_figure = (
        lambda full_view=False, show_background=False: plot_callback(
            full_view=full_view,
            show_background=show_background if add_background else False,
        )
    )
    return viewer


def _compute_display_limits(data, scale_mode="robust_2_98", percentiles=(2.0, 98.0)):
    valid = np.asarray(data)[np.isfinite(data)]
    if valid.size == 0:
        return 0.0, 1.0, "No finite deviation values"
    if scale_mode == "full_range":
        vmin = float(valid.min())
        vmax = float(valid.max())
        label = f"Full range ({vmin:.2f}-{vmax:.2f})"
    else:
        lo, hi = percentiles
        vmin = float(np.nanpercentile(valid, lo))
        vmax = float(np.nanpercentile(valid, hi))
        if np.isclose(vmin, vmax):
            vmin = float(valid.min())
            vmax = float(valid.max())
        label = f"Robust range ({lo:.0f}-{hi:.0f}th pct.)"
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-9
    return vmin, vmax, label


def _deviation_title(scope, reference, region_label=None):
    if scope == "whole_active_area":
        return "Spectral deviation from active-area global mean"
    if reference == "region_mean":
        return f"Spectral deviation inside {region_label} from its own mean"
    return f"Spectral deviation inside {region_label} from active-area global mean"


def plot_global_deviation_map(
    deviation_map,
    analysis_mask,
    false_rgb=None,
    *,
    deviation_map_bundle=None,
    region_definition=None,
):
    bundle = dict(deviation_map_bundle or {})
    if not bundle:
        bundle = {
            "default_scope": "whole_active_area",
            "default_reference": "global_mean",
            "default_color_scale": "robust_2_98",
            "default_percentiles": [2.0, 98.0],
            "whole_active_area_map": np.asarray(deviation_map),
            "region_global_maps": [],
            "region_self_maps": [],
            "region_options": [],
        }

    region_options = list(bundle.get("region_options") or [])
    has_regions = bool(region_options)
    default_region_id = region_options[0]["id"] if has_regions else None

    view_toggle = widgets.ToggleButtons(
        options=[("Zoom", "zoom"), ("Full", "full")],
        value="zoom",
        description="View:",
    )
    background_toggle = widgets.ToggleButtons(
        options=[("No bg", False), ("Background", True)],
        value=False,
        description="Background:",
    )
    scope_toggle = widgets.ToggleButtons(
        options=[("Whole active area", "whole_active_area"), ("Per region", "per_region")],
        value="whole_active_area",
        description="Deviation view:",
        layout=widgets.Layout(width="auto"),
    )
    reference_toggle = widgets.ToggleButtons(
        options=[("Global mean", "global_mean"), ("Region mean", "region_mean")],
        value="global_mean",
        description="Reference:",
    )
    region_dropdown = widgets.Dropdown(
        options=[(item["label"], item["id"]) for item in region_options] if region_options else [("No regions", None)],
        value=default_region_id,
        description="Region:",
        disabled=not has_regions,
        layout=widgets.Layout(width="260px"),
    )
    scale_toggle = widgets.ToggleButtons(
        options=[("Robust percentile", "robust_2_98"), ("Full range", "full_range")],
        value=bundle.get("default_color_scale", "robust_2_98"),
        description="Color scale:",
    )
    note_html = widgets.HTML()
    output = widgets.Output()
    state = {"figure": None}

    def close_current_figure():
        previous = state.get("figure")
        if previous is not None:
            try:
                plt.close(previous)
            except Exception:
                pass
            state["figure"] = None
        with output:
            clear_output(wait=True)

    def _resolve_region_index():
        if not has_regions:
            return None
        selected_id = region_dropdown.value
        for idx, item in enumerate(region_options):
            if item["id"] == selected_id:
                return idx
        return 0

    def _select_map(scope, reference):
        if scope == "per_region" and has_regions:
            region_index = _resolve_region_index()
            if region_index is None:
                return np.asarray(deviation_map), None
            maps = bundle.get("region_self_maps") if reference == "region_mean" else bundle.get("region_global_maps")
            if maps and region_index < len(maps):
                return np.asarray(maps[region_index]), region_options[region_index]
        return np.asarray(bundle.get("whole_active_area_map", deviation_map)), None

    def _make_figure(*, scope, reference, scale_mode, full_view=False, show_background=False):
        map_data, region_info = _select_map(scope, reference)
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(6.8, 4.9), constrained_layout=True)
        if show_background and false_rgb is not None:
            ax.imshow(false_rgb, alpha=0.96)
        vmin, vmax, scale_label = _compute_display_limits(
            map_data,
            scale_mode=scale_mode,
            percentiles=tuple(bundle.get("default_percentiles", [2.0, 98.0])),
        )
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        image = ax.imshow(
            map_data,
            cmap="turbo",
            norm=norm,
            alpha=0.82 if show_background and false_rgb is not None else 1.0,
            interpolation="nearest",
        )
        title = _deviation_title(scope, reference, region_label=region_info["label"] if region_info else None)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
        if scope == "per_region" and region_info is not None and region_definition is not None:
            region_masks = region_definition.get("region_masks") or []
            region_index = _resolve_region_index()
            if region_index is not None and region_index < len(region_masks):
                region_mask = np.asarray(region_masks[region_index]).astype(bool)
                ax.contour(region_mask.astype(float), levels=[0.5], colors=[region_info.get("color", "white")], linewidths=1.2)
        if not full_view:
            apply_mask_zoom(ax, analysis_mask, margin=10)
        cbar = fig.colorbar(image, ax=ax, label="Spectral deviation (Euclidean distance)", fraction=0.05, pad=0.02)
        cbar.ax.tick_params(labelsize=8)
        note_html.value = (
            "<div style='font-size:12px;color:#555;'>"
            f"{scale_label}. "
            + (
                "Whole active area uses deviation from the active-area global mean."
                if scope == "whole_active_area"
                else (
                    "Per-region view uses deviation from the selected region mean."
                    if reference == "region_mean"
                    else "Per-region view uses deviation from the active-area global mean, shown only inside the selected region."
                )
            )
            + "</div>"
        )
        return fig

    def render(*_args):
        close_current_figure()
        scope = scope_toggle.value
        if scope == "whole_active_area":
            reference_toggle.disabled = True
            region_dropdown.disabled = True
        else:
            reference_toggle.disabled = False
            region_dropdown.disabled = not has_regions
        with output:
            clear_output(wait=True)
            figure = _make_figure(
                scope=scope,
                reference=reference_toggle.value,
                scale_mode=scale_toggle.value,
                full_view=(view_toggle.value == "full"),
                show_background=background_toggle.value,
            )
            state["figure"] = figure
            display(figure.canvas if hasattr(figure, "canvas") else figure)

    for control in (view_toggle, background_toggle, scope_toggle, reference_toggle, region_dropdown, scale_toggle):
        control.observe(lambda change: render() if change["name"] == "value" else None, names="value")

    render()
    viewer = widgets.VBox([
        widgets.HTML("<b>Spectral deviation map</b>"),
        widgets.HBox([scope_toggle, reference_toggle, region_dropdown], layout=widgets.Layout(flex_flow="row wrap", gap="8px")),
        widgets.HBox([scale_toggle, view_toggle, background_toggle], layout=widgets.Layout(flex_flow="row wrap", gap="8px")),
        note_html,
        output,
    ], layout=widgets.Layout(gap="6px"))
    viewer._hyperspectral_close = close_current_figure
    viewer._hyperspectral_refresh = render
    viewer._hyperspectral_export_variants = [
        {
            "name": "whole-active-area__global-mean__robust",
            "scope": "whole_active_area",
            "reference": "global_mean",
            "scale_mode": "robust_2_98",
            "full_view": False,
            "show_background": False,
        },
        {
            "name": "whole-active-area__global-mean__robust__with-background",
            "scope": "whole_active_area",
            "reference": "global_mean",
            "scale_mode": "robust_2_98",
            "full_view": False,
            "show_background": True,
        },
    ]
    viewer._hyperspectral_export_figure = (
        lambda full_view=False, show_background=False, scope="whole_active_area", reference="global_mean", scale_mode="robust_2_98":
            _make_figure(
                scope=scope,
                reference=reference,
                scale_mode=scale_mode,
                full_view=full_view,
                show_background=show_background,
            )
    )
    return viewer


__all__ = [
    "build_spatial_result_viewer",
    "plot_global_deviation_map",
]
