"""Interactive spectral-cleanup inspection widgets."""

from __future__ import annotations

from IPython.display import clear_output, display
import ipywidgets as widgets
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.colors import ListedColormap
import numpy as np

from visualization.masks import apply_mask_zoom


def _display_limits(values, scale_mode="robust_2_98", percentiles=(2.0, 98.0)):
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return 0.0, 1.0, "No finite deviation values"
    if scale_mode == "full_range":
        lo = float(np.min(finite))
        hi = float(np.max(finite))
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi, f"Full range ({lo:.3g} to {hi:.3g})"
    lo, hi = np.percentile(finite, percentiles)
    lo = float(lo)
    hi = float(hi)
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi, f"Robust percentile scale ({percentiles[0]:.0f}nd to {percentiles[1]:.0f}th percentile)"


def _current_cleanup_mask(cleanup_state):
    if cleanup_state["input_mode"] == "mask":
        return np.asarray(cleanup_state["working_mask"]).astype(bool)
    label_map = np.asarray(cleanup_state["working_label_map"]).astype(int)
    regions = list(cleanup_state.get("selected_cluster_regions") or [])
    if not regions:
        return np.isin(label_map, cleanup_state.get("selected_cluster_ids", []))
    origin_map = cleanup_state.get("origin_map")
    origin_map = np.asarray(origin_map).astype(int) if origin_map is not None else None
    selected = np.zeros(label_map.shape, dtype=bool)
    for region in regions:
        region_mask = label_map == int(region.get("cluster_id"))
        source_label = region.get("source_label")
        if source_label is not None and origin_map is not None and origin_map.shape == label_map.shape:
            region_mask &= origin_map == int(source_label)
        elif source_label is not None:
            region_mask &= False
        selected |= region_mask
    return selected


def build_cleanup_deviation_viewer(
    cleanup_state,
    *,
    preview=None,
    region_labels=None,
):
    deviation = dict(cleanup_state.get("last_deviation") or {})
    preview = dict(preview or cleanup_state.get("last_preview") or {})
    combined_map = np.asarray(deviation.get("combined_map"))
    per_region_maps = dict(deviation.get("per_region_maps") or {})
    region_order = list(deviation.get("region_order") or [])
    cluster_info = dict(cleanup_state.get("cluster_info") or {})
    step_removed_mask = np.asarray(preview.get("step_removed_mask"), dtype=bool) if preview.get("step_removed_mask") is not None else None
    total_removed_mask = np.asarray(cleanup_state.get("removed_total_mask"), dtype=bool)
    if step_removed_mask is None or step_removed_mask.shape != combined_map.shape:
        step_removed_mask = np.zeros_like(combined_map, dtype=bool)

    scale_toggle = widgets.ToggleButtons(
        options=[("Robust percentile", "robust_2_98"), ("Full range", "full_range")],
        value="robust_2_98",
        description="Color scale:",
        layout=widgets.Layout(width="auto"),
        style={"description_width": "74px"},
    )
    removed_toggle = widgets.ToggleButtons(
        options=[("Show removed", True), ("Hide removed", False)],
        value=True,
        description="Overlay:",
        layout=widgets.Layout(width="auto"),
        style={"description_width": "56px"},
    )
    view_toggle = widgets.ToggleButtons(
        options=[("Zoom", "zoom"), ("Full", "full")],
        value="zoom",
        description="View:",
        layout=widgets.Layout(width="auto"),
        style={"description_width": "40px"},
    )

    region_options = [("Combined", "__combined__")]
    if cleanup_state["input_mode"] == "clusters":
        for region_id in region_order:
            region_key = str(region_id)
            region_meta = next(
                (
                    item
                    for item in cleanup_state.get("selected_cluster_regions", [])
                    if str(item.get("region_id")) == region_key
                ),
                {},
            )
            cluster_id = region_meta.get("cluster_id")
            label = None
            if cluster_id is not None:
                label = region_labels.get(int(cluster_id)) if region_labels else cluster_info.get(int(cluster_id), {}).get("name")
            source = region_meta.get("source_mask")
            label = label or region_meta.get("cluster_name") or region_key
            if source:
                label = f"{source} / {label}"
            region_options.append((label, region_key))
    region_dropdown = widgets.Dropdown(
        options=region_options,
        value="__combined__",
        description="Inspect:",
        disabled=cleanup_state["input_mode"] != "clusters",
        layout=widgets.Layout(width="220px"),
        style={"description_width": "54px"},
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

    def _selected_map():
        if region_dropdown.value == "__combined__":
            return combined_map, _current_cleanup_mask(cleanup_state)
        region_id = str(region_dropdown.value)
        region_map = np.asarray(per_region_maps.get(region_id))
        region_mask = np.isfinite(region_map)
        return region_map, region_mask

    def _make_figure(*, scale_mode, full_view=False, show_removed=True):
        map_data, view_mask = _selected_map()
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(6.6, 4.8), constrained_layout=True)
        cmap = plt.get_cmap("turbo").copy()
        cmap.set_bad((0.93, 0.93, 0.93, 1.0))
        vmin, vmax, scale_label = _display_limits(map_data, scale_mode=scale_mode)
        image = ax.imshow(
            map_data,
            cmap=cmap,
            norm=mcolors.Normalize(vmin=vmin, vmax=vmax),
            interpolation="nearest",
        )
        if show_removed and total_removed_mask.any():
            removed_cmap = ListedColormap([(0.0, 0.0, 0.0, 0.0), (0.35, 0.35, 0.35, 1.0)])
            ax.imshow(np.where(total_removed_mask, 1.0, np.nan), cmap=removed_cmap, alpha=0.32, interpolation="nearest")
        if show_removed and step_removed_mask.any():
            step_cmap = ListedColormap([(0.0, 0.0, 0.0, 0.0), (0.85, 0.18, 0.18, 1.0)])
            ax.imshow(np.where(step_removed_mask, 1.0, np.nan), cmap=step_cmap, alpha=0.78, interpolation="nearest")
            ax.contour(step_removed_mask.astype(float), levels=[0.5], colors=["#c62828"], linewidths=0.8)
        ax.axis("off")
        if not full_view:
            apply_mask_zoom(ax, view_mask, margin=10)
        cbar = fig.colorbar(image, ax=ax, label="Euclidean deviation", fraction=0.05, pad=0.02)
        cbar.ax.tick_params(labelsize=8)
        note_html.value = (
            "<div style='font-size:11px;color:#60736e;line-height:1.35;margin:2px 0 0;'>"
            f"{scale_label}. "
            f"Iteration {int(cleanup_state.get('iteration_count', 0))}. "
            "Colors show Euclidean distance from the current working-region mean. "
            "Red overlay marks pixels that would be removed in the current step."
            "</div>"
        )
        return fig

    def render(*_args):
        close_current_figure()
        with output:
            clear_output(wait=True)
            figure = _make_figure(
                scale_mode=scale_toggle.value,
                full_view=(view_toggle.value == "full"),
                show_removed=bool(removed_toggle.value),
            )
            state["figure"] = figure
            display(figure.canvas if hasattr(figure, "canvas") else figure)

    for control in (scale_toggle, removed_toggle, view_toggle, region_dropdown):
        control.observe(lambda change: render() if change["name"] == "value" else None, names="value")

    render()
    controls_box = widgets.HBox(
        [region_dropdown, scale_toggle, view_toggle, removed_toggle],
        layout=widgets.Layout(
            flex_flow="row wrap",
            gap="6px",
            align_items="center",
            margin="2px 0 0",
        ),
    )
    viewer = widgets.VBox([
        widgets.HTML("<div style='font-weight:800;margin:0 0 2px;'>Spectral cleanup deviation map</div>"),
        output,
        note_html,
        controls_box,
    ], layout=widgets.Layout(gap="4px"))
    viewer._hyperspectral_close = close_current_figure
    viewer._hyperspectral_disposable = True
    return viewer


__all__ = ["build_cleanup_deviation_viewer"]
