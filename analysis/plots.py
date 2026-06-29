"""Matplotlib figure helpers and compatibility wrappers for analysis outputs."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.patches import Patch

from analysis.metrics import get_region_color, get_region_label
from preprocess.despike import compute_envelope
from visualization.spectra import compute_mode_spectrum, plot_mean_mode_curves
from preprocess.wavelength_exclusions import shade_excluded_wavelength_ranges
from visualization.clusters import make_cluster_cmap, render_cluster_overlay_on_axis
from visualization.masks import apply_mask_zoom, get_mask_display_bounds


def build_spatial_result_viewer(*args, **kwargs):
    from ui.widgets.analysis_viewers import build_spatial_result_viewer as _build_spatial_result_viewer

    return _build_spatial_result_viewer(*args, **kwargs)


def plot_global_deviation_map(*args, **kwargs):
    from ui.widgets.analysis_viewers import plot_global_deviation_map as _plot_global_deviation_map

    return _plot_global_deviation_map(*args, **kwargs)


def _build_region_overlay_cmap(region_definition):
    region_metadata = list(region_definition.get("region_metadata") or [])
    if region_definition.get("mode") == "selected_clusters":
        cluster_colors = [
            item.get("color") or item.get("cluster_color") or f"C{idx}"
            for idx, item in enumerate(region_metadata)
        ]
        cmap = make_cluster_cmap(cluster_colors)
        cmap.set_bad((0.0, 0.0, 0.0, 0.0))
        return cmap
    colors = [(0.0, 0.0, 0.0, 0.0)]
    for idx, item in enumerate(region_metadata):
        color = item.get("color") or item.get("cluster_color") or f"C{idx}"
        colors.append(to_rgba(color, alpha=0.58))
    cmap = ListedColormap(colors)
    cmap.set_bad((0.0, 0.0, 0.0, 0.0))
    return cmap


def _build_region_overlay_norm(region_definition):
    n_regions = int(region_definition.get("n_regions") or 0)
    if n_regions <= 0:
        return None
    boundaries = np.arange(-0.5, n_regions + 1.5, 1.0)
    return mcolors.BoundaryNorm(boundaries, ncolors=n_regions + 1)


def _region_overlay_title(region_definition):
    if region_definition.get("mode") == "selected_clusters":
        return f"Selected clustering regions ({region_definition['n_regions']})"
    orientation = region_definition.get("orientation")
    if region_definition.get("mode") == "whole":
        return "Whole analysis region"
    if orientation == "horizontal":
        return f"Horizontal analysis regions ({region_definition['n_regions']})"
    if orientation == "vertical":
        return f"Vertical analysis regions ({region_definition['n_regions']})"
    return f"Analysis regions ({region_definition['n_regions']})"


def _build_region_legend_items(region_definition):
    items = []
    for idx, item in enumerate(region_definition.get("region_metadata") or []):
        label = item.get("label") or (region_definition.get("region_labels") or [])[idx]
        color = item.get("color") or item.get("cluster_color") or f"C{idx}"
        items.append((label, color))
    if items:
        return items
    for idx, label in enumerate(region_definition.get("region_labels") or []):
        items.append((label, f"C{idx}"))
    return items


def plot_global_envelope_analysis(waves, spectra, display_mode="mean", excluded_wavelength_ranges=None):
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(11, 6))
    min_spectrum, max_spectrum, mean_spectrum, _ = compute_envelope(spectra)
    mode_spectrum = compute_mode_spectrum(spectra)
    ax.fill_between(waves, min_spectrum, max_spectrum, alpha=0.25, label="Min-max range")
    plot_mean_mode_curves(
        ax, waves, "Facade", mean_spectrum, mode_spectrum,
        base_color="black", display_mode=display_mode,
    )
    shade_excluded_wavelength_ranges(ax, waves, excluded_wavelength_ranges)
    ax.set_title("Processed facade spectra: full min-max range and mean/mode")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Counts (DN)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_region_overlay_analysis(false_rgb, analysis_mask, region_definition):
    overlay_cmap = _build_region_overlay_cmap(region_definition)
    overlay_norm = _build_region_overlay_norm(region_definition)
    overlay_title = _region_overlay_title(region_definition)
    legend_items = _build_region_legend_items(region_definition)
    is_cluster_overlay = region_definition.get("mode") == "selected_clusters"

    def _make_figure(full_view=False, show_background=False):
        with plt.ioff():
            fig, ax = plt.subplots(figsize=(8.6, 6.6))
        if is_cluster_overlay:
            cluster_names = [label for label, _ in legend_items]
            cluster_colors = [color for _, color in legend_items]
            render_cluster_overlay_on_axis(
                ax,
                false_rgb,
                region_definition["region_map"],
                cluster_names=cluster_names,
                cluster_colors=cluster_colors,
                overlay_alpha=0.8,
                title=overlay_title,
                legend_title="Clusters",
                outline_mask=None,
            )
            if not full_view:
                apply_mask_zoom(ax, analysis_mask, margin=10)
            if legend_items:
                fig.subplots_adjust(right=0.80)
            else:
                fig.tight_layout()
            return fig

        ax.imshow(false_rgb)
        ax.imshow(analysis_mask, cmap="Greys", alpha=0.08)
        ax.imshow(
            region_definition["region_map"],
            cmap=overlay_cmap,
            norm=overlay_norm,
            alpha=0.92,
            interpolation="nearest",
        )
        ax.set_title(overlay_title)
        ax.axis("off")
        ax.contour(
            np.nan_to_num(region_definition["region_map"], nan=0),
            levels=np.arange(0.5, region_definition["n_regions"] + 0.5, 1),
            colors="white",
            linewidths=0.8,
        )
        if not full_view:
            apply_mask_zoom(ax, analysis_mask, margin=10)
        handles = [
            Patch(
                facecolor=color,
                edgecolor="white",
                linewidth=0.0,
                label=label,
            )
            for label, color in legend_items
        ]
        if handles:
            ax.legend(
                handles=handles,
                title="Regions",
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                borderaxespad=0.0,
                frameon=True,
                fontsize=9,
                title_fontsize=10,
            )
        fig.subplots_adjust(right=0.77)
        return fig

    return build_spatial_result_viewer(_make_figure, "Region overlay", add_background=False)


def plot_region_mean_comparison(waves, region_data, display_mode="mean", excluded_wavelength_ranges=None):
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(11, 6))
    for idx, region in enumerate(region_data):
        _, _, mean_spectrum, _ = compute_envelope(region["spectra"])
        mode_spectrum = compute_mode_spectrum(region["spectra"])
        base_color = get_region_color(region, idx)
        plot_mean_mode_curves(
            ax, waves, get_region_label(region), mean_spectrum, mode_spectrum,
            base_color=base_color, display_mode=display_mode,
        )
    shade_excluded_wavelength_ranges(ax, waves, excluded_wavelength_ranges)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Counts (DN)")
    ax.set_title("Mean/mode spectra comparison across regions")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_region_minmax_comparison(waves, region_data, display_mode="mean", excluded_wavelength_ranges=None):
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(11, 6))
    for idx, region in enumerate(region_data):
        min_spectrum, max_spectrum, mean_spectrum, _ = compute_envelope(region["spectra"])
        base_color = get_region_color(region, idx)
        label = get_region_label(region)
        ax.fill_between(waves, min_spectrum, max_spectrum, alpha=0.18, color=base_color, label=f"{label} range")
        mode_spectrum = compute_mode_spectrum(region["spectra"])
        plot_mean_mode_curves(
            ax, waves, label, mean_spectrum, mode_spectrum,
            base_color=base_color, display_mode=display_mode,
        )
    shade_excluded_wavelength_ranges(ax, waves, excluded_wavelength_ranges)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Counts (DN)")
    ax.set_title("Spectral variability comparison across facade regions")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_neighbor_difference_analysis(waves, difference_curves, excluded_wavelength_ranges=None):
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(11, 5))
    for curve in difference_curves:
        ax.plot(waves, curve["values"], linewidth=1.8, label=curve["label"])
    shade_excluded_wavelength_ranges(ax, waves, excluded_wavelength_ranges)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Difference in mean DN")
    ax.set_title("Spectral differences between neighboring regions")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_region_global_mean_deviation_analysis(waves, difference_curves, excluded_wavelength_ranges=None):
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(10.4, 5.4))
    for curve in difference_curves:
        ax.plot(waves, curve["values"], linewidth=2.0, label=curve["label"], color=curve.get("color"))
    ax.axhline(0.0, color="#444444", linewidth=1.0, alpha=0.65)
    shade_excluded_wavelength_ranges(ax, waves, excluded_wavelength_ranges)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Deviation from global mean DN")
    ax.set_title("Cluster mean spectra relative to the global selected-region mean")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
    fig.subplots_adjust(right=0.77)
    return fig


def plot_region_variability_summary(region_data):
    labels = [get_region_label(region) for region in region_data]
    values = [float(np.mean(compute_envelope(region["spectra"])[3])) for region in region_data]
    colors = [get_region_color(region, idx) for idx, region in enumerate(region_data)]
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(8.8, max(3.8, 0.55 * len(labels) + 1.4)))
    y_positions = np.arange(len(labels))
    ax.barh(y_positions, values, color=colors, edgecolor="none", alpha=0.9)
    ax.set_yticks(y_positions, labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean within-region variability (DN)")
    ax.set_title("Within-region spectral variability")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_vertical_profile_analysis(waves, vertical_profile_valid, excluded_wavelength_ranges=None):
    with plt.ioff():
        fig, ax = plt.subplots(figsize=(10, 6))
    image = ax.imshow(
        vertical_profile_valid,
        aspect="auto",
        cmap="turbo",
        extent=[waves[0], waves[-1], vertical_profile_valid.shape[0], 0],
    )
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Row index")
    ax.set_title("Vertical spectral profile of facade")
    shade_excluded_wavelength_ranges(ax, waves, excluded_wavelength_ranges)
    fig.colorbar(image, ax=ax, label="Mean DN")
    fig.tight_layout()
    return fig


__all__ = [
    "build_spatial_result_viewer",
    "plot_global_deviation_map",
    "plot_global_envelope_analysis",
    "plot_neighbor_difference_analysis",
    "plot_region_global_mean_deviation_analysis",
    "plot_region_mean_comparison",
    "plot_region_minmax_comparison",
    "plot_region_overlay_analysis",
    "plot_region_variability_summary",
    "plot_vertical_profile_analysis",
]
