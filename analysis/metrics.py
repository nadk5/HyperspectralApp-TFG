"""Pure analysis metric helpers for region and deviation outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from preprocess.spectral_stats import euclidean_distance_from_reference
from preprocess.despike import compute_envelope, extract_masked_spectra


def make_pixelwise_map(values, rows, cols, shape):
    out = np.full(shape, np.nan)
    out[rows, cols] = values
    return out


def build_region_dataset(cube_data, region_definition):
    region_data = []
    region_metadata = list(region_definition.get("region_metadata", []))
    for idx, (label, region_mask) in enumerate(zip(region_definition["region_labels"], region_definition["region_masks"])):
        spectra, rows, cols = extract_masked_spectra(cube_data, region_mask)
        metadata = dict(region_metadata[idx] if idx < len(region_metadata) else {})
        region_data.append({
            "label": label,
            "mask": region_mask,
            "spectra": spectra,
            "rows": rows,
            "cols": cols,
            "pixel_count": int(region_mask.sum()),
            "metadata": metadata,
        })
    return region_data


def get_region_source_type(region):
    return str((region.get("metadata") or {}).get("source_type") or "region")


def get_region_color(region, index=0):
    metadata = region.get("metadata") or {}
    return metadata.get("color") or metadata.get("cluster_color") or f"C{index}"


def get_region_label(region):
    metadata = region.get("metadata") or {}
    return metadata.get("label") or region.get("label") or "Region"


def is_cluster_region_set(region_data):
    if not region_data:
        return False
    return all(get_region_source_type(region) == "cluster_region" for region in region_data)


def compute_region_summary_table(region_data):
    records = []
    global_spectra = None
    if region_data:
        global_spectra = np.concatenate([region["spectra"] for region in region_data if region["spectra"].size > 0], axis=1)
    global_mean = global_spectra.mean(axis=1, keepdims=True) if global_spectra is not None and global_spectra.size > 0 else None
    for idx, region in enumerate(region_data):
        _, _, mean_spectrum, std_spectrum = compute_envelope(region["spectra"])
        metadata = dict(region.get("metadata") or {})
        record = {
            "region_id": int(metadata.get("id", idx + 1)),
            "region": get_region_label(region),
            "region_label": get_region_label(region),
            "region_color": get_region_color(region, idx),
            "region_source_type": get_region_source_type(region),
            "pixel_count": region["pixel_count"],
            "mean_dn_global": float(np.mean(mean_spectrum)),
            "std_dn_global": float(np.mean(std_spectrum)),
            "mean_region_variability": float(np.mean(std_spectrum)),
        }
        if global_mean is not None:
            per_pixel_global_distance = euclidean_distance_from_reference(region["spectra"], global_mean[:, 0])
            region_mean_distance_to_global = float(
                euclidean_distance_from_reference(
                    mean_spectrum[:, np.newaxis],
                    global_mean[:, 0],
                )[0]
            )
            record["mean_distance_to_global_mean"] = float(region_mean_distance_to_global)
            record["mean_pixel_distance_to_global_mean"] = float(np.mean(per_pixel_global_distance))
        if metadata.get("cluster_id") is not None:
            record["cluster_id"] = int(metadata["cluster_id"])
            record["cluster_name"] = metadata.get("cluster_name", get_region_label(region))
            record["cluster_color"] = metadata.get("cluster_color", get_region_color(region, idx))
        records.append(record)
    return pd.DataFrame(records)


def compute_neighbor_difference_curves(region_data):
    curves = []
    if len(region_data) < 2:
        return curves
    region_means = [compute_envelope(region["spectra"])[2] for region in region_data]
    for i in range(len(region_means) - 1):
        curves.append({
            "label": f"{region_data[i]['label']} - {region_data[i + 1]['label']}",
            "values": region_means[i] - region_means[i + 1],
        })
    return curves


def compute_region_global_mean_deviation_curves(region_data):
    if not region_data:
        return [], None
    all_spectra = np.concatenate([region["spectra"] for region in region_data if region["spectra"].size > 0], axis=1)
    if all_spectra.size == 0:
        return [], None
    global_mean = all_spectra.mean(axis=1)
    curves = []
    for idx, region in enumerate(region_data):
        region_mean = compute_envelope(region["spectra"])[2]
        curves.append({
            "label": get_region_label(region),
            "values": region_mean - global_mean,
            "color": get_region_color(region, idx),
        })
    return curves, global_mean


def compute_region_variability_summary(region_data):
    records = []
    for idx, region in enumerate(region_data):
        spectra = region["spectra"]
        if spectra.size == 0:
            continue
        _, _, mean_spectrum, std_spectrum = compute_envelope(spectra)
        per_pixel_distance = euclidean_distance_from_reference(spectra, mean_spectrum)
        records.append({
            "region_id": int((region.get("metadata") or {}).get("id", idx + 1)),
            "region": get_region_label(region),
            "region_color": get_region_color(region, idx),
            "region_source_type": get_region_source_type(region),
            "pixel_count": int(region["pixel_count"]),
            "mean_variability": float(np.mean(std_spectrum)),
            "mean_pixel_distance_to_region_mean": float(np.mean(per_pixel_distance)),
            "max_pixel_distance_to_region_mean": float(np.max(per_pixel_distance)),
        })
    return pd.DataFrame(records)


def compute_vertical_spectral_profile(cube_data, analysis_mask):
    n_bands, n_rows, _ = cube_data.shape
    vertical_profile = np.full((n_rows, n_bands), np.nan)
    for r in range(n_rows):
        valid_cols = np.where(analysis_mask[r])[0]
        if len(valid_cols) > 0:
            vertical_profile[r] = cube_data[:, r, valid_cols].mean(axis=1)
    valid_rows = ~np.isnan(vertical_profile).all(axis=1)
    return vertical_profile[valid_rows], valid_rows


def compute_global_mean_deviation_map(cube_data, analysis_mask):
    spectra, rows, cols = extract_masked_spectra(cube_data, analysis_mask)
    global_mean = spectra.mean(axis=1, keepdims=True)
    deviations = euclidean_distance_from_reference(spectra, global_mean[:, 0])
    return make_pixelwise_map(deviations, rows, cols, analysis_mask.shape)


def compute_reference_mean_spectrum(cube_data, reference_mask):
    spectra, _, _ = extract_masked_spectra(cube_data, reference_mask)
    if spectra.size == 0:
        raise ValueError("Reference mask contains no pixels.")
    return spectra.mean(axis=1, keepdims=True)


def compute_deviation_map_for_reference(cube_data, target_mask, reference_mean):
    spectra, rows, cols = extract_masked_spectra(cube_data, target_mask)
    if spectra.size == 0:
        return make_pixelwise_map(np.array([]), np.array([], dtype=int), np.array([], dtype=int), target_mask.shape)
    deviations = euclidean_distance_from_reference(spectra, np.asarray(reference_mean).reshape(-1))
    return make_pixelwise_map(deviations, rows, cols, target_mask.shape)


def build_deviation_map_bundle(cube_data, analysis_mask, region_definition):
    analysis_mask = np.asarray(analysis_mask).astype(bool)
    global_mean = compute_reference_mean_spectrum(cube_data, analysis_mask)
    whole_map = compute_deviation_map_for_reference(cube_data, analysis_mask, global_mean)

    region_maps_global = []
    region_maps_self = []
    region_options = []
    region_metadata = list(region_definition.get("region_metadata") or [])
    for idx, region_mask in enumerate(region_definition.get("region_masks", [])):
        region_meta = dict(region_metadata[idx] if idx < len(region_metadata) else {})
        region_label = region_meta.get("label") or (region_definition.get("region_labels") or [f"Region {idx + 1}"])[idx]
        region_color = region_meta.get("color") or region_meta.get("cluster_color") or f"C{idx}"
        region_options.append({
            "id": int(region_meta.get("id", idx + 1)),
            "label": region_label,
            "color": region_color,
            "source_type": region_meta.get("source_type", "region"),
        })
        region_maps_global.append(compute_deviation_map_for_reference(cube_data, region_mask, global_mean))
        region_mean = compute_reference_mean_spectrum(cube_data, region_mask)
        region_maps_self.append(compute_deviation_map_for_reference(cube_data, region_mask, region_mean))

    return {
        "schema_version": 1,
        "default_scope": "whole_active_area",
        "default_reference": "global_mean",
        "default_color_scale": "robust_2_98",
        "default_percentiles": [2.0, 98.0],
        "whole_active_area_map": whole_map,
        "region_global_maps": region_maps_global,
        "region_self_maps": region_maps_self,
        "region_options": region_options,
        "region_source_type": region_definition.get("metadata", {}).get("region_source_type"),
    }


__all__ = [
    "build_deviation_map_bundle",
    "build_region_dataset",
    "compute_deviation_map_for_reference",
    "compute_global_mean_deviation_map",
    "compute_neighbor_difference_curves",
    "compute_reference_mean_spectrum",
    "compute_region_global_mean_deviation_curves",
    "compute_region_summary_table",
    "compute_region_variability_summary",
    "compute_vertical_spectral_profile",
    "get_region_color",
    "get_region_label",
    "get_region_source_type",
    "is_cluster_region_set",
    "make_pixelwise_map",
]
