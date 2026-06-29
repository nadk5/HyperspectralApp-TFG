"""Pure mask geometry and region helpers."""

import numpy as np
from matplotlib.path import Path
from scipy.ndimage import binary_erosion


REGION_COLOR_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#4e79a7",
    "#f28e2b",
    "#59a14f",
    "#e15759",
    "#76b7b2",
    "#edc948",
    "#b07aa1",
    "#ff9da7",
    "#9c755f",
    "#bab0ab",
]


def _get_region_color(index):
    return REGION_COLOR_PALETTE[int(index) % len(REGION_COLOR_PALETTE)]


def _make_region_metadata(region_id, label, color, source_type, pixel_count, extra_metadata=None):
    metadata = {
        "id": int(region_id),
        "label": str(label),
        "color": color,
        "source_type": str(source_type),
        "pixel_count": int(pixel_count),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return metadata


def _directional_suffix(index, total, orientation):
    axis_words = (
        ["left", "center", "right"] if orientation == "horizontal"
        else ["top", "middle", "bottom"]
    )
    if total == 1:
        return axis_words[1] if len(axis_words) > 1 else "region"
    if total == 2:
        return [axis_words[0], axis_words[-1]][int(index)]
    if total == 3:
        return axis_words[int(index)]
    if total == 4:
        return ["top", "upper-middle", "lower-middle", "bottom"][int(index)] if orientation != "horizontal" else ["left", "left-center", "right-center", "right"][int(index)]
    if int(index) == 0:
        return axis_words[0]
    if int(index) == int(total) - 1:
        return axis_words[-1]
    middle_index = int(index)
    return f"inner {middle_index}"


def _build_geometric_region_metadata(region_masks, *, mode, orientation):
    region_labels = []
    region_metadata = []
    if mode == "whole":
        label = "Whole mask"
        region_labels.append(label)
        region_metadata.append(_make_region_metadata(
            region_id=1,
            label=label,
            color=_get_region_color(0),
            source_type="whole_mask",
            pixel_count=int(np.asarray(region_masks[0]).astype(bool).sum()),
            extra_metadata={"region_kind": "whole_mask"},
        ))
        return region_labels, region_metadata

    source_type = "horizontal_region" if orientation == "horizontal" else "vertical_region"
    total = len(region_masks)
    for idx, region_mask in enumerate(region_masks):
        suffix = _directional_suffix(idx, total, orientation)
        label = f"Region {idx + 1} - {suffix}"
        region_labels.append(label)
        region_metadata.append(_make_region_metadata(
            region_id=idx + 1,
            label=label,
            color=_get_region_color(idx),
            source_type=source_type,
            pixel_count=int(np.asarray(region_mask).astype(bool).sum()),
            extra_metadata={
                "region_kind": "geometric",
                "orientation": orientation,
                "order_index": idx,
            },
        ))
    return region_labels, region_metadata


def compute_region_masks_by_vertical_subdivision(mask, n_regions):
    rows, cols = np.where(mask)
    unique_rows = np.unique(rows)

    if n_regions < 1:
        raise ValueError("n_regions must be at least 1")
    if len(unique_rows) == 0:
        raise ValueError("Mask is empty.")
    if n_regions > len(unique_rows):
        raise ValueError("n_regions larger than number of facade rows")

    split_rows = np.array_split(unique_rows, n_regions)
    region_masks = []
    for region_row_values in split_rows:
        region_mask = np.zeros_like(mask, dtype=bool)
        for r in region_row_values:
            region_mask[r] = mask[r]
        region_masks.append(region_mask)
    return region_masks


def compute_region_masks_by_horizontal_subdivision(mask, n_regions):
    rows, cols = np.where(mask)
    unique_cols = np.unique(cols)

    if n_regions < 1:
        raise ValueError("n_regions must be at least 1")
    if len(unique_cols) == 0:
        raise ValueError("Mask is empty.")
    if n_regions > len(unique_cols):
        raise ValueError("n_regions larger than number of facade columns")

    split_cols = np.array_split(unique_cols, n_regions)
    region_masks = []
    for region_col_values in split_cols:
        region_mask = np.zeros_like(mask, dtype=bool)
        for c in region_col_values:
            region_mask[:, c] = mask[:, c]
        region_masks.append(region_mask)
    return region_masks


def region_map_from_masks(region_masks, shape):
    region_map = np.full(shape, np.nan)
    for i, region_mask in enumerate(region_masks):
        region_map[region_mask] = i + 1
    return region_map


def _normalize_cluster_region_metadata(cluster_ids, cluster_names=None, cluster_colors=None, cluster_pixel_counts=None):
    names = cluster_names or {}
    colors = cluster_colors or {}
    counts = cluster_pixel_counts or {}
    region_metadata = []
    for cluster_id in cluster_ids:
        cid = int(cluster_id)
        region_metadata.append({
            "id": len(region_metadata) + 1,
            "label": names.get(cid) or f"Cluster {cid}",
            "color": colors.get(cid) or _get_region_color(len(region_metadata)),
            "source_type": "cluster_region",
            "region_kind": "cluster",
            "cluster_id": cid,
            "cluster_name": names.get(cid) or f"Cluster {cid}",
            "cluster_color": colors.get(cid) or _get_region_color(len(region_metadata)),
            "pixel_count": int(counts.get(cid, 0)),
        })
    return region_metadata


def build_area_definition(mask, mode="whole", orientation="vertical", n_regions=1):
    mask = np.asarray(mask).astype(bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D boolean array")
    if not mask.any():
        raise ValueError("Mask is empty.")

    if mode == "whole":
        region_masks = [mask.copy()]
        metadata = {"mode": "whole", "orientation": None, "n_regions": 1}
    elif mode == "auto":
        if orientation == "horizontal":
            region_masks = compute_region_masks_by_horizontal_subdivision(mask, int(n_regions))
        else:
            orientation = "vertical"
            region_masks = compute_region_masks_by_vertical_subdivision(mask, int(n_regions))
        metadata = {"mode": "auto", "orientation": orientation, "n_regions": len(region_masks)}
    elif mode == "manual":
        region_masks = [mask.copy()]
        region_labels = ["Manual area (scaffold)"]
        region_metadata = [_make_region_metadata(
            region_id=1,
            label="Manual area (scaffold)",
            color=_get_region_color(0),
            source_type="manual_region",
            pixel_count=int(mask.sum()),
            extra_metadata={"region_kind": "manual", "scaffolded": True},
        )]
        metadata = {"mode": "manual", "orientation": None, "n_regions": 1, "scaffolded": True, "source_type": "manual_region"}
        return {
            "mode": metadata["mode"],
            "orientation": metadata.get("orientation"),
            "n_regions": metadata["n_regions"],
            "region_masks": region_masks,
            "region_labels": region_labels,
            "region_map": region_map_from_masks(region_masks, mask.shape),
            "analysis_mask": mask.copy(),
            "region_metadata": region_metadata,
            "metadata": metadata,
        }
    else:
        raise ValueError("mode must be 'whole', 'auto', or 'manual'")

    region_labels, region_metadata = _build_geometric_region_metadata(
        region_masks,
        mode=metadata["mode"],
        orientation=metadata.get("orientation"),
    )
    metadata["source_type"] = region_metadata[0]["source_type"] if region_metadata else None

    return {
        "mode": metadata["mode"],
        "orientation": metadata.get("orientation"),
        "n_regions": metadata["n_regions"],
        "region_masks": region_masks,
        "region_labels": region_labels,
        "region_map": region_map_from_masks(region_masks, mask.shape),
        "analysis_mask": mask.copy(),
        "region_metadata": region_metadata,
        "metadata": metadata,
    }


def build_cluster_area_definition(
    analysis_mask,
    cluster_label_map,
    selected_clusters,
    *,
    cluster_names=None,
    cluster_colors=None,
    cluster_pixel_counts=None,
    source_artifact_id=None,
    source_scope=None,
    source_name=None,
):
    analysis_mask = np.asarray(analysis_mask).astype(bool)
    label_map = np.asarray(cluster_label_map)
    if analysis_mask.ndim != 2:
        raise ValueError("analysis_mask must be a 2D boolean array.")
    if label_map.ndim != 2:
        raise ValueError("cluster_label_map must be 2D.")
    if tuple(analysis_mask.shape) != tuple(label_map.shape):
        raise ValueError("analysis_mask and cluster_label_map must have the same shape.")
    if not analysis_mask.any():
        raise ValueError("Analysis mask is empty.")

    cluster_ids = []
    seen = set()
    for value in selected_clusters or []:
        cid = int(value)
        if cid in seen:
            continue
        seen.add(cid)
        cluster_ids.append(cid)
    if not cluster_ids:
        raise ValueError("Select at least one clustering region.")

    region_masks = []
    region_labels = []
    normalized_counts = {}
    normalized_cluster_ids = []
    for cluster_id in cluster_ids:
        region_mask = np.logical_and(analysis_mask, label_map == int(cluster_id))
        if not region_mask.any():
            continue
        normalized_cluster_ids.append(int(cluster_id))
        region_masks.append(region_mask)
        region_labels.append((cluster_names or {}).get(int(cluster_id)) or f"Cluster {int(cluster_id)}")
        normalized_counts[int(cluster_id)] = int(region_mask.sum())

    if not region_masks:
        raise ValueError("Selected clustering regions do not contain any pixels in the current analysis area.")

    region_metadata = _normalize_cluster_region_metadata(
        normalized_cluster_ids,
        cluster_names=cluster_names,
        cluster_colors=cluster_colors,
        cluster_pixel_counts={**normalized_counts, **(cluster_pixel_counts or {})},
    )
    for item in region_metadata:
        item["pixel_count"] = normalized_counts.get(int(item["cluster_id"]), int(item.get("pixel_count", 0)))

    metadata = {
        "mode": "selected_clusters",
        "orientation": None,
        "n_regions": len(region_masks),
        "source_type": "cluster_artifact",
        "input_source_type": "cluster_artifact",
        "source_artifact_id": source_artifact_id,
        "source_scope": source_scope,
        "source_name": source_name,
        "region_source_type": "cluster_region",
        "selected_cluster_ids": [int(item["cluster_id"]) for item in region_metadata],
        "selected_cluster_names": [item.get("cluster_name") for item in region_metadata],
        "selected_cluster_colors": [item.get("cluster_color") for item in region_metadata],
        "cluster_pixel_counts": {
            str(item["cluster_id"]): int(item.get("pixel_count", 0))
            for item in region_metadata
        },
        "region_source_label": "Selected clustering regions",
    }

    return {
        "mode": metadata["mode"],
        "orientation": metadata.get("orientation"),
        "n_regions": metadata["n_regions"],
        "region_masks": region_masks,
        "region_labels": region_labels,
        "region_map": region_map_from_masks(region_masks, analysis_mask.shape),
        "analysis_mask": analysis_mask.copy(),
        "region_metadata": region_metadata,
        "metadata": metadata,
    }


def crop_cube_with_bounds(cube_data, waves, roi_bounds):
    """Crop a ``bands x rows x cols`` cube using row/column bounds."""

    r0 = roi_bounds["row_min"]
    r1 = roi_bounds["row_max"]
    c0 = roi_bounds["col_min"]
    c1 = roi_bounds["col_max"]
    return cube_data[:, r0:r1, c0:c1].copy(), waves.copy()


def rectangle_mask_from_bounds(shape, row_min, row_max, col_min, col_max):
    rows, cols = shape
    r0 = max(0, int(np.floor(row_min)))
    r1 = min(rows, int(np.ceil(row_max)))
    c0 = max(0, int(np.floor(col_min)))
    c1 = min(cols, int(np.ceil(col_max)))
    if r1 <= r0 or c1 <= c0:
        raise ValueError("Invalid rectangle bounds.")
    mask = np.zeros(shape, dtype=bool)
    mask[r0:r1, c0:c1] = True
    return mask


def polygon_mask_from_vertices(shape, vertices):
    if len(vertices) < 3:
        raise ValueError("A polygon needs at least 3 vertices.")
    rows, cols = shape
    yy, xx = np.mgrid[:rows, :cols]
    points = np.column_stack((xx.ravel() + 0.5, yy.ravel() + 0.5))
    path = Path(vertices, closed=True)
    return path.contains_points(points).reshape(shape)


def apply_brush(mask, row, col, radius, value):
    """Edit a circular neighborhood centered at ``row, col`` in-place."""

    h, w = mask.shape
    r0 = max(0, row - radius)
    r1 = min(h, row + radius + 1)
    c0 = max(0, col - radius)
    c1 = min(w, col + radius + 1)

    rr, cc = np.ogrid[r0:r1, c0:c1]
    circle = (rr - row) ** 2 + (cc - col) ** 2 <= radius ** 2

    submask = mask[r0:r1, c0:c1].copy()
    submask[circle] = value
    mask[r0:r1, c0:c1] = submask


def apply_geometry_mask(mask, geometry_mask, mode):
    if mode == "add":
        mask[geometry_mask] = True
    elif mode == "delete":
        mask[geometry_mask] = False
    else:
        raise ValueError(f"Unsupported edit mode: {mode}")


def get_analysis_mask(full_mask, buffer_pixels=0):
    full_mask = np.asarray(full_mask).astype(bool)
    if buffer_pixels <= 0:
        return full_mask.copy()
    structure = np.ones((2 * buffer_pixels + 1, 2 * buffer_pixels + 1), dtype=bool)
    return binary_erosion(full_mask, structure=structure)


def build_analysis_mask_from_clusters(cluster_label_map, selected_clusters):
    label_map = np.asarray(cluster_label_map)
    selected = [int(v) for v in selected_clusters]
    if label_map.ndim != 2:
        raise ValueError("cluster_label_map must be 2D.")
    if len(selected) == 0:
        return np.zeros_like(label_map, dtype=bool)
    return np.isin(label_map, selected)


def get_cluster_masks(cluster_label_map, n_clusters=None):
    label_map = np.asarray(cluster_label_map)
    if label_map.ndim != 2:
        raise ValueError("cluster_label_map must be 2D.")
    if n_clusters is None:
        valid = label_map[label_map >= 0]
        n_clusters = int(valid.max()) + 1 if valid.size > 0 else 0
    return [(label_map == cluster_id) for cluster_id in range(int(n_clusters))]
