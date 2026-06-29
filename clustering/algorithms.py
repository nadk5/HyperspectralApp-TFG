"""Pure spectral clustering algorithms and cluster spectra summaries."""

import numpy as np
from concurrent.futures import ThreadPoolExecutor

try:
    from sklearn.cluster import KMeans, MiniBatchKMeans
except Exception:  # pragma: no cover - fallback keeps clustering available.
    KMeans = None
    MiniBatchKMeans = None

from visualization.spectra import compute_mode_spectrum


MINIBATCH_KMEANS_PIXEL_THRESHOLD = 200_000
MINIBATCH_KMEANS_BATCH_SIZE = 8192
SAM_MINIBATCH_THRESHOLD = MINIBATCH_KMEANS_PIXEL_THRESHOLD
SAM_MINIBATCH_SAMPLE_SIZE = 100_000
SAM_ASSIGNMENT_CHUNK_SIZE = 50_000
CLUSTER_MODE_MAX_WORKERS = 8
SAM_OPTIMIZATION_MODE_FULL = "full_spherical_kmeans"
SAM_OPTIMIZATION_MODE_SAMPLED = "sampled_centroid_fit_full_assignment"


def _l2_normalize_rows(values, eps=1e-9):
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, np.float32(eps))


def _cluster_counts(labels, n_clusters):
    return np.bincount(np.asarray(labels, dtype=int), minlength=int(n_clusters)).astype(np.int64, copy=False)


def _mean_spectra_from_labels(pixel_spectra, labels, n_clusters):
    """Compute one mean spectrum per cluster with grouped band reductions."""

    pixel_spectra = np.asarray(pixel_spectra, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    n_clusters = int(n_clusters)
    if pixel_spectra.ndim != 2:
        raise ValueError("pixel_spectra must be a 2D array.")

    sums = np.zeros((n_clusters, pixel_spectra.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, pixel_spectra)
    counts = _cluster_counts(labels, n_clusters)
    means = np.full_like(sums, np.nan)
    nonzero = counts > 0
    means[nonzero] = sums[nonzero] / counts[nonzero, None]
    return means, counts


def _cluster_pixel_indices(label_map, cluster_ids):
    label_map = np.asarray(label_map)
    flat_labels = label_map.ravel()
    valid = flat_labels >= 0
    valid_positions = np.flatnonzero(valid)
    valid_labels = flat_labels[valid]
    grouped_positions = {}
    for cluster_id in cluster_ids:
        cid = int(cluster_id)
        positions = valid_positions[valid_labels == cid]
        if positions.size == 0:
            grouped_positions[cid] = None
            continue
        grouped_positions[cid] = np.unravel_index(positions, label_map.shape)
    return grouped_positions


def _cluster_inverse_indices(label_map, cluster_ids):
    label_map = np.asarray(label_map)
    cluster_ids = np.asarray(cluster_ids, dtype=int)
    if cluster_ids.size == 0:
        return np.empty((0,), dtype=int), np.empty((0,), dtype=int)
    flat_labels = label_map.ravel()
    remap_size = int(max(flat_labels.max(initial=-1), cluster_ids.max(initial=-1))) + 1
    if remap_size <= 0:
        return np.empty((0,), dtype=int), np.empty((0,), dtype=int)
    remap = np.full(remap_size, -1, dtype=int)
    remap[cluster_ids] = np.arange(cluster_ids.size, dtype=int)
    valid_mask = (flat_labels >= 0) & (flat_labels < remap_size)
    mapped = remap[flat_labels[valid_mask]]
    keep_mask = mapped >= 0
    valid_positions = np.flatnonzero(valid_mask)[keep_mask]
    return valid_positions, mapped[keep_mask]


def _assign_kmeans_labels(data, centroids):
    distances = ((data[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def _assign_sam_labels(data, centroids, chunk_size=SAM_ASSIGNMENT_CHUNK_SIZE):
    n_samples = data.shape[0]
    labels = np.empty(n_samples, dtype=int)
    best_similarities = np.empty(n_samples, dtype=np.float32)
    chunk_size = max(1, int(chunk_size))
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        similarities = data[start:stop] @ centroids.T
        labels[start:stop] = similarities.argmax(axis=1)
        best_similarities[start:stop] = similarities[np.arange(stop - start), labels[start:stop]]
    return labels, best_similarities


def _assign_sam_labels_normalized_chunks(data, centroids, chunk_size=SAM_ASSIGNMENT_CHUNK_SIZE):
    n_samples = data.shape[0]
    labels = np.empty(n_samples, dtype=int)
    best_similarities = np.empty(n_samples, dtype=np.float32)
    chunk_size = max(1, int(chunk_size))
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        normalized_chunk = _l2_normalize_rows(data[start:stop])
        similarities = normalized_chunk @ centroids.T
        labels[start:stop] = similarities.argmax(axis=1)
        best_similarities[start:stop] = similarities[np.arange(stop - start), labels[start:stop]]
    return labels, best_similarities


def _angular_inertia_from_similarities(best_similarities):
    return float(np.sum(np.arccos(np.clip(best_similarities, -1.0, 1.0)) ** 2))


def _fit_spherical_sam_centroids(
    normalized_data,
    n_clusters,
    rng,
    max_iter=25,
    assignment_chunk_size=SAM_ASSIGNMENT_CHUNK_SIZE,
):
    n_samples = normalized_data.shape[0]
    centroid_indices = rng.choice(n_samples, size=int(n_clusters), replace=False)
    centroids = normalized_data[centroid_indices].copy()
    labels = np.full(n_samples, -1, dtype=int)
    best_similarities = np.zeros(n_samples, dtype=np.float32)

    for _ in range(int(max_iter)):
        new_labels, best_similarities = _assign_sam_labels(
            normalized_data,
            centroids,
            chunk_size=assignment_chunk_size,
        )
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for idx in range(int(n_clusters)):
            cluster_values = normalized_data[labels == idx]
            if len(cluster_values) == 0:
                farthest_idx = int(np.argmin(best_similarities))
                centroids[idx] = normalized_data[farthest_idx]
                labels[farthest_idx] = idx
                best_similarities[farthest_idx] = 1.0
            else:
                centroid = cluster_values.mean(axis=0, dtype=np.float64)
                norm = np.linalg.norm(centroid)
                if norm <= 1e-9:
                    centroids[idx] = normalized_data[int(rng.integers(0, n_samples))]
                else:
                    centroids[idx] = (centroid / norm).astype(np.float32)

    return centroids


def _run_simple_kmeans(data, n_clusters, random_state=0, max_iter=25):
    n_samples = data.shape[0]
    if n_samples == 0:
        raise ValueError("ROI contains no pixels to cluster.")
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1.")
    if n_clusters > n_samples:
        raise ValueError("n_clusters cannot exceed the number of ROI pixels.")

    rng = np.random.default_rng(random_state)
    centroid_indices = rng.choice(n_samples, size=n_clusters, replace=False)
    centroids = data[centroid_indices].copy()

    labels = np.zeros(n_samples, dtype=int)
    for _ in range(max_iter):
        new_labels = _assign_kmeans_labels(data, centroids)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for idx in range(n_clusters):
            cluster_values = data[labels == idx]
            if len(cluster_values) == 0:
                farthest_idx = int(
                    np.argmax(((data - centroids[labels]) ** 2).sum(axis=1))
                )
                centroids[idx] = data[farthest_idx]
            else:
                centroids[idx] = cluster_values.mean(axis=0)

    inertia = float(((data - centroids[labels]) ** 2).sum())
    return labels, centroids, inertia


def _run_kmeans(data, n_clusters, random_state=0, max_iter=25):
    """Prefer sklearn's native implementation and keep a local fallback."""

    n_samples = data.shape[0]
    if n_samples == 0:
        raise ValueError("ROI contains no pixels to cluster.")
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1.")
    if n_clusters > n_samples:
        raise ValueError("n_clusters cannot exceed the number of ROI pixels.")

    if KMeans is None:
        labels, centroids, inertia = _run_simple_kmeans(
            data,
            n_clusters=n_clusters,
            random_state=random_state,
            max_iter=max_iter,
        )
        return labels, centroids, inertia, "simple_kmeans_fallback"

    if n_samples >= MINIBATCH_KMEANS_PIXEL_THRESHOLD and MiniBatchKMeans is not None:
        model = MiniBatchKMeans(
            n_clusters=int(n_clusters),
            random_state=int(random_state),
            max_iter=int(max_iter),
            batch_size=MINIBATCH_KMEANS_BATCH_SIZE,
            n_init=10,
        )
        labels = model.fit_predict(data)
        return (
            labels.astype(int),
            np.asarray(model.cluster_centers_, dtype=np.float64),
            float(model.inertia_),
            "sklearn_minibatch_kmeans",
        )

    model = KMeans(
        n_clusters=int(n_clusters),
        random_state=int(random_state),
        max_iter=int(max_iter),
        n_init=10,
    )
    labels = model.fit_predict(data)
    return labels.astype(int), np.asarray(model.cluster_centers_, dtype=np.float64), float(model.inertia_), "sklearn_kmeans"


def _run_spherical_sam_kmeans(
    data,
    n_clusters,
    random_state=0,
    max_iter=25,
    assignment_chunk_size=SAM_ASSIGNMENT_CHUNK_SIZE,
    minibatch_threshold=SAM_MINIBATCH_THRESHOLD,
    sample_size=SAM_MINIBATCH_SAMPLE_SIZE,
):
    """Cluster L2-normalized spectra by maximum cosine similarity.

    For normalized spectra, maximum cosine similarity is equivalent to minimum
    spectral angle, without constructing an expensive pairwise SAM matrix.
    """

    data = np.asarray(data, dtype=np.float32)
    n_samples = data.shape[0]
    if n_samples == 0:
        raise ValueError("ROI contains no pixels to cluster.")
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1.")
    if n_clusters > n_samples:
        raise ValueError("n_clusters cannot exceed the number of ROI pixels.")

    rng = np.random.default_rng(random_state)
    sample_count = min(
        n_samples,
        max(int(n_clusters), int(sample_size)),
    )
    use_sampled_fit = int(n_samples) >= int(minibatch_threshold) and sample_count < n_samples

    if use_sampled_fit:
        sample_indices = rng.choice(n_samples, size=sample_count, replace=False)
        fit_data = _l2_normalize_rows(data[sample_indices])
        centroids = _fit_spherical_sam_centroids(
            fit_data,
            n_clusters=int(n_clusters),
            rng=rng,
            max_iter=int(max_iter),
            assignment_chunk_size=int(assignment_chunk_size),
        )
        labels, best_similarities = _assign_sam_labels_normalized_chunks(
            data,
            centroids,
            chunk_size=assignment_chunk_size,
        )
        backend = "sampled_spherical_sam_kmeans"
        optimization_mode = SAM_OPTIMIZATION_MODE_SAMPLED
        n_pixels_used_for_centroid_fit = int(sample_count)
    else:
        normalized_data = _l2_normalize_rows(data)
        centroids = _fit_spherical_sam_centroids(
            normalized_data,
            n_clusters=int(n_clusters),
            rng=rng,
            max_iter=int(max_iter),
            assignment_chunk_size=int(assignment_chunk_size),
        )
        labels, best_similarities = _assign_sam_labels(
            normalized_data,
            centroids,
            chunk_size=assignment_chunk_size,
        )
        backend = "spherical_sam_kmeans"
        optimization_mode = SAM_OPTIMIZATION_MODE_FULL
        n_pixels_used_for_centroid_fit = int(n_samples)

    angular_inertia = _angular_inertia_from_similarities(best_similarities)
    sam_metadata = {
        "sam_optimized": bool(use_sampled_fit),
        "sam_optimization_mode": optimization_mode,
        "sam_threshold_pixels": int(minibatch_threshold),
        "sam_sample_size": int(sample_size),
        "n_pixels_total": int(n_samples),
        "n_pixels_used_for_centroid_fit": int(n_pixels_used_for_centroid_fit),
    }
    return labels.astype(int), np.asarray(centroids, dtype=np.float64), angular_inertia, backend, sam_metadata


def _normalize_clustering_method(method):
    value = str(method or "kmeans").strip().lower().replace("_", "-")
    if value in {"kmeans", "k-means", "k_means"}:
        return "kmeans"
    if value in {"sam", "spectral-angle", "spectral_angle", "sam-spherical-kmeans", "spherical-sam-kmeans"}:
        return "sam"
    raise ValueError("method must be 'kmeans' or 'sam'.")


def cluster_roi_by_spectra(
    cube_data,
    roi_mask,
    n_clusters=4,
    normalize=True,
    random_state=0,
    max_iter=25,
    method="kmeans",
    assignment_chunk_size=SAM_ASSIGNMENT_CHUNK_SIZE,
    sam_minibatch_threshold=SAM_MINIBATCH_THRESHOLD,
    sam_minibatch_sample_size=SAM_MINIBATCH_SAMPLE_SIZE,
    included_band_mask=None,
    wavelength_exclusion_metadata=None,
):
    roi_mask = np.asarray(roi_mask).astype(bool)
    if roi_mask.ndim != 2:
        raise ValueError("roi_mask must be a 2D boolean array.")
    if not roi_mask.any():
        raise ValueError("ROI is empty.")

    rows, cols = np.where(roi_mask)
    pixel_spectra = cube_data[:, rows, cols].T.astype(np.float32, copy=False)
    if included_band_mask is not None:
        included_band_mask = np.asarray(included_band_mask).astype(bool)
        if included_band_mask.shape[0] != pixel_spectra.shape[1]:
            raise ValueError("included_band_mask must match the cube band count.")
        if not included_band_mask.any():
            raise ValueError("included_band_mask excludes every wavelength band.")
        computational_spectra = pixel_spectra[:, included_band_mask]
    else:
        computational_spectra = pixel_spectra
    method = _normalize_clustering_method(method)
    sam_parameters = {}
    if method == "sam":
        clustering_input = computational_spectra
        labels, centroids, inertia, backend, sam_runtime_metadata = _run_spherical_sam_kmeans(
            clustering_input,
            n_clusters=int(n_clusters),
            random_state=int(random_state),
            max_iter=int(max_iter),
            assignment_chunk_size=int(assignment_chunk_size),
            minibatch_threshold=int(sam_minibatch_threshold),
            sample_size=int(sam_minibatch_sample_size),
        )
        normalization_used = True
        sam_parameters = {
            "sam_distance": "spectral_angle",
            "sam_implementation": "spherical_kmeans",
            "assignment_chunk_size": int(assignment_chunk_size),
            "full_pairwise_distance_matrix": False,
            **sam_runtime_metadata,
        }
    else:
        clustering_input = _l2_normalize_rows(computational_spectra) if normalize else computational_spectra.copy()
        labels, centroids, inertia, backend = _run_kmeans(
            clustering_input,
            n_clusters=int(n_clusters),
            random_state=int(random_state),
            max_iter=int(max_iter),
        )
        normalization_used = bool(normalize)

    counts = _cluster_counts(labels, int(n_clusters))
    order = np.argsort(counts)[::-1]
    remap = {int(old): int(new) for new, old in enumerate(order)}
    remapped_labels = order.argsort()[labels]
    remapped_counts = counts[order]
    remapped_centroids = centroids[order]

    label_map = np.full(roi_mask.shape, -1, dtype=int)
    label_map[rows, cols] = remapped_labels

    cluster_mean_spectra, _ = _mean_spectra_from_labels(
        pixel_spectra,
        remapped_labels,
        int(n_clusters),
    )

    return {
        "roi_mask": roi_mask.copy(),
        "cluster_label_map": label_map,
        "cluster_ids": list(range(int(n_clusters))),
        "cluster_counts": remapped_counts.astype(int).tolist(),
        "cluster_mean_spectra": np.asarray(cluster_mean_spectra, dtype=np.float64),
        "cluster_centroids": remapped_centroids,
        "cluster_names": [f"Cluster {i + 1}" for i in range(int(n_clusters))],
        "selected_clusters": list(range(int(n_clusters))),
        "suggested_main_cluster": int(np.argmax(remapped_counts)),
        "metadata": {
            "method": method,
            "clustering_method": method,
            "backend": backend,
            "clustering_dtype": "float32",
            "minibatch_pixel_threshold": int(MINIBATCH_KMEANS_PIXEL_THRESHOLD),
            "minibatch_batch_size": int(MINIBATCH_KMEANS_BATCH_SIZE),
            "minibatch_used": backend == "sklearn_minibatch_kmeans",
            "n_clusters": int(n_clusters),
            "normalize": bool(normalize),
            "normalization_used": bool(normalization_used),
            "random_state": int(random_state),
            "max_iter": int(max_iter),
            "inertia": inertia,
            "roi_pixel_count": int(roi_mask.sum()),
            "included_band_count": int(computational_spectra.shape[1]),
            "total_band_count": int(pixel_spectra.shape[1]),
            "excluded_band_count": int(pixel_spectra.shape[1] - computational_spectra.shape[1]),
            "wavelength_exclusion_metadata": dict(wavelength_exclusion_metadata or {}),
            **sam_parameters,
        },
    }


def compute_cluster_mean_spectra(cube_data, cluster_label_map, cluster_ids):
    label_map = np.asarray(cluster_label_map)
    cluster_ids = [int(cluster_id) for cluster_id in cluster_ids]
    means = np.full((len(cluster_ids), cube_data.shape[0]), np.nan, dtype=np.float64)
    valid_positions, inverse_labels = _cluster_inverse_indices(label_map, cluster_ids)
    if valid_positions.size == 0:
        return means
    flat_spectra = np.asarray(cube_data).reshape(cube_data.shape[0], -1).T
    selected_spectra = np.asarray(flat_spectra[valid_positions], dtype=np.float64)
    grouped_means, counts = _mean_spectra_from_labels(
        selected_spectra,
        inverse_labels,
        len(cluster_ids),
    )
    nonzero = counts > 0
    means[nonzero] = grouped_means[nonzero]
    return means


def _compute_mode_spectrum_for_cluster(cube_data, positions):
    if positions is None:
        return np.full(cube_data.shape[0], np.nan)
    return compute_mode_spectrum(cube_data[:, positions[0], positions[1]])


def compute_cluster_mode_spectra(cube_data, cluster_label_map, cluster_ids):
    label_map = np.asarray(cluster_label_map)
    cluster_ids = [int(cluster_id) for cluster_id in cluster_ids]
    positions_by_cluster = _cluster_pixel_indices(label_map, cluster_ids)
    worker_count = max(1, min(CLUSTER_MODE_MAX_WORKERS, len(cluster_ids)))
    if worker_count <= 1:
        modes = [
            _compute_mode_spectrum_for_cluster(cube_data, positions_by_cluster[cluster_id])
            for cluster_id in cluster_ids
        ]
        return np.asarray(modes, dtype=np.float64)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        modes = list(executor.map(
            lambda cluster_id: _compute_mode_spectrum_for_cluster(cube_data, positions_by_cluster[cluster_id]),
            cluster_ids,
        ))
    return np.asarray(modes, dtype=np.float64)


__all__ = [
    "cluster_roi_by_spectra",
    "compute_cluster_mean_spectra",
    "compute_cluster_mode_spectra",
]
