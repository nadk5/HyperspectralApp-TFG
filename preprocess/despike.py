"""Pure spike detection and despiking computation."""

import os
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context, shared_memory

import numpy as np
import pandas as pd


_SHARED_DESPIKE_CUBE = None
_SHARED_DETECTION_SPECTRA = None
DETECTION_CHUNK_PIXEL_THRESHOLD = 200_000
DETECTION_CHUNK_SIZE = 50_000
DETECTION_MAX_WORKERS = 32
SPIKE_OUTLIER_COLUMNS = [
    "pixel_idx",
    "row",
    "col",
    "worst_band_index",
    "worst_wavelength_nm",
    "pixel_value_DN",
    "left_band_value_DN",
    "right_band_value_DN",
    "neighbor_mean_DN",
    "spike_amplitude_DN",
    "max_spike_score",
]


def extract_masked_spectra(cube_data, mask):
    rows, cols = np.where(mask)
    if len(rows) == 0 or len(cols) == 0:
        raise ValueError("The analysis mask contains no selected pixels.")
    spectra = cube_data[:, rows, cols]
    return spectra, rows, cols


def compute_envelope(spectra):
    if spectra.size == 0 or spectra.shape[1] == 0:
        raise ValueError("No spectra are available for the current mask.")
    min_spectrum = spectra.min(axis=1)
    max_spectrum = spectra.max(axis=1)
    mean_spectrum = spectra.mean(axis=1)
    std_spectrum = spectra.std(axis=1)
    return min_spectrum, max_spectrum, mean_spectrum, std_spectrum


def _empty_spike_outlier_frame():
    return pd.DataFrame(columns=SPIKE_OUTLIER_COLUMNS)


def _compute_local_spike(facade_spectra):
    return (
        facade_spectra[1:-1, :]
        - 0.5 * (facade_spectra[:-2, :] + facade_spectra[2:, :])
    )


def _compute_spike_baseline(facade_spectra):
    local_spike = _compute_local_spike(facade_spectra)
    band_median = np.median(local_spike, axis=1, keepdims=True)
    band_mad = np.median(np.abs(local_spike - band_median), axis=1, keepdims=True)
    return band_median, band_mad


def detect_spike_outliers(
    facade_spectra,
    rows,
    cols,
    waves,
    threshold=10.0,
    eps=1e-9,
    band_median=None,
    band_mad=None,
    pixel_indices=None,
):
    local_spike = _compute_local_spike(facade_spectra)

    if band_median is None or band_mad is None:
        band_median = np.median(local_spike, axis=1, keepdims=True)
        band_mad = np.median(np.abs(local_spike - band_median), axis=1, keepdims=True)
    else:
        band_median = np.asarray(band_median)
        band_mad = np.asarray(band_mad)

    robust_z = np.abs(local_spike - band_median) / (1.4826 * band_mad + eps)

    max_spike_score = robust_z.max(axis=0)
    worst_band_inner = robust_z.argmax(axis=0)
    worst_band = worst_band_inner + 1

    spike_idx = np.where(max_spike_score > threshold)[0]
    if spike_idx.size == 0:
        return _empty_spike_outlier_frame(), robust_z

    spike_bands = worst_band[spike_idx].astype(int, copy=False)
    pixel_values = facade_spectra[spike_bands, spike_idx].astype(np.float64, copy=False)
    left_values = facade_spectra[spike_bands - 1, spike_idx].astype(np.float64, copy=False)
    right_values = facade_spectra[spike_bands + 1, spike_idx].astype(np.float64, copy=False)
    neighbor_mean = 0.5 * (left_values + right_values)

    if pixel_indices is None:
        pixel_idx_values = spike_idx.astype(int, copy=False)
    else:
        pixel_idx_values = np.asarray(pixel_indices)[spike_idx].astype(int, copy=False)

    df = pd.DataFrame({
        "pixel_idx": pixel_idx_values,
        "row": np.asarray(rows)[spike_idx].astype(int, copy=False),
        "col": np.asarray(cols)[spike_idx].astype(int, copy=False),
        "worst_band_index": spike_bands,
        "worst_wavelength_nm": np.asarray(waves)[spike_bands].astype(np.float64, copy=False),
        "pixel_value_DN": pixel_values,
        "left_band_value_DN": left_values,
        "right_band_value_DN": right_values,
        "neighbor_mean_DN": neighbor_mean,
        "spike_amplitude_DN": pixel_values - neighbor_mean,
        "max_spike_score": max_spike_score[spike_idx].astype(np.float64, copy=False),
    })
    if len(df) > 0:
        df = df.sort_values(["row", "col"]).reset_index(drop=True)
    return df, robust_z


def bic_from_residuals(y_true, y_pred, k, eps=1e-12):
    residuals = y_true - y_pred
    n = len(y_true)
    if n <= k:
        return np.inf
    rss = np.sum(residuals ** 2)
    sigma2 = max(rss / n, eps)
    log_likelihood = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1.0)
    return -2.0 * log_likelihood + k * np.log(n)


def manchev_reconstruct_band(spectrum, spike_band, max_degree=5, half_window=5):
    n_bands = len(spectrum)
    left = max(0, spike_band - half_window)
    right = min(n_bands, spike_band + half_window + 1)
    all_idx = np.arange(left, right)
    fit_idx = all_idx[all_idx != spike_band]
    if len(fit_idx) < 4:
        return spectrum[spike_band], None, None
    x = fit_idx.astype(float)
    y = spectrum[fit_idx].astype(float)
    best_bic = np.inf
    best_degree = None
    best_coeffs = None
    max_allowed_degree = min(max_degree, len(x) - 2)
    for degree in range(1, max_allowed_degree + 1):
        try:
            coeffs = np.polyfit(x, y, degree)
            y_fit = np.polyval(coeffs, x)
            k = degree + 1
            bic = bic_from_residuals(y, y_fit, k)
            if bic < best_bic:
                best_bic = bic
                best_degree = degree
                best_coeffs = coeffs
        except np.linalg.LinAlgError:
            continue
    if best_coeffs is None:
        return spectrum[spike_band], None, None
    reconstructed_value = float(np.polyval(best_coeffs, spike_band))
    return reconstructed_value, best_degree, best_bic


def _spike_groups_from_dataframe(spike_df):
    grouped = {}
    for rec in spike_df.itertuples(index=False):
        key = (int(rec.row), int(rec.col))
        grouped.setdefault(key, []).append((
            int(rec.worst_band_index),
            float(rec.worst_wavelength_nm),
        ))
    return [
        (row, col, records)
        for (row, col), records in grouped.items()
    ]


def _correct_spike_group(cube_data, row, col, records, max_degree=5, half_window=5):
    spectrum = np.asarray(cube_data[:, row, col], dtype=np.float64).copy()
    correction_records = []
    for band_index, wavelength_nm in records:
        band_index = int(band_index)
        original_value = float(spectrum[band_index])
        new_value, degree, bic = manchev_reconstruct_band(
            spectrum,
            spike_band=band_index,
            max_degree=max_degree,
            half_window=half_window,
        )
        if degree is None:
            corrected_value = original_value
            corrected = False
        else:
            corrected_value = float(new_value)
            spectrum[band_index] = corrected_value
            corrected = True
        correction_records.append({
            "row": int(row),
            "col": int(col),
            "band_index": band_index,
            "wavelength_nm": float(wavelength_nm),
            "original_value_DN": original_value,
            "corrected_value_DN": corrected_value,
            "delta_DN": corrected_value - original_value,
            "poly_degree": degree,
            "bic": bic,
            "corrected": corrected,
        })
    return int(row), int(col), spectrum, correction_records


def _resolve_despike_worker_count(task_count, max_workers=None):
    if task_count <= 1:
        return 1
    if max_workers is None:
        max_workers = min(os.cpu_count() or 1, 32)
    return max(1, min(int(max_workers), int(task_count)))


def _resolve_detection_worker_count(task_count, max_workers=None):
    if task_count <= 1:
        return 1
    if max_workers is None:
        max_workers = min(os.cpu_count() or 1, DETECTION_MAX_WORKERS)
    return max(1, min(int(max_workers), int(task_count)))


def _resolve_despike_chunk_size(task_count, worker_count):
    if task_count <= 0:
        return 1
    return max(16, int(np.ceil(task_count / max(worker_count * 4, 1))))


def _iter_group_chunks(spike_groups, chunk_size):
    for start in range(0, len(spike_groups), int(chunk_size)):
        yield spike_groups[start:start + int(chunk_size)]


def _iter_pixel_chunks(rows, cols, chunk_size):
    total = len(rows)
    for start in range(0, total, int(chunk_size)):
        end = min(start + int(chunk_size), total)
        yield rows[start:end], cols[start:end]


def _iter_balanced_row_pixel_slices(rows, max_chunks):
    rows = np.asarray(rows)
    total = int(len(rows))
    if total == 0:
        return
    unique_rows, starts, counts = np.unique(rows, return_index=True, return_counts=True)
    group_count = max(1, min(int(max_chunks), len(unique_rows), total))
    target = int(np.ceil(total / group_count))
    current_start = int(starts[0])
    current_count = 0
    groups_left = group_count
    for idx, row_count in enumerate(counts):
        row_start = int(starts[idx])
        row_count = int(row_count)
        if current_count > 0 and current_count + row_count > target and groups_left > 1:
            yield current_start, row_start
            current_start = row_start
            current_count = 0
            groups_left -= 1
            remaining = total - current_start
            target = int(np.ceil(remaining / groups_left))
        current_count += row_count
    if current_start < total:
        yield current_start, total


def _init_shared_despike_cube(shm_name, shape, dtype_str):
    global _SHARED_DESPIKE_CUBE
    shm = shared_memory.SharedMemory(name=shm_name)
    _SHARED_DESPIKE_CUBE = {
        "shm": shm,
        "array": np.ndarray(tuple(shape), dtype=np.dtype(dtype_str), buffer=shm.buf),
    }


def _init_shared_detection_spectra(shm_name, shape, dtype_str):
    global _SHARED_DETECTION_SPECTRA
    shm = shared_memory.SharedMemory(name=shm_name)
    _SHARED_DETECTION_SPECTRA = {
        "shm": shm,
        "array": np.ndarray(tuple(shape), dtype=np.dtype(dtype_str), buffer=shm.buf),
    }


def _correct_spike_group_chunk_from_shared(group_chunk, max_degree=5, half_window=5):
    if _SHARED_DESPIKE_CUBE is None:
        raise RuntimeError("Shared despike cube is not initialized in worker process.")
    cube_data = _SHARED_DESPIKE_CUBE["array"]
    return [
        _correct_spike_group(
            cube_data,
            row,
            col,
            records,
            max_degree=max_degree,
            half_window=half_window,
        )
        for row, col, records in group_chunk
    ]


def _detect_spike_chunk_from_shared(
    start,
    end,
    row_chunk,
    col_chunk,
    waves,
    band_median,
    band_mad,
    threshold=10.0,
    eps=1e-9,
):
    if _SHARED_DETECTION_SPECTRA is None:
        raise RuntimeError("Shared detection spectra are not initialized in worker process.")
    facade_spectra = _SHARED_DETECTION_SPECTRA["array"][:, int(start):int(end)]
    pixel_indices = np.arange(int(start), int(end), dtype=np.int64)
    spike_df, robust_z = detect_spike_outliers(
        facade_spectra=facade_spectra,
        rows=row_chunk,
        cols=col_chunk,
        waves=waves,
        threshold=threshold,
        eps=eps,
        band_median=band_median,
        band_mad=band_mad,
        pixel_indices=pixel_indices,
    )
    return int(start), spike_df, robust_z


def _cleanup_shared_worker_state():
    global _SHARED_DESPIKE_CUBE, _SHARED_DETECTION_SPECTRA
    if _SHARED_DESPIKE_CUBE is None:
        pass
    else:
        try:
            _SHARED_DESPIKE_CUBE["shm"].close()
        finally:
            _SHARED_DESPIKE_CUBE = None
    if _SHARED_DETECTION_SPECTRA is not None:
        try:
            _SHARED_DETECTION_SPECTRA["shm"].close()
        finally:
            _SHARED_DETECTION_SPECTRA = None


def _detect_spikes_on_chunks(
    cube_data,
    rows,
    cols,
    waves,
    threshold=10.0,
    eps=1e-9,
    parallel=True,
    max_workers=None,
):
    facade_spectra = cube_data[:, rows, cols]
    band_median, band_mad = _compute_spike_baseline(facade_spectra)
    max_chunks = _resolve_detection_worker_count(len(np.unique(rows)), max_workers=max_workers)
    slices = list(_iter_balanced_row_pixel_slices(rows, max_chunks))
    worker_count = _resolve_detection_worker_count(len(slices), max_workers=max_workers)
    robust_parts = []
    spike_frames = []

    if parallel and worker_count > 1:
        shared_spectra = np.ascontiguousarray(facade_spectra)
        shm = None
        try:
            shm = shared_memory.SharedMemory(create=True, size=shared_spectra.nbytes)
            shared_view = np.ndarray(shared_spectra.shape, dtype=shared_spectra.dtype, buffer=shm.buf)
            shared_view[...] = shared_spectra
            ctx = get_context("spawn")
            starts = [start for start, _ in slices]
            ends = [end for _, end in slices]
            row_chunks = [np.asarray(rows[start:end], dtype=np.int64) for start, end in slices]
            col_chunks = [np.asarray(cols[start:end], dtype=np.int64) for start, end in slices]
            with ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=ctx,
                initializer=_init_shared_detection_spectra,
                initargs=(shm.name, shared_spectra.shape, shared_spectra.dtype.str),
            ) as executor:
                chunk_results = []
                for start, spike_chunk_df, robust_chunk in executor.map(
                    _detect_spike_chunk_from_shared,
                    starts,
                    ends,
                    row_chunks,
                    col_chunks,
                    [waves] * len(row_chunks),
                    [band_median] * len(row_chunks),
                    [band_mad] * len(row_chunks),
                    [threshold] * len(row_chunks),
                    [eps] * len(row_chunks),
                ):
                    chunk_results.append((start, spike_chunk_df, robust_chunk))
                for _, spike_chunk_df, robust_chunk in sorted(chunk_results, key=lambda item: item[0]):
                    robust_parts.append(np.asarray(robust_chunk))
                    if spike_chunk_df is not None and len(spike_chunk_df) > 0:
                        spike_frames.append(spike_chunk_df)
        except Exception as exc:
            warnings.warn(
                f"Parallel spike detection failed; falling back to serial detection ({type(exc).__name__}: {exc}).",
                RuntimeWarning,
                stacklevel=2,
            )
            spike_df, robust_z = detect_spike_outliers(
                facade_spectra=facade_spectra,
                rows=rows,
                cols=cols,
                waves=waves,
                threshold=threshold,
                eps=eps,
                band_median=band_median,
                band_mad=band_mad,
            )
            return facade_spectra, spike_df, robust_z
        finally:
            if shm is not None:
                shm.close()
                shm.unlink()
    else:
        for start, end in slices:
            row_chunk = np.asarray(rows[start:end], dtype=np.int64)
            col_chunk = np.asarray(cols[start:end], dtype=np.int64)
            facade_chunk = facade_spectra[:, start:end]
            spike_chunk_df, robust_chunk = detect_spike_outliers(
                facade_spectra=facade_chunk,
                rows=row_chunk,
                cols=col_chunk,
                waves=waves,
                threshold=threshold,
                eps=eps,
                band_median=band_median,
                band_mad=band_mad,
                pixel_indices=np.arange(start, end, dtype=np.int64),
            )
            robust_parts.append(np.asarray(robust_chunk))
            if spike_chunk_df is not None and len(spike_chunk_df) > 0:
                spike_frames.append(spike_chunk_df)

    robust_z = np.concatenate(robust_parts, axis=1) if robust_parts else np.empty((cube_data.shape[0] - 2, 0), dtype=np.float64)
    spike_df = (
        pd.concat(spike_frames, ignore_index=True).sort_values(["row", "col"]).reset_index(drop=True)
        if spike_frames
        else _empty_spike_outlier_frame()
    )
    return facade_spectra, spike_df, robust_z


def apply_manchev_correction_to_detected_spikes(
    cube_data,
    spike_df,
    max_degree=5,
    half_window=5,
    parallel=True,
    max_workers=None,
    backend="process",
):
    corrected_cube = cube_data.copy()
    if spike_df is None or len(spike_df) == 0:
        return corrected_cube, pd.DataFrame(columns=[
            "row",
            "col",
            "band_index",
            "wavelength_nm",
            "original_value_DN",
            "corrected_value_DN",
            "delta_DN",
            "poly_degree",
            "bic",
            "corrected",
        ])

    spike_groups = _spike_groups_from_dataframe(spike_df)
    worker_count = _resolve_despike_worker_count(len(spike_groups), max_workers=max_workers)

    if parallel and worker_count > 1 and backend == "process":
        shared_cube = np.ascontiguousarray(cube_data)
        shm = shared_memory.SharedMemory(create=True, size=shared_cube.nbytes)
        shared_cube_view = np.ndarray(shared_cube.shape, dtype=shared_cube.dtype, buffer=shm.buf)
        shared_cube_view[...] = shared_cube
        chunk_size = _resolve_despike_chunk_size(len(spike_groups), worker_count)
        group_chunks = list(_iter_group_chunks(spike_groups, chunk_size))
        ctx = get_context("spawn")
        try:
            with ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=ctx,
                initializer=_init_shared_despike_cube,
                initargs=(shm.name, shared_cube.shape, shared_cube.dtype.str),
            ) as executor:
                results = []
                for chunk_result in executor.map(
                    _correct_spike_group_chunk_from_shared,
                    group_chunks,
                    [max_degree] * len(group_chunks),
                    [half_window] * len(group_chunks),
                ):
                    results.extend(chunk_result)
        finally:
            shm.close()
            shm.unlink()
    elif parallel and worker_count > 1:
        # Thread fallback keeps the cube in one process without extra shared-memory setup.
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            results = list(executor.map(
                _correct_spike_group_chunk_from_shared_local,
                _iter_group_chunks(spike_groups, _resolve_despike_chunk_size(len(spike_groups), worker_count)),
                [cube_data] * int(np.ceil(len(spike_groups) / _resolve_despike_chunk_size(len(spike_groups), worker_count))),
                [max_degree] * int(np.ceil(len(spike_groups) / _resolve_despike_chunk_size(len(spike_groups), worker_count))),
                [half_window] * int(np.ceil(len(spike_groups) / _resolve_despike_chunk_size(len(spike_groups), worker_count))),
            ))
        results = [item for chunk in results for item in chunk]
    else:
        results = [
            _correct_spike_group(
                cube_data,
                row,
                col,
                records,
                max_degree=max_degree,
                half_window=half_window,
            )
            for row, col, records in spike_groups
        ]

    correction_records = []
    for row, col, spectrum, records in results:
        corrected_cube[:, row, col] = spectrum
        correction_records.extend(records)

    correction_df = pd.DataFrame(correction_records)
    if len(correction_df) > 0:
        correction_df = correction_df.sort_values(["row", "col", "band_index"]).reset_index(drop=True)
    return corrected_cube, correction_df


def apply_correction_table_to_cube(cube_data, correction_df, *, corrected_only=False):
    corrected_cube = np.asarray(cube_data).copy()
    if correction_df is None or len(correction_df) == 0:
        return corrected_cube

    required_columns = {"row", "col", "band_index", "corrected_value_DN"}
    missing_columns = required_columns.difference(correction_df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Correction table is missing required columns: {missing}")

    correction_table = correction_df
    if corrected_only and "corrected" in correction_table.columns:
        correction_table = correction_table[correction_table["corrected"].astype(bool)]
    if len(correction_table) == 0:
        return corrected_cube

    corrected_cube[
        correction_table["band_index"].to_numpy(dtype=int, copy=False),
        correction_table["row"].to_numpy(dtype=int, copy=False),
        correction_table["col"].to_numpy(dtype=int, copy=False),
    ] = correction_table["corrected_value_DN"].to_numpy(dtype=np.float64, copy=False)
    return corrected_cube


def _correct_spike_group_chunk_from_shared_local(group_chunk, cube_data, max_degree=5, half_window=5):
    return [
        _correct_spike_group(
            cube_data,
            row,
            col,
            records,
            max_degree=max_degree,
            half_window=half_window,
        )
        for row, col, records in group_chunk
    ]


def run_despike_workflow(
    cube_data,
    waves,
    analysis_mask,
    threshold=10.0,
    max_degree=5,
    half_window=5,
    parallel=True,
    max_workers=None,
    backend="process",
    detection_parallel=True,
    detection_max_workers=None,
):
    analysis_mask = np.asarray(analysis_mask).astype(bool)
    rows, cols = np.where(analysis_mask)
    if len(rows) == 0 or len(cols) == 0:
        raise ValueError("The analysis mask contains no selected pixels.")
    if len(rows) >= DETECTION_CHUNK_PIXEL_THRESHOLD:
        facade_spectra, spike_outlier_df, robust_z = _detect_spikes_on_chunks(
            cube_data=cube_data,
            rows=rows,
            cols=cols,
            waves=waves,
            threshold=threshold,
            parallel=detection_parallel,
            max_workers=detection_max_workers,
        )
    else:
        facade_spectra = cube_data[:, rows, cols]
        spike_outlier_df, robust_z = detect_spike_outliers(
            facade_spectra=facade_spectra,
            rows=rows,
            cols=cols,
            waves=waves,
            threshold=threshold,
        )
    cube_corrected, correction_df = apply_manchev_correction_to_detected_spikes(
        cube_data=cube_data,
        spike_df=spike_outlier_df,
        max_degree=max_degree,
        half_window=half_window,
        parallel=parallel,
        max_workers=max_workers,
        backend=backend,
    )
    facade_spectra_corrected, _, _ = extract_masked_spectra(cube_corrected, analysis_mask)
    return {
        "analysis_mask": analysis_mask,
        "facade_spectra": facade_spectra,
        "rows": rows,
        "cols": cols,
        "spike_outlier_df": spike_outlier_df,
        "robust_z": robust_z,
        "cube_corrected": cube_corrected,
        "correction_df": correction_df,
        "facade_spectra_corrected": facade_spectra_corrected,
    }


def detect_spikes_on_mask(cube_data, waves, analysis_mask, threshold=20.0, *, parallel=True, max_workers=None):
    analysis_mask = np.asarray(analysis_mask).astype(bool)
    rows, cols = np.where(analysis_mask)
    if len(rows) == 0 or len(cols) == 0:
        raise ValueError("The analysis mask contains no selected pixels.")
    if len(rows) >= DETECTION_CHUNK_PIXEL_THRESHOLD:
        facade_spectra, spike_outlier_df, robust_z = _detect_spikes_on_chunks(
            cube_data=cube_data,
            rows=rows,
            cols=cols,
            waves=waves,
            threshold=threshold,
            parallel=parallel,
            max_workers=max_workers,
        )
    else:
        facade_spectra = cube_data[:, rows, cols]
        spike_outlier_df, robust_z = detect_spike_outliers(
            facade_spectra=facade_spectra,
            rows=rows,
            cols=cols,
            waves=waves,
            threshold=threshold,
        )
    return {
        "analysis_mask": analysis_mask,
        "facade_spectra": facade_spectra,
        "rows": rows,
        "cols": cols,
        "spike_outlier_df": spike_outlier_df,
        "robust_z": robust_z,
    }


def summarize_spikes(spike_df):
    if spike_df is None or len(spike_df) == 0:
        return {
            "n_spikes": 0,
            "strongest_score": None,
            "median_score": None,
            "mean_score": None,
        }
    scores = spike_df["max_spike_score"].astype(float).to_numpy()
    return {
        "n_spikes": int(len(spike_df)),
        "strongest_score": float(np.max(scores)),
        "median_score": float(np.median(scores)),
        "mean_score": float(np.mean(scores)),
    }
