"""Shared false-RGB cache helpers for controller workflows."""

from __future__ import annotations

from typing import Any
import math

import numpy as np

from visualization.false_color import make_false_color_from_cube


FALSE_RGB_PREVIEW_MAX_DIM = 1400


def _false_rgb_cache_key(cube_data, waves) -> tuple[Any, ...]:
    wave_count = len(waves) if waves is not None else 0
    wave_first = float(waves[0]) if wave_count else None
    wave_last = float(waves[-1]) if wave_count else None
    return (
        id(cube_data),
        tuple(getattr(cube_data, "shape", ())),
        str(getattr(cube_data, "dtype", "")),
        wave_count,
        wave_first,
        wave_last,
        850,
        750,
        650,
        2,
        98,
    )


def _preview_step_for_shape(image_shape, max_dim=FALSE_RGB_PREVIEW_MAX_DIM) -> int:
    if not image_shape:
        return 1
    largest_dim = max(int(image_shape[0]), int(image_shape[1]))
    if largest_dim <= int(max_dim):
        return 1
    return max(1, int(math.ceil(largest_dim / float(max_dim))))


def _build_rgb_preview(full_rgb, max_dim=FALSE_RGB_PREVIEW_MAX_DIM):
    full_rgb = np.asarray(full_rgb)
    step = _preview_step_for_shape(full_rgb.shape[:2], max_dim=max_dim)
    if step <= 1:
        return full_rgb, 1
    return full_rgb[::step, ::step, :], step


def get_or_build_false_rgb(state, cube_data, waves):
    cache = state.get("false_rgb_cache") or {}
    cache_key = _false_rgb_cache_key(cube_data, waves)
    if cache.get("key") == cache_key and cache.get("rgb") is not None:
        return cache["rgb"]
    false_rgb = make_false_color_from_cube(cube_data, waves)
    preview_rgb, preview_step = _build_rgb_preview(false_rgb)
    state["false_rgb_cache"] = {
        "key": cache_key,
        "rgb": false_rgb,
        "preview_rgb": preview_rgb,
        "preview_step": int(preview_step),
    }
    return false_rgb


def get_workspace_false_rgb(state, false_rgb):
    cache = state.get("false_rgb_cache") or {}
    if cache.get("rgb") is false_rgb and cache.get("preview_rgb") is not None:
        return cache["preview_rgb"], int(cache.get("preview_step", 1))

    preview_rgb, preview_step = _build_rgb_preview(false_rgb)
    state["false_rgb_cache"] = {
        **cache,
        "rgb": false_rgb,
        "preview_rgb": preview_rgb,
        "preview_step": int(preview_step),
    }
    return preview_rgb, int(preview_step)


def downsample_workspace_mask(mask, preview_step):
    if mask is None:
        return None
    preview_step = max(1, int(preview_step))
    mask_array = np.asarray(mask)
    if preview_step <= 1:
        return mask_array
    return mask_array[::preview_step, ::preview_step]
