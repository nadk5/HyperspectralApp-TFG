"""Environment diagnostics for compute and acceleration planning."""

from __future__ import annotations

import importlib
import gc
import json
import os
import platform
import shutil
import subprocess
import sys
from typing import Any


def _safe_import_version(module_name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    version = getattr(module, "__version__", None)
    return {"available": True, "version": version}


def _detect_psutil() -> tuple[dict[str, Any], Any]:
    info = _safe_import_version("psutil")
    if not info.get("available"):
        return info, None
    module = importlib.import_module("psutil")
    return info, module


def _detect_torch_cuda() -> dict[str, Any]:
    info = _safe_import_version("torch")
    if not info.get("available"):
        return info
    torch = importlib.import_module("torch")
    result = dict(info)
    try:
        result["cuda_available"] = bool(torch.cuda.is_available())
        result["cuda_device_count"] = int(torch.cuda.device_count()) if result["cuda_available"] else 0
        result["cuda_runtime"] = getattr(torch.version, "cuda", None)
        if result["cuda_available"]:
            devices = []
            for index in range(result["cuda_device_count"]):
                props = torch.cuda.get_device_properties(index)
                devices.append(
                    {
                        "index": index,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
                        "multi_processor_count": int(getattr(props, "multi_processor_count", 0)),
                    }
                )
            result["devices"] = devices
    except Exception as exc:
        result["cuda_probe_error"] = str(exc)
    return result


def _detect_cupy_cuda() -> dict[str, Any]:
    info = _safe_import_version("cupy")
    if not info.get("available"):
        return info
    cupy = importlib.import_module("cupy")
    result = dict(info)
    try:
        device_count = int(cupy.cuda.runtime.getDeviceCount())
        result["cuda_device_count"] = device_count
        devices = []
        for index in range(device_count):
            props = cupy.cuda.runtime.getDeviceProperties(index)
            name = props["name"].decode("utf-8") if isinstance(props["name"], bytes) else str(props["name"])
            total_mem = cupy.cuda.Device(index).mem_info[1]
            devices.append(
                {
                    "index": index,
                    "name": name,
                    "total_memory_gb": round(total_mem / (1024 ** 3), 2),
                }
            )
        result["devices"] = devices
    except Exception as exc:
        result["cuda_probe_error"] = str(exc)
    return result


def _detect_nvidia_smi() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False}
    result = {"available": True, "path": exe}
    try:
        completed = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        result["gpus"] = lines
    except Exception as exc:
        result["error"] = str(exc)
    return result


def diagnose_compute_environment() -> dict[str, Any]:
    """Return a read-only snapshot of local compute capabilities."""

    psutil_info, psutil = _detect_psutil()
    data: dict[str, Any] = {
        "python": {
            "version": sys.version.replace("\n", " "),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "cpu": {
            "logical_cores": os.cpu_count(),
        },
        "libraries": {
            "numpy": _safe_import_version("numpy"),
            "scipy": _safe_import_version("scipy"),
            "sklearn": _safe_import_version("sklearn"),
            "numba": _safe_import_version("numba"),
            "dask": _safe_import_version("dask"),
            "torch": _safe_import_version("torch"),
            "cupy": _safe_import_version("cupy"),
            "pandas": _safe_import_version("pandas"),
        },
        "gpu": {
            "torch": _detect_torch_cuda(),
            "cupy": _detect_cupy_cuda(),
            "nvidia_smi": _detect_nvidia_smi(),
        },
    }

    if psutil is not None:
        vm = psutil.virtual_memory()
        proc = psutil.Process()
        data["cpu"]["physical_cores"] = psutil.cpu_count(logical=False)
        data["memory"] = {
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "available_gb": round(vm.available / (1024 ** 3), 2),
            "used_percent": float(vm.percent),
            "process_rss_gb": round(proc.memory_info().rss / (1024 ** 3), 3),
        }
    else:
        data["memory"] = {"error": psutil_info.get("error", "psutil not installed")}

    return data


def _safe_len(value: Any) -> int | None:
    try:
        return len(value)
    except Exception:
        return None


def _approx_object_bytes(value: Any, seen: set[int] | None = None) -> int:
    """Best-effort recursive size for runtime diagnostics.

    It deliberately knows about numpy/pandas when they are present, but it does
    not require them so the diagnostics module remains importable in lean
    Python environments.
    """

    if seen is None:
        seen = set()
    obj_id = id(value)
    if obj_id in seen:
        return 0
    seen.add(obj_id)

    nbytes = getattr(value, "nbytes", None)
    if isinstance(nbytes, int):
        return int(nbytes)

    size = sys.getsizeof(value, 0)
    memory_usage = getattr(value, "memory_usage", None)
    if callable(memory_usage):
        try:
            usage = memory_usage(deep=True)
            if hasattr(usage, "sum"):
                return int(size + usage.sum())
            return int(size + usage)
        except Exception:
            pass

    if isinstance(value, dict):
        return size + sum(_approx_object_bytes(k, seen) + _approx_object_bytes(v, seen) for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return size + sum(_approx_object_bytes(item, seen) for item in value)
    return int(size)


def diagnose_runtime_memory(app_state: Any | None = None, *, top_n: int = 20) -> dict[str, Any]:
    """Return a lightweight snapshot of live widgets, figures, and state payloads.

    Call this from the notebook/app kernel after repeated workflow operations:

    ``from tools.diagnostics import diagnose_runtime_memory``
    ``diagnose_runtime_memory(APP_STATE)``
    """

    gc.collect()
    result: dict[str, Any] = {
        "python": {"executable": sys.executable, "version": sys.version.replace("\n", " ")},
        "gc": {"tracked_objects": len(gc.get_objects())},
    }

    psutil_info, psutil = _detect_psutil()
    if psutil is not None:
        proc = psutil.Process()
        result["process"] = {
            "rss_mb": round(proc.memory_info().rss / (1024 ** 2), 2),
            "vms_mb": round(proc.memory_info().vms / (1024 ** 2), 2),
        }
    else:
        result["process"] = {"memory_error": psutil_info.get("error", "psutil not installed")}

    try:
        plt = importlib.import_module("matplotlib.pyplot")
        result["matplotlib"] = {
            "open_pyplot_figures": len(plt.get_fignums()),
            "figure_numbers": list(plt.get_fignums()),
        }
    except Exception as exc:
        result["matplotlib"] = {"error": str(exc)}

    object_counts = {
        "ipywidgets": 0,
        "matplotlib_figures": 0,
        "matplotlib_axes": 0,
        "numpy_arrays": 0,
        "pandas_dataframes": 0,
    }
    for obj in gc.get_objects():
        cls = obj.__class__
        module = getattr(cls, "__module__", "")
        name = getattr(cls, "__name__", "")
        if module.startswith("ipywidgets"):
            object_counts["ipywidgets"] += 1
        elif name == "Figure":
            object_counts["matplotlib_figures"] += 1
        elif name == "Axes":
            object_counts["matplotlib_axes"] += 1
        elif module == "numpy" and name == "ndarray":
            object_counts["numpy_arrays"] += 1
        elif module.startswith("pandas") and name == "DataFrame":
            object_counts["pandas_dataframes"] += 1
    result["object_counts"] = object_counts

    if app_state is not None:
        try:
            items = list(app_state.items())
        except Exception:
            items = []
        entries = []
        for key, value in items:
            entry = {
                "key": str(key),
                "type": type(value).__name__,
                "approx_mb": round(_approx_object_bytes(value) / (1024 ** 2), 3),
                "len": _safe_len(value),
                "shape": tuple(getattr(value, "shape", ())) or None,
            }
            entries.append(entry)
        entries.sort(key=lambda item: item["approx_mb"], reverse=True)
        result["app_state_top"] = entries[: max(1, int(top_n))]

    return result


if __name__ == "__main__":
    print(json.dumps(diagnose_compute_environment(), indent=2))
