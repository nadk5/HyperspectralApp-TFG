"""Report file/folder interaction helpers."""

from __future__ import annotations

import os


def try_open_folder(path):
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    if folder == "":
        return False, path
    try:
        if hasattr(os, "startfile"):
            os.startfile(folder)
            return True, folder
    except Exception:
        pass
    return False, folder
