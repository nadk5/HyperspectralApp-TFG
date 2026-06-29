"""Lifecycle helpers for transient ipywidgets displays."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import ipywidgets as widgets


TRANSIENT_WIDGETS_ATTR = "_hyperspectral_transient_widgets"


def _iter_children(widget: widgets.Widget) -> Iterable[widgets.Widget]:
    children = getattr(widget, "children", ())
    if children is None:
        return ()
    return tuple(child for child in children if isinstance(child, widgets.Widget))


def close_widget_tree(widget: Any, *, _seen: set[int] | None = None) -> None:
    """Close a widget and any child widgets without touching containing Outputs."""

    if not isinstance(widget, widgets.Widget):
        return
    if _seen is None:
        _seen = set()
    widget_id = id(widget)
    if widget_id in _seen:
        return
    _seen.add(widget_id)

    for child in _iter_children(widget):
        close_widget_tree(child, _seen=_seen)
    try:
        widget.close()
    except Exception:
        pass


def close_widgets(widgets_to_close: Iterable[Any] | None) -> None:
    seen: set[int] = set()
    for widget in widgets_to_close or ():
        close_widget_tree(widget, _seen=seen)


def close_transient_widgets(output_widget: Any) -> None:
    widgets_to_close = getattr(output_widget, TRANSIENT_WIDGETS_ATTR, None)
    close_widgets(widgets_to_close)
    try:
        setattr(output_widget, TRANSIENT_WIDGETS_ATTR, [])
    except Exception:
        pass


def remember_transient_widgets(output_widget: Any, widgets_to_close: Iterable[Any]) -> None:
    try:
        setattr(output_widget, TRANSIENT_WIDGETS_ATTR, list(widgets_to_close or ()))
    except Exception:
        pass


__all__ = [
    "close_transient_widgets",
    "close_widget_tree",
    "close_widgets",
    "remember_transient_widgets",
]
