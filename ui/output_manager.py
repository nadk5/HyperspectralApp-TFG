"""Shared output and workspace rendering helpers."""

from __future__ import annotations

import io

from IPython.display import Image as IPyImage, clear_output, display
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np

from ui.widget_lifecycle import close_transient_widgets, close_widget_tree, remember_transient_widgets


class OutputManager:
    def __init__(
        self,
        *,
        state,
        main_view_out,
        tool_output_out,
        workspace_header_out,
        mask_overlay_cmap,
        figure_size_provider,
    ):
        self.state = state
        self.main_view_out = main_view_out
        self.tool_output_out = tool_output_out
        self.workspace_header_out = workspace_header_out
        self.mask_overlay_cmap = mask_overlay_cmap
        self.figure_size_provider = figure_size_provider

    @staticmethod
    def _figure_png_data(fig) -> bytes:
        image_bytes = io.BytesIO()
        fig.savefig(image_bytes, format="png", dpi=160, bbox_inches="tight")
        image_bytes.seek(0)
        return image_bytes.getvalue()

    @classmethod
    def _display_figure_png(cls, fig, output_widget) -> None:
        image_data = cls._figure_png_data(fig)
        with output_widget:
            clear_output(wait=True)
            display(IPyImage(data=image_data))

    def disconnect_active_selector(self):
        selector = self.state.get("active_selector")
        if selector is not None:
            if isinstance(selector, dict):
                cleanup = selector.get("cleanup")
                if callable(cleanup):
                    try:
                        cleanup()
                    except Exception:
                        pass
                    self.state["active_selector"] = None
                    return
                fig = selector.get("fig")
                canvas = fig.canvas if fig is not None else None
                for cid_key in ("cid_press", "cid_release", "cid_move"):
                    cid = selector.get(cid_key)
                    if canvas is not None and cid is not None:
                        try:
                            canvas.mpl_disconnect(cid)
                        except Exception:
                            pass
                rect_selector = selector.get("selector") or selector.get("rectangle_selector")
                if rect_selector is not None:
                    try:
                        rect_selector.disconnect_events()
                    except Exception:
                        pass
                if fig is not None:
                    try:
                        plt.close(fig)
                    except Exception:
                        pass
            else:
                try:
                    selector.disconnect_events()
                except Exception:
                    pass
        self.state["active_selector"] = None

    def close_workspace_figure(self):
        renderer = self.state.get("workspace_renderer")
        fig = renderer.get("fig") if isinstance(renderer, dict) else self.state.get("workspace_fig")
        if fig is not None:
            try:
                plt.close(fig)
            except Exception:
                pass
        self.state["workspace_fig"] = None
        self.state["workspace_renderer"] = None

    def clear_tool_output(self):
        for output in self.state.get("tool_output_figs", []):
            try:
                if hasattr(output, "_hyperspectral_close"):
                    output._hyperspectral_close()
                elif hasattr(output, "canvas"):
                    plt.close(output)
            except Exception:
                pass
            if isinstance(output, widgets.Widget) and getattr(output, "_hyperspectral_disposable", False):
                close_widget_tree(output)
        self.state["tool_output_figs"] = []
        self.state["tool_output_owner"] = None
        self.state["tool_output_signature"] = None
        close_transient_widgets(self.tool_output_out)
        with self.tool_output_out:
            clear_output(wait=True)
        self.tool_output_out.layout.display = "none"

    def display_tool_figures(self, title, figures, owner=None, signature=None):
        if (
            signature is not None
            and self.state.get("tool_output_owner") == owner
            and self.state.get("tool_output_signature") == signature
            and self.state.get("tool_output_figs")
        ):
            return
        self.clear_tool_output()
        outputs = [fig for fig in figures if fig is not None]
        if not outputs:
            return
        self.state["tool_output_figs"] = outputs
        self.state["tool_output_owner"] = owner
        self.state["tool_output_signature"] = signature
        if owner in {"spectral_cleanup", "clustering"}:
            with self.main_view_out:
                clear_output(wait=True)
            self.main_view_out.layout.display = "none"
        self.tool_output_out.layout.display = ""
        with self.tool_output_out:
            clear_output(wait=True)
            header = None
            if owner not in {"spectral_cleanup", "clustering"}:
                header = widgets.HTML(
                    "<div style='font-weight:900;font-size:14px;color:#172f2a;"
                    "border-top:1px solid #dde7e4;padding-top:10px;margin-top:8px;'>"
                    f"{title}</div>"
                )
                display(header)
            for output in outputs:
                self._display_tool_output_item(output)
        remember_transient_widgets(self.tool_output_out, [item for item in [header] if item is not None])

    def _display_tool_output_item(self, output):
        if isinstance(output, widgets.Widget):
            refresh = getattr(output, "_hyperspectral_refresh", None)
            if callable(refresh):
                try:
                    refresh()
                except Exception:
                    pass
            display(output)
            return
        if hasattr(output, "_hyperspectral_export_figure") and callable(output._hyperspectral_export_figure):
            generated = None
            try:
                generated = output._hyperspectral_export_figure(full_view=False, show_background=False)
                output = generated
            except Exception:
                pass
        if hasattr(output, "savefig"):
            image_bytes = io.BytesIO()
            output.savefig(image_bytes, format="png", dpi=160, bbox_inches="tight")
            image_bytes.seek(0)
            display(IPyImage(data=image_bytes.getvalue()))
            try:
                plt.close(output)
            except Exception:
                pass
            return
        display(output)

    def clear_tool_output_for_tool(self, tool_id):
        owner = self.state.get("tool_output_owner")
        if tool_id in {"despiking", "clustering", "spectral_cleanup", "results"}:
            if owner is not None and owner != tool_id:
                self.clear_tool_output()
            return
        if owner is not None:
            self.clear_tool_output()

    def ensure_workspace_renderer(self, image, *, display_initial=True):
        renderer = self.state.get("workspace_renderer")
        image_shape = tuple(np.asarray(image).shape[:2])
        if renderer and renderer.get("image_shape") == image_shape:
            return renderer
        self.close_workspace_figure()
        with plt.ioff():
            fig, ax = plt.subplots(figsize=self.figure_size_provider(image_shape))
        image_artist = ax.imshow(image, interpolation="nearest")
        mask_artist = ax.imshow(
            np.full(image_shape, np.nan),
            cmap=self.mask_overlay_cmap,
            alpha=0.30,
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        ax.axis("off")
        renderer = {
            "fig": fig,
            "ax": ax,
            "image_artist": image_artist,
            "mask_artist": mask_artist,
            "outline_artist": None,
            "image_shape": image_shape,
        }
        self.state["workspace_renderer"] = renderer
        self.state["workspace_fig"] = fig
        if display_initial:
            self._display_figure_png(fig, self.main_view_out)
        return renderer

    def render_workspace_image(self, image, mask=None, title="Current dataset view", extra_figures=None):
        self.main_view_out.layout.display = ""
        renderer = self.ensure_workspace_renderer(image, display_initial=False)
        mask_data = (
            np.where(np.asarray(mask).astype(bool), 1.0, np.nan)
            if mask is not None else np.full(renderer["image_shape"], np.nan)
        )
        renderer["image_artist"].set_data(image)
        renderer["mask_artist"].set_cmap(self.mask_overlay_cmap)
        renderer["mask_artist"].set_alpha(0.30)
        renderer["mask_artist"].set_clim(0, 1)
        renderer["mask_artist"].set_data(mask_data)
        old_outline = renderer.get("outline_artist")
        if old_outline is not None:
            for collection in getattr(old_outline, "collections", []):
                try:
                    collection.remove()
                except Exception:
                    pass
        outline_source = np.nan_to_num(mask_data, nan=0.0)
        if np.asarray(outline_source).any():
            renderer["outline_artist"] = renderer["ax"].contour(
                outline_source,
                levels=[0.5],
                colors=["#1f7a3a"],
                linewidths=0.75,
                alpha=0.65,
            )
        else:
            renderer["outline_artist"] = None
        renderer["ax"].set_title(title)
        renderer["fig"].tight_layout()
        renderer["fig"].canvas.draw_idle()
        image_data = self._figure_png_data(renderer["fig"])
        extra_images = []
        for fig in extra_figures or []:
            if fig is None:
                continue
            try:
                extra_images.append(self._figure_png_data(fig))
            finally:
                try:
                    plt.close(fig)
                except Exception:
                    pass
        with self.main_view_out:
            clear_output(wait=True)
            display(IPyImage(data=image_data))
            for extra_image in extra_images:
                display(IPyImage(data=extra_image))

    def set_workspace_header(self, title="Image workspace", subtitle=None, badge="canvas"):
        subtitle = subtitle or "Main canvas for active dataset, mask overlay, clustering result, or editor."
        with self.workspace_header_out:
            clear_output(wait=True)
            display(widgets.HTML(
                "<div style='display:flex;align-items:center;justify-content:space-between;"
                "border-bottom:1px solid #dde7e4;padding-bottom:6px;margin-bottom:6px;'>"
                "<div>"
                f"<div style='font-weight:900;font-size:16px;color:#172f2a;'>{title}</div>"
                f"<div style='font-size:12px;color:#60736e;'>{subtitle}</div>"
                "</div>"
                "<div style='font-size:11px;color:#607d8b;border:1px solid #d8e3e6;border-radius:999px;"
                f"padding:3px 8px;background:#f8fbfa;'>{badge}</div>"
                "</div>"
            ))
