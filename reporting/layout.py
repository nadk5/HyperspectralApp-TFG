"""Matplotlib PDF layout primitives for reports."""

from __future__ import annotations

import io
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle


PAGE_WIDTH = 8.27
PAGE_HEIGHT = 11.69
PAGE_MARGIN_X = 0.065
PAGE_MARGIN_Y = 0.055
HEADER_COLOR = "#163a35"
ACCENT_COLOR = "#2f7d6a"
ACCENT_LIGHT = "#eef5f3"
TEXT_COLOR = "#1d2926"
TEXT_MUTED = "#61736d"
BORDER_COLOR = "#d7e3e0"
ROW_ALT = "#f7fbfa"
CAPTION_BG = "#f4f8f7"
BLOCK_MARGIN = 0.020
TEXT_LINE_HEIGHT = 0.018
TABLE_LINE_HEIGHT = 0.016
PT = 1.0 / (PAGE_HEIGHT * 72.0)
TEXT_BLOCK_PADDING = 8.0 * PT
HEADER_BOTTOM_GAP = 18.0 * PT
FIGURE_TOP_GAP = 18.0 * PT
FIGURE_BOTTOM_GAP = 22.0 * PT
CAPTION_GAP = 7.0 * PT


def wrap_text(text, width):
    value = "" if text is None else str(text)
    lines = []
    for raw_line in value.splitlines() or [""]:
        wrapped = textwrap.wrap(raw_line, width=width, break_long_words=False, replace_whitespace=False)
        lines.extend(wrapped or [""])
    return lines or [""]


def format_metric_value(value):
    if value is None:
        return "n/a"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "n/a"
        if abs(float(value)) >= 1000:
            return f"{float(value):,.1f}"
        if abs(float(value)) >= 10:
            return f"{float(value):.2f}"
        return f"{float(value):.3f}"
    return str(value)


def new_page():
    fig = plt.figure(figsize=(PAGE_WIDTH, PAGE_HEIGHT), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="none", transform=ax.transAxes))
    return fig, ax


def panel(ax, x, y, w, h, title=None, facecolor="white"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=BORDER_COLOR,
        linewidth=0.9,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)
    if title:
        ax.text(
            x + 0.02,
            y + h - 0.03,
            title,
            ha="left",
            va="top",
            fontsize=11.3,
            fontweight="bold",
            color=HEADER_COLOR,
            transform=ax.transAxes,
        )
    return patch


def normalize_table_data(table):
    if table is None:
        return pd.DataFrame()
    if hasattr(table, "copy") and hasattr(table, "columns"):
        return table.copy()
    return pd.DataFrame(table)


def prepare_table(df, columns=None, rename=None, max_rows=10):
    table = normalize_table_data(df)
    if table.empty:
        return table
    if columns:
        existing = [column for column in columns if column in table.columns]
        table = table[existing]
    if rename:
        table = table.rename(columns=rename)
    table = table.head(max_rows).copy()
    for column in table.columns:
        table[column] = table[column].map(format_metric_value)
    return table


def figure_to_image(figure):
    if figure is None or not hasattr(figure, "savefig"):
        return None
    buffer = io.BytesIO()
    try:
        figure.tight_layout()
    except Exception:
        pass
    figure.savefig(
        buffer,
        format="png",
        dpi=360,
        bbox_inches="tight",
        pad_inches=0.35,
        facecolor="white",
    )
    buffer.seek(0)
    return plt.imread(buffer)


class PdfFlowLayout:
    """Small top-to-bottom report layout helper for Matplotlib PDF pages."""

    def __init__(self, pdf, *, title=None, subtitle=None, debug=False):
        self.pdf = pdf
        self.debug = bool(debug)
        self.fig = None
        self.ax = None
        self.page_title = title
        self.page_subtitle = subtitle
        self.cursor = 1.0 - PAGE_MARGIN_Y
        self.content_x = PAGE_MARGIN_X
        self.content_w = 1.0 - 2.0 * PAGE_MARGIN_X
        self.bottom = PAGE_MARGIN_Y
        self.new_page(title=title, subtitle=subtitle)

    def new_page(self, *, title=None, subtitle=None):
        if self.fig is not None:
            self.save_page()
        self.fig, self.ax = new_page()
        self.page_title = title
        self.page_subtitle = subtitle
        self.cursor = 1.0 - PAGE_MARGIN_Y
        if title or subtitle:
            self.add_page_header(title=title, subtitle=subtitle)

    def save_page(self):
        if self.fig is None:
            return
        self.pdf.savefig(self.fig)
        plt.close(self.fig)
        self.fig = None
        self.ax = None

    def ensure_space(self, required_h):
        if self.cursor - float(required_h) < self.bottom:
            self.new_page(title=self.page_title, subtitle=self.page_subtitle)

    def _chars_for_width(self, width, fontsize):
        page_points = PAGE_WIDTH * 72.0
        text_points = max(width * page_points, 1.0)
        return max(8, int(text_points / max(float(fontsize) * 0.50, 1.0)))

    def wrap_text_to_width(self, text, width, fontsize):
        return wrap_text(text, self._chars_for_width(width, fontsize))

    def _debug_box(self, x, y, w, h):
        if not self.debug:
            return
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor="#d8892b",
                                    linewidth=0.6, linestyle="--", transform=self.ax.transAxes))

    def add_page_header(self, *, title=None, subtitle=None):
        title_lines = self.wrap_text_to_width(title or "", self.content_w, 17.2) if title else []
        subtitle_lines = self.wrap_text_to_width(subtitle or "", self.content_w, 9.6) if subtitle else []
        height = (
            TEXT_BLOCK_PADDING
            + 0.038 * len(title_lines)
            + (0.020 * len(subtitle_lines) if subtitle_lines else 0.0)
            + TEXT_BLOCK_PADDING
        )
        x = self.content_x
        w = self.content_w
        y = self.cursor - height
        self._debug_box(x, y, w, height)
        current_y = self.cursor - TEXT_BLOCK_PADDING
        for line in title_lines:
            self.ax.text(x, current_y, line, ha="left", va="top", fontsize=17.2,
                         fontweight="bold", color=HEADER_COLOR, transform=self.ax.transAxes)
            current_y -= 0.038
        if subtitle_lines:
            current_y -= 0.004
            for line in subtitle_lines:
                self.ax.text(x, current_y, line, ha="left", va="top", fontsize=9.6,
                             color=TEXT_MUTED, transform=self.ax.transAxes)
                current_y -= 0.020
        self.cursor = y - HEADER_BOTTOM_GAP

    def measure_text_block_height(self, *, title=None, subtitle=None, paragraphs=None, caption=None):
        height = 2.0 * TEXT_BLOCK_PADDING
        if title:
            height += 0.030 * max(1, len(self.wrap_text_to_width(title, self.content_w - 0.04, 12.2)))
        if subtitle:
            height += 0.023 * max(1, len(self.wrap_text_to_width(subtitle, self.content_w - 0.04, 10.1)))
        for paragraph in paragraphs or []:
            lines = self.wrap_text_to_width(paragraph, self.content_w - 0.04, 9.2)
            height += TEXT_LINE_HEIGHT * max(1, len(lines)) + 0.010
        if caption:
            lines = self.wrap_text_to_width(caption, self.content_w - 0.04, 8.8)
            height += 0.016 * max(1, len(lines)) + 0.006
        return min(max(height, 0.060), 0.86)

    def add_text_block(self, *, title=None, subtitle=None, paragraphs=None, caption=None,
                       facecolor="white", margin_after=BLOCK_MARGIN):
        height = self.measure_text_block_height(
            title=title,
            subtitle=subtitle,
            paragraphs=paragraphs,
            caption=caption,
        )
        self.ensure_space(height + margin_after)
        x = self.content_x
        w = self.content_w
        y = self.cursor - height
        panel(self.ax, x, y, w, height, facecolor=facecolor)
        self._debug_box(x, y, w, height)
        tx = x + 0.020
        tw = w - 0.040
        current_y = y + height - TEXT_BLOCK_PADDING
        if title:
            for line in self.wrap_text_to_width(title, tw, 12.2):
                self.ax.text(tx, current_y, line, ha="left", va="top", fontsize=12.2,
                             fontweight="bold", color=HEADER_COLOR, transform=self.ax.transAxes)
                current_y -= 0.030
        if subtitle:
            for line in self.wrap_text_to_width(subtitle, tw, 10.1):
                self.ax.text(tx, current_y, line, ha="left", va="top", fontsize=10.1,
                             color=TEXT_MUTED, transform=self.ax.transAxes)
                current_y -= 0.023
            current_y -= 0.004
        for paragraph in paragraphs or []:
            for line in self.wrap_text_to_width(paragraph, tw, 9.2):
                self.ax.text(tx, current_y, line, ha="left", va="top", fontsize=9.2,
                             color=TEXT_COLOR, transform=self.ax.transAxes)
                current_y -= TEXT_LINE_HEIGHT
            current_y -= 0.010
        if caption:
            for line in self.wrap_text_to_width(caption, tw, 8.8):
                self.ax.text(tx, current_y, line, ha="left", va="top", fontsize=8.8,
                             color=TEXT_MUTED, transform=self.ax.transAxes)
                current_y -= 0.016
        self.cursor = y - margin_after

    def measure_image_block_height(self, image, *, caption=None, max_height=0.58):
        image_height, image_width = np.asarray(image).shape[:2]
        aspect = float(image_width) / max(float(image_height), 1.0)
        draw_w = self.content_w - 0.040
        draw_h = min(draw_w / max(aspect, 0.001), float(max_height))
        caption_h = 0.0
        if caption:
            caption_h = CAPTION_GAP + 0.015 * len(self.wrap_text_to_width(caption, self.content_w - 0.040, 8.6))
        return FIGURE_TOP_GAP + draw_h + caption_h + FIGURE_BOTTOM_GAP, draw_w, draw_h

    def add_image_block(self, image, *, title=None, caption=None, max_height=0.58, margin_after=BLOCK_MARGIN):
        image = np.asarray(image)
        block_h, draw_w, draw_h = self.measure_image_block_height(image, caption=caption, max_height=max_height)
        title_h = 0.0
        if title:
            title_h = 0.030 * len(self.wrap_text_to_width(title, self.content_w - 0.040, 11.4)) + 0.004
            block_h += title_h
        self.ensure_space(block_h + margin_after)
        x = self.content_x
        w = self.content_w
        y = self.cursor - block_h
        panel(self.ax, x, y, w, block_h, facecolor="white")
        self._debug_box(x, y, w, block_h)
        current_y = y + block_h - FIGURE_TOP_GAP
        if title:
            for line in self.wrap_text_to_width(title, w - 0.040, 11.4):
                self.ax.text(x + 0.020, current_y, line, ha="left", va="top", fontsize=11.4,
                             fontweight="bold", color=HEADER_COLOR, transform=self.ax.transAxes)
                current_y -= 0.030
            current_y -= FIGURE_TOP_GAP
        image_x = x + (w - draw_w) / 2.0
        image_y = current_y - draw_h
        image_ax = self.fig.add_axes([image_x, image_y, draw_w, draw_h])
        image_ax.axis("off")
        image_ax.imshow(image, interpolation="nearest")
        current_y = image_y - CAPTION_GAP
        if caption:
            for line in self.wrap_text_to_width(caption, w - 0.040, 8.6):
                self.ax.text(x + 0.020, current_y, line, ha="left", va="top", fontsize=8.6,
                             color=TEXT_MUTED, transform=self.ax.transAxes)
                current_y -= 0.014
        self.cursor = y - margin_after

    def _prepare_table_lines(self, df, col_widths, max_wrap):
        table = normalize_table_data(df)
        n_cols = len(table.columns)
        if n_cols == 0:
            return [], []
        if col_widths is None or len(col_widths) != n_cols:
            col_widths = [1.0 / n_cols] * n_cols
        total = sum(col_widths) or 1.0
        col_widths = [value / total for value in col_widths]
        wrap_widths = [max(6, int(max_wrap * ratio * n_cols)) for ratio in col_widths]
        rows = []
        for _, row in table.iterrows():
            wrapped = [wrap_text(str(value), wrap_widths[idx]) for idx, value in enumerate(row.tolist())]
            rows.append((wrapped, max(1, max(len(lines) for lines in wrapped))))
        return col_widths, rows

    def measure_table_block_height(self, df, *, title=None, note=None, col_widths=None, max_wrap=20):
        table = normalize_table_data(df)
        if table.empty:
            return 0.11
        _widths, rows = self._prepare_table_lines(table, col_widths, max_wrap)
        title_h = 0.030 if title else 0.0
        header_h = 0.040
        row_h = sum(TABLE_LINE_HEIGHT * max_lines + 0.014 for _, max_lines in rows)
        note_h = 0.0
        if note:
            note_h = 0.016 * len(self.wrap_text_to_width(note, self.content_w - 0.040, 8.6)) + 0.014
        return min(0.88, 0.030 + title_h + header_h + row_h + note_h)

    def add_table_block(self, df, *, title=None, note=None, col_widths=None, max_wrap=20,
                        margin_after=BLOCK_MARGIN):
        table = normalize_table_data(df)
        height = self.measure_table_block_height(table, title=title, note=note, col_widths=col_widths, max_wrap=max_wrap)
        self.ensure_space(height + margin_after)
        x = self.content_x
        w = self.content_w
        y = self.cursor - height
        panel(self.ax, x, y, w, height, facecolor="white")
        self._debug_box(x, y, w, height)
        if table.empty:
            self.ax.text(x + w / 2, y + height / 2, "No data available", ha="center", va="center",
                         fontsize=10, color=TEXT_MUTED, transform=self.ax.transAxes)
            self.cursor = y - margin_after
            return
        col_widths, rows = self._prepare_table_lines(table, col_widths, max_wrap)
        current_y = y + height - 0.020
        if title:
            self.ax.text(x + 0.020, current_y, title, ha="left", va="top", fontsize=11.2,
                         fontweight="bold", color=HEADER_COLOR, transform=self.ax.transAxes)
            current_y -= 0.034
        body_x = x + 0.020
        body_w = w - 0.040
        x_positions = [body_x]
        running = body_x
        for ratio in col_widths:
            running += body_w * ratio
            x_positions.append(running)
        header_h = 0.040
        header_y = current_y - header_h
        for idx, column in enumerate(table.columns):
            cell_x = x_positions[idx]
            cell_w = x_positions[idx + 1] - x_positions[idx]
            self.ax.add_patch(Rectangle((cell_x, header_y), cell_w, header_h, facecolor=ACCENT_COLOR,
                                        edgecolor=BORDER_COLOR, linewidth=0.5, transform=self.ax.transAxes))
            self.ax.text(cell_x + 0.006, header_y + header_h - 0.010, str(column),
                         ha="left", va="top", fontsize=8.2, fontweight="bold",
                         color="white", transform=self.ax.transAxes)
        current_y = header_y
        for row_idx, (wrapped_row, max_lines) in enumerate(rows):
            row_h = TABLE_LINE_HEIGHT * max_lines + 0.014
            current_y -= row_h
            fill = "white" if row_idx % 2 == 0 else ROW_ALT
            for col_idx, lines in enumerate(wrapped_row):
                cell_x = x_positions[col_idx]
                cell_w = x_positions[col_idx + 1] - x_positions[col_idx]
                self.ax.add_patch(Rectangle((cell_x, current_y), cell_w, row_h, facecolor=fill,
                                            edgecolor=BORDER_COLOR, linewidth=0.35, transform=self.ax.transAxes))
                self.ax.text(cell_x + 0.006, current_y + row_h - 0.008, "\n".join(lines),
                             ha="left", va="top", fontsize=8.1, color=TEXT_COLOR,
                             transform=self.ax.transAxes)
        if note:
            current_y -= 0.012
            for line in self.wrap_text_to_width(note, w - 0.040, 8.6):
                self.ax.text(x + 0.020, current_y, line, ha="left", va="top", fontsize=8.6,
                             color=TEXT_MUTED, transform=self.ax.transAxes)
                current_y -= 0.016
        self.cursor = y - margin_after
