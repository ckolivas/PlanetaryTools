"""RGB histogram widget for colour filter dialogs."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from planetary_tools.core.colour import linear_to_srgb

HISTOGRAM_BINS = 256
_MAX_SAMPLES = 250_000
_PLOT_HEIGHT = 120
_HEADER_HEIGHT = 24

_CHANNEL_FILLS = (
    QColor(235, 70, 70, 110),
    QColor(70, 210, 80, 110),
    QColor(80, 130, 235, 110),
)
_CHANNEL_STROKES = (
    QColor(245, 95, 95, 235),
    QColor(95, 225, 105, 235),
    QColor(110, 155, 245, 235),
)
_GRAY_FILL = QColor(190, 195, 205, 135)
_GRAY_STROKE = QColor(230, 232, 238, 240)


def _subsample_rgb(rgb: np.ndarray) -> np.ndarray:
    """Return (N, 3) samples for histogram computation."""
    flat = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    if flat.shape[0] <= _MAX_SAMPLES:
        return flat
    idx = np.linspace(0, flat.shape[0] - 1, _MAX_SAMPLES, dtype=np.int64)
    return flat[idx]


def _count_level_bins(channel: np.ndarray) -> np.ndarray:
    """GIMP-style 8-bit level bins for channel samples in [0, 1]."""
    levels = (np.clip(channel, 0.0, 1.0) * 255.0).astype(np.intp)
    return np.bincount(levels, minlength=HISTOGRAM_BINS)[:HISTOGRAM_BINS].astype(
        np.float32
    )


def compute_rgb_histograms(
    data: np.ndarray,
    *,
    perceptual: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return log-scaled heights (3, 256) in [0, 1] and raw bin counts (3, 256).

    Counts are scaled from the subsample up to the full pixel count so hover
    readouts match the image, not the sample.
    """
    rgb = np.asarray(data, dtype=np.float32)
    n_pixels = int(rgb.shape[0]) * int(rgb.shape[1])
    if rgb.ndim == 2:
        # Sample before expanding a monochrome image into RGB or applying the
        # pointwise display transfer. The selected pixels/bins are unchanged.
        flat = rgb.reshape(-1)
        if flat.size > _MAX_SAMPLES:
            idx = np.linspace(0, flat.size - 1, _MAX_SAMPLES, dtype=np.int64)
            flat = flat[idx]
        samples = flat[:, None]
    else:
        samples = _subsample_rgb(rgb[..., :3])
    if perceptual:
        samples = linear_to_srgb(samples)

    counts = np.zeros((3, HISTOGRAM_BINS), dtype=np.float32)
    for ch in range(samples.shape[1]):
        counts[ch] = _count_level_bins(samples[:, ch])
    if samples.shape[1] == 1:
        counts[1:] = counts[0]
    n_samples = max(int(samples.shape[0]), 1)
    if n_pixels > n_samples:
        counts *= n_pixels / n_samples

    # Log Y scale: a large bin-0 spike otherwise squashes the visible tail.
    out = np.log1p(counts)
    peak = float(out.max())
    if peak > 0.0:
        out /= peak
    return out, counts


class RgbHistogramWidget(QWidget):
    """Overlaid RGB histogram with linear / perceptual toggle."""

    space_changed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._data: np.ndarray | None = None
        self._is_grayscale = False
        self._perceptual = True
        self._histograms = np.zeros((3, HISTOGRAM_BINS), dtype=np.float32)
        self._counts = np.zeros((3, HISTOGRAM_BINS), dtype=np.float32)

        self.setMinimumHeight(_HEADER_HEIGHT + _PLOT_HEIGHT + 8)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        self._title_label = QLabel("RGB histogram")
        header.addWidget(self._title_label)
        header.addStretch()
        self._space_combo = QComboBox()
        self._space_combo.addItem("Perceptual (sRGB)", True)
        self._space_combo.addItem("Linear", False)
        self._space_combo.setToolTip(
            "Perceptual matches GIMP default histogram encoding; "
            "linear shows radiometric channel values. "
            "Counts use a logarithmic vertical scale."
        )
        self._space_combo.currentIndexChanged.connect(self._on_space_changed)
        header.addWidget(self._space_combo)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(header)

        self._plot = _HistogramPlot(self)
        layout.addWidget(self._plot)

    def set_data(self, data: np.ndarray, is_grayscale: bool) -> None:
        self._data = np.asarray(data, dtype=np.float32)
        self._is_grayscale = is_grayscale
        self._title_label.setText("Greyscale histogram" if is_grayscale else "RGB histogram")
        self._recompute()

    def _on_space_changed(self) -> None:
        self._perceptual = bool(self._space_combo.currentData())
        self._recompute()
        self.space_changed.emit()

    def _recompute(self) -> None:
        if self._data is None:
            self._histograms.fill(0.0)
            self._counts.fill(0.0)
        else:
            self._histograms, self._counts = compute_rgb_histograms(
                self._data,
                perceptual=self._perceptual,
            )
        self._plot.set_histograms(
            self._histograms, self._counts, is_grayscale=self._is_grayscale
        )
        self._plot.repaint()


class _HistogramPlot(QWidget):
    """Paint area for the overlaid channel curves."""

    _MARGIN_LEFT = 2
    _MARGIN_RIGHT = 2
    _MARGIN_TOP = 4
    _MARGIN_BOTTOM = 18

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._histograms = np.zeros((3, HISTOGRAM_BINS), dtype=np.float32)
        self._counts = np.zeros((3, HISTOGRAM_BINS), dtype=np.float32)
        self._is_grayscale = False
        self._hover_bin: int | None = None
        self.setMinimumHeight(_PLOT_HEIGHT)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self.setAutoFillBackground(True)
        self.setMouseTracking(True)

        self._tip = QLabel(self)
        self._tip.setTextFormat(Qt.TextFormat.RichText)
        self._tip.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._tip.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._tip.setStyleSheet(
            "QLabel { background-color: rgba(24, 24, 28, 235); color: #ececec; "
            "padding: 4px 8px; border: 1px solid #6a6a72; border-radius: 3px; }"
        )
        self._tip.hide()

    def set_histograms(
        self,
        histograms: np.ndarray,
        counts: np.ndarray | None = None,
        *,
        is_grayscale: bool = False,
    ) -> None:
        self._histograms = np.asarray(histograms, dtype=np.float32)
        self._is_grayscale = bool(is_grayscale)
        if counts is None:
            self._counts = np.zeros_like(self._histograms)
        else:
            self._counts = np.asarray(counts, dtype=np.float32)
        if self._hover_bin is not None:
            self._refresh_tip()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        w = max(self.width(), 1)
        h = max(self.height(), 1)
        left = self._MARGIN_LEFT
        right = w - self._MARGIN_RIGHT
        top = self._MARGIN_TOP
        bottom = h - self._MARGIN_BOTTOM
        plot_w = max(1, right - left)
        plot_h = max(1, bottom - top)

        painter.fillRect(0, 0, w, h, QColor(36, 36, 40))
        painter.fillRect(left, top, plot_w, plot_h, QColor(22, 22, 24))
        painter.setPen(QPen(QColor(90, 90, 96), 1))
        painter.drawRect(left, top, plot_w - 1, plot_h - 1)

        curves: list[tuple[QPainterPath, QPainterPath, QColor, QColor]] = []
        series = (
            [(0, _GRAY_FILL, _GRAY_STROKE)]
            if self._is_grayscale
            else [(ch, _CHANNEL_FILLS[ch], _CHANNEL_STROKES[ch]) for ch in (0, 1, 2)]
        )
        for ch, fill_col, stroke_col in series:
            hist = self._histograms[ch]
            if float(hist.max()) <= 0.0:
                continue
            fill_path = QPainterPath()
            line_path = QPainterPath()
            fill_path.moveTo(left, bottom)
            for i, value in enumerate(hist):
                x = left + (i / max(HISTOGRAM_BINS - 1, 1)) * plot_w
                y = bottom - float(value) * plot_h
                fill_path.lineTo(x, y)
                if i == 0:
                    line_path.moveTo(x, y)
                else:
                    line_path.lineTo(x, y)
            fill_path.lineTo(right, bottom)
            fill_path.closeSubpath()
            curves.append((fill_path, line_path, fill_col, stroke_col))

        painter.setCompositionMode(
            QPainter.CompositionMode.CompositionMode_SourceOver
            if self._is_grayscale
            else QPainter.CompositionMode.CompositionMode_Screen
        )
        for fill_path, _line_path, fill_col, _stroke_col in curves:
            painter.fillPath(fill_path, fill_col)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        for _fill_path, line_path, _fill_col, stroke_col in curves:
            painter.strokePath(line_path, QPen(stroke_col, 1))

        painter.setPen(QPen(QColor(120, 120, 128), 1, Qt.PenStyle.DashLine))
        mid_x = left + plot_w * 0.5
        painter.drawLine(int(mid_x), top, int(mid_x), bottom)

        label_font = QFont(self.font())
        label_font.setPointSize(max(8, label_font.pointSize() - 1))
        painter.setFont(label_font)
        painter.setPen(QColor(190, 190, 198))
        painter.drawText(left + 2, h - 4, "0%")
        painter.drawText(int(mid_x) - 14, h - 4, "50%")
        painter.drawText(right - 30, h - 4, "100%")

        if self._hover_bin is not None:
            hx = left + (self._hover_bin / max(HISTOGRAM_BINS - 1, 1)) * plot_w
            painter.setPen(QPen(QColor(230, 230, 236, 220), 1))
            painter.drawLine(int(hx), top, int(hx), bottom)

    def _bin_at_x(self, x: float) -> int | None:
        left = self._MARGIN_LEFT
        right = self.width() - self._MARGIN_RIGHT
        if right <= left:
            return None
        t = (float(x) - left) / (right - left)
        if t < 0.0 or t > 1.0:
            return None
        return int(round(t * (HISTOGRAM_BINS - 1)))

    def _tip_html(self, bin_i: int) -> str:
        level_pct = bin_i / max(HISTOGRAM_BINS - 1, 1) * 100.0
        if self._is_grayscale:
            g = int(round(float(self._counts[0, bin_i])))
            return f"{level_pct:.1f}%<br>Pixels {g:,}"
        r = int(round(float(self._counts[0, bin_i])))
        g = int(round(float(self._counts[1, bin_i])))
        b = int(round(float(self._counts[2, bin_i])))
        return (
            f"{level_pct:.1f}%<br>"
            f"<span style='color:#eb4646'>R</span> {r:,}<br>"
            f"<span style='color:#46d250'>G</span> {g:,}<br>"
            f"<span style='color:#5082eb'>B</span> {b:,}"
        )

    def _refresh_tip(self, pos=None) -> None:
        if self._hover_bin is None:
            self._tip.hide()
            return
        self._tip.setText(self._tip_html(self._hover_bin))
        self._tip.adjustSize()
        if pos is None:
            pos = self.mapFromGlobal(self.cursor().pos())
        margin = 12
        tx = int(pos.x()) + margin
        ty = int(pos.y()) + margin
        tw = self._tip.width()
        th = self._tip.height()
        if tx + tw > self.width() - 2:
            tx = int(pos.x()) - tw - 8
        if ty + th > self.height() - 2:
            ty = int(pos.y()) - th - 8
        self._tip.move(max(2, tx), max(2, ty))
        self._tip.show()
        self._tip.raise_()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        bin_i = self._bin_at_x(event.position().x())
        if bin_i != self._hover_bin:
            self._hover_bin = bin_i
            self.update()
        if bin_i is None:
            self._tip.hide()
        else:
            self._refresh_tip(event.position())
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_bin = None
        self._tip.hide()
        self.update()
        super().leaveEvent(event)
