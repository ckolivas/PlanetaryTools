"""Filter parameter dialogs with presets, brightness readout, and live preview."""

from __future__ import annotations

import os
from typing import Any, Callable

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from planetary_tools.core.brightness import BrightnessInfo, measure_brightness, measure_channel_brightness
from planetary_tools.core.presets import (
    ensure_builtin_presets,
    reserved_preset_names,
    save_last_params,
    save_presets,
)
from planetary_tools.filters.adaptive_deconv import MAX_AMOUNT as ADAPTIVE_MAX_AMOUNT
from planetary_tools.filters.align_rgb import MAX_SEARCH_ANGLE, MIN_SEARCH_ANGLE
from planetary_tools.filters.colour_matrix import IDENTITY_MATRIX
from planetary_tools.filters.deglow import DEGLOW_CONTROLS
from planetary_tools.filters.levels import (
    LEVEL_CHANNELS,
    auto_balance_levels,
    channel_input_peak,
    default_levels_params,
    identity_levels,
    normalize_levels_params,
)
from planetary_tools.filters.registry import (
    CLAMP_FILTER_IDS,
    CLAMP_LOW_PARAM,
    CLAMP_PARAM,
    ENHANCE_FILTER_IDS,
    FILTERS,
    FilterOutputStats,
    apply_filter,
    apply_filter_and_output_stats,
)
from planetary_tools.ui.busy import busy_cursor, cancellable
from planetary_tools.ui.histogram import RgbHistogramWidget
from planetary_tools.ui.scale_dialog import (
    SCALE_PERCENT_SLIDER,
    make_interpolation_combo,
)
from planetary_tools.ui.value_slider import (
    DoubleSpinBox,
    SpinBox,
    ValueSlider,
    add_spin_row,
    slider_row,
)

FilterFunc = Callable[[np.ndarray, bool], np.ndarray]

COLOUR_FILTER_IDS = frozenset({
    "stretch_contrast",
    "colour_matrix",
    "saturation_vibrance",
    "levels",
})

_MATRIX_INPUT_LABELS = ("R in", "G in", "B in")
_MATRIX_OUTPUT_LABELS = ("R out", "G out", "B out")

_LEVEL_CHANNEL_LABELS = {
    "L": "Luminance",
    "R": "Red",
    "G": "Green",
    "B": "Blue",
}

FILTER_PANEL_WIDTH = 330

_NEUTRAL_AT_ONE = {"centre": 1.0, "power": 2}


def _deglow_slider(key: str) -> dict[str, float]:
    return {} if key == "amount" or key.startswith("blackpoint_") else {"power": 2}


def _fit_spin_width(spin: QDoubleSpinBox | QSpinBox) -> None:
    """Fix a spin box to its natural width for the current font and DPI.

    Hard-coded pixel widths clip the displayed value on high-DPI or
    large-font systems (e.g. some Windows laptops, where only the first
    digit is visible). The style's own size hint sizes the box to fit the
    digits, suffix, frame, and spin buttons at the active display scale.
    Call this after the range, decimals, and suffix are set so the hint
    reflects the widest value.
    """
    spin.setFixedWidth(spin.sizeHint().width())

# Preset combo entry shown once any parameter is edited by hand; selecting a
# real preset (including the previous one) re-applies it.
_PRESET_NONE = "(None)"


def _make_level_pct_spin(
    default_pct: float,
    *,
    on_change: Callable[[], None] | None = None,
) -> QDoubleSpinBox:
    spin = DoubleSpinBox()
    spin.setRange(0.0, 100.0)
    spin.setDecimals(1)
    spin.setSingleStep(0.5)
    spin.setSuffix(" %")
    spin.setValue(default_pct)
    _fit_spin_width(spin)
    if on_change is not None:
        spin.valueChanged.connect(lambda _: on_change())
    return spin


def _make_level_pct_pair_row(
    min_default: float,
    max_default: float,
    *,
    on_change: Callable[[], None] | None = None,
) -> tuple[QWidget, QDoubleSpinBox, QDoubleSpinBox]:
    row = QWidget()
    layout = QGridLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    min_spin = _make_level_pct_spin(min_default, on_change=on_change)
    max_spin = _make_level_pct_spin(max_default, on_change=on_change)
    layout.addWidget(min_spin, 0, 0)
    dash = QLabel("–")
    dash.setFixedWidth(dash.fontMetrics().horizontalAdvance("–") + 6)
    dash.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(dash, 0, 1)
    layout.addWidget(max_spin, 0, 2)
    layout.addWidget(ValueSlider(min_spin), 1, 0)
    layout.addWidget(ValueSlider(max_spin), 1, 2)
    layout.setColumnStretch(3, 1)
    return row, min_spin, max_spin


def _matrix_from_widgets(
    widgets: list[list[QDoubleSpinBox]],
) -> list[list[float]]:
    return [[spin.value() for spin in row] for row in widgets]


def _set_matrix_widgets(
    widgets: list[list[QDoubleSpinBox]],
    matrix: list[list[float]],
) -> None:
    for row, values in zip(widgets, matrix):
        for spin, value in zip(row, values):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)


def _make_matrix_grid(
    matrix: list[list[float]],
    *,
    on_change: Callable[[], None] | None = None,
) -> tuple[QWidget, list[list[QDoubleSpinBox]]]:
    """Build a labelled 3×3 matrix editor."""
    panel = QWidget()
    grid = QGridLayout(panel)
    grid.setContentsMargins(0, 0, 0, 0)

    for col, label in enumerate(_MATRIX_INPUT_LABELS, start=1):
        header = QLabel(label)
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grid.addWidget(header, 0, col)

    widgets: list[list[QDoubleSpinBox]] = []
    for row_idx, row_label in enumerate(_MATRIX_OUTPUT_LABELS):
        grid.addWidget(QLabel(row_label), 2 * row_idx + 1, 0)
        row_widgets: list[QDoubleSpinBox] = []
        for col_idx in range(3):
            spin = DoubleSpinBox()
            spin.setRange(-10.0, 10.0)
            spin.setDecimals(3)
            spin.setSingleStep(0.01)
            spin.setValue(float(matrix[row_idx][col_idx]))
            _fit_spin_width(spin)
            if on_change is not None:
                spin.valueChanged.connect(lambda _: on_change())
            grid.addWidget(spin, 2 * row_idx + 1, col_idx + 1)
            grid.addWidget(ValueSlider(spin, lo=-2.0, hi=2.0), 2 * row_idx + 2, col_idx + 1)
            row_widgets.append(spin)
        widgets.append(row_widgets)

    return panel, widgets


class _FilterDialog(QWidget):
    """Filter parameter panel hosted in the main-window dock (not a separate window)."""

    params_changed = pyqtSignal()
    preview_now = pyqtSignal()
    preview_toggled = pyqtSignal(bool)
    difference_toggled = pyqtSignal(bool)
    # Any other change to how the canvas shows the preview.
    view_changed = pyqtSignal()
    accepted = pyqtSignal()
    rejected = pyqtSignal()

    filter_id: str = ""
    supports_presets: bool = False
    # Params that belong to this image alone, such as clicked positions: left
    # out of presets, Last values and batch steps.
    image_specific_params: tuple[str, ...] = ()
    supports_clamp: bool = False
    supports_channel_readouts: bool = False
    supports_difference: bool = False

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = title
        self._input_info: BrightnessInfo | None = None
        self._input_channel_info: dict[str, BrightnessInfo] = {}
        self._output_channel_info: dict[str, BrightnessInfo] = {}
        self._channel_output_unavailable = ""
        # True while params_changed is emitted by something that is not a
        # hand edit (applying a preset, toggling preview), so the preset
        # combo is not switched to (None).
        self._suppress_preset_dirty = False
        # Made by _make_enhance_button() for tools that look for faint moons.
        self.enhance: QPushButton | None = None

        root = QVBoxLayout(self)

        self._histogram_source: np.ndarray | None = None
        self._histogram_is_grayscale = False
        self._histogram: RgbHistogramWidget | None = None
        if self.filter_id in COLOUR_FILTER_IDS:
            self._histogram = RgbHistogramWidget()
            root.addWidget(self._histogram)

        self._input_label = QLabel("Input —")
        self._input_label.setStyleSheet("font-weight: bold;")
        self._output_label = QLabel("Output —")
        self._output_label.setStyleSheet("font-weight: bold;")
        self._increase_label: QLabel | None = None
        self._noise_label: QLabel | None = None
        if self.filter_id in ENHANCE_FILTER_IDS:
            self._increase_label = QLabel("Brightness increase —")
            self._increase_label.setStyleSheet("font-weight: bold;")
            self._increase_label.setToolTip(
                "Peak channel increase from the filter result before "
                "any clipping is applied."
            )
            self._noise_label = QLabel("Noise —")
            self._noise_label.setStyleSheet("font-weight: bold;")
            self._noise_label.setToolTip(
                "Hybrid noise score on subject flats (sky excluded), peak-"
                "normalized. Residual filter sizes track an estimated texture/"
                "PSF scale of the *source* image (softer stacks look for "
                "coarser structure). Combines fine MAD, heavy-tail (p99) "
                "excess, and band-pass MAD. Before clipping. Higher = more "
                "noise/speckle.\n\n"
                "Shows source → result when the filter changes the score. "
                "Source noise is the same in wavelet sharpen, denoise, and "
                "adaptive deconvolution for a given image."
            )
        self._help_icon = QLabel()
        self._help_icon.hide()
        input_row = QHBoxLayout()
        input_row.addWidget(self._input_label)
        input_row.addStretch(1)
        input_row.addWidget(self._help_icon)
        root.addLayout(input_row)
        root.addWidget(self._output_label)
        self._channel_input_label: QLabel | None = None
        self._channel_output_label: QLabel | None = None
        if self.supports_channel_readouts:
            self._channel_input_label = QLabel()
            self._channel_output_label = QLabel()
            for label in (self._channel_input_label, self._channel_output_label):
                label.setStyleSheet("font-weight: bold;")
                label.setToolTip(
                    "Selected channel levels in linear light, matching the overall "
                    "input/output values. Output is measured before clipping."
                )
                label.hide()
                root.addWidget(label)
        if self._increase_label is not None:
            root.addWidget(self._increase_label)
        if self._noise_label is not None:
            root.addWidget(self._noise_label)

        if self.supports_presets:
            root.addWidget(self._make_preset_row())

        self._form = QFormLayout()
        root.addLayout(self._form)

        self._build_filter_params()

        self.clamp_channels: QCheckBox | None = None
        self.clamp_low: QCheckBox | None = None
        if self.supports_clamp:
            self.clamp_channels = QCheckBox("Clamp to 100% when clipping")
            self.clamp_channels.setChecked(True)
            self.clamp_channels.setToolTip(
                "Scale all channel levels proportionally so the brightest "
                "channel value becomes 100% when any value exceeds 100%."
            )
            self.clamp_channels.toggled.connect(self._on_clamp_high_toggled)
            self.clamp_channels.toggled.connect(lambda _: self.params_changed.emit())
            self._form.addRow(self.clamp_channels)

            self.clamp_low = QCheckBox("Clamp to 0% when clipping")
            self.clamp_low.setChecked(False)
            # Follows Clamp to 100%, which starts ticked.
            self.clamp_low.setEnabled(self.clamp_channels.isChecked())
            self.clamp_low.setToolTip(
                "When clamping highlights to 100%, scale the darkest channel "
                "value to 0% instead of preserving the black point. While "
                "enabled, automatic flooring of negative values is deferred "
                "until highlight clamping runs."
            )
            self.clamp_low.toggled.connect(lambda _: self.params_changed.emit())
            self._form.addRow(self.clamp_low)

        self.preview = QCheckBox("Preview on canvas")
        self.preview.setChecked(True)
        self.preview.toggled.connect(self.preview_toggled.emit)
        # Visibility does not change filter parameters or invalidate its result.
        self._form.addRow(self.preview)

        self.show_difference: QCheckBox | None = None
        if self.supports_difference:
            self.show_difference = QCheckBox("Show difference")
            self.show_difference.setToolTip(
                "Show the preview minus the original on the canvas: mid-grey is "
                "unchanged, lighter is brighter, darker is dimmer. Auto-scaled so "
                "small changes are visible. Display only; never saved to the image."
            )
            self.show_difference.setEnabled(self.preview.isChecked())
            self.preview.toggled.connect(self.show_difference.setEnabled)
            self.show_difference.toggled.connect(self.difference_toggled.emit)
            if self.enhance is not None and self.enhance.parent() is None:
                # An Enhance the tool did not place goes beside this view.
                views = QWidget()
                views_layout = QHBoxLayout(views)
                views_layout.setContentsMargins(0, 0, 0, 0)
                views_layout.addWidget(self.show_difference)
                views_layout.addStretch(1)
                views_layout.addWidget(self.enhance)
                self._form.addRow(views)
            else:
                self._form.addRow(self.show_difference)
            if self.enhance is not None:
                # Enhance and Show difference are two views of the preview;
                # one at a time.
                self.show_difference.toggled.connect(self._on_difference_toggled)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self._reject)
        # Spare height goes to a graph that can use it, else below the
        # controls; never into the readout lines at the top.
        for label in (self._input_label, self._output_label, self._increase_label,
                      self._noise_label, self._channel_input_label,
                      self._channel_output_label):
            if label is not None:
                label.setSizePolicy(label.sizePolicy().horizontalPolicy(),
                                    QSizePolicy.Policy.Fixed)
        grows = QSizePolicy.PolicyFlag.ExpandFlag
        if not any(w.sizePolicy().verticalPolicy().value & grows.value
                   for w in self.findChildren(QWidget)):
            root.addStretch(1)
        root.addWidget(buttons)

        if self.filter_id and self.supports_presets:
            fdef = FILTERS[self.filter_id]
            self._presets = ensure_builtin_presets(self.filter_id, fdef.default_params)
            self._populate_preset_combo()
            self._set_combo_to("Last")
            self.set_params(self._presets["Last"])
            self.params_changed.connect(self._mark_preset_dirty)

        # Minimum, not fixed: with large fonts the content can need more
        # room, and the dock is sized to the dialog's hint when shown.
        self.setMinimumWidth(FILTER_PANEL_WIDTH)

    def reusable_params(self) -> dict[str, Any]:
        """Params for presets, Last values and batch steps."""
        params = self.get_params()
        for key in self.image_specific_params:
            params.pop(key, None)
        return params

    def luminance_view_shown(self) -> bool:
        """True when the canvas should show the preview's OKLab L."""
        return self.enhance is not None and self.enhance.isChecked()

    def _make_enhance_button(self) -> QPushButton:
        """The Enhance button, showing the image as OKLab lightness so faint
        moons stand out. Call from _build_filter_params; if the tool does not
        place it, it goes beside Show difference."""
        self.enhance = QPushButton("Enhance")
        self.enhance.setCheckable(True)
        self.enhance.setToolTip(
            "Show the image as its OKLab lightness, in grey, so faint moons "
            "stand out from the sky. Display only; never saved to the image."
        )
        self.enhance.toggled.connect(self._on_enhance_toggled)
        return self.enhance

    def _on_enhance_toggled(self, checked: bool) -> None:
        if checked and self.show_difference is not None and self.show_difference.isChecked():
            self.show_difference.setChecked(False)
        self.view_changed.emit()

    def _on_difference_toggled(self, checked: bool) -> None:
        if checked and self.enhance is not None and self.enhance.isChecked():
            self.enhance.blockSignals(True)
            self.enhance.setChecked(False)
            self.enhance.blockSignals(False)
            self.view_changed.emit()

    def difference_shown(self) -> bool:
        """True when the canvas should show the preview difference."""
        return (self.show_difference is not None and self.preview.isChecked()
                and self.show_difference.isChecked())

    def set_help_text(self, text: str) -> None:
        """Show a question-mark icon whose hover tooltip holds the help text."""
        icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxQuestion)
        size = self.fontMetrics().height()
        self._help_icon.setPixmap(icon.pixmap(size, size))
        # Rich text makes the tooltip word-wrap instead of one long line.
        self._help_icon.setToolTip(f"<qt>{text}</qt>")
        self._help_icon.show()

    def _make_preset_row(self) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Preset:"))
        self._preset_combo = QComboBox()
        self._preset_combo.currentTextChanged.connect(self._on_preset_selected)
        layout.addWidget(self._preset_combo, stretch=1)
        save_btn = QPushButton("Save…")
        save_btn.clicked.connect(self._save_preset)
        del_btn = QPushButton("Delete")
        del_btn.clicked.connect(self._delete_preset)
        layout.addWidget(save_btn)
        layout.addWidget(del_btn)
        return row

    def _populate_preset_combo(self) -> None:
        self._preset_combo.blockSignals(True)
        self._preset_combo.clear()
        self._preset_combo.addItem(_PRESET_NONE)
        for name in sorted(self._presets.keys()):
            self._preset_combo.addItem(name)
        self._preset_combo.blockSignals(False)

    def _emit_params_changed_quietly(self) -> None:
        self._suppress_preset_dirty = True
        try:
            self.params_changed.emit()
        finally:
            self._suppress_preset_dirty = False

    def _mark_preset_dirty(self) -> None:
        """Switch the combo to (None) when params are edited by hand."""
        if self._suppress_preset_dirty:
            return
        if self._preset_combo.currentText() != _PRESET_NONE:
            self._preset_combo.blockSignals(True)
            self._set_combo_to(_PRESET_NONE)
            self._preset_combo.blockSignals(False)

    def _set_combo_to(self, name: str) -> None:
        idx = self._preset_combo.findText(name)
        if idx >= 0:
            self._preset_combo.setCurrentIndex(idx)

    def _on_preset_selected(self, name: str) -> None:
        if name and name in self._presets:
            self._suppress_preset_dirty = True
            try:
                self.set_params(self._presets[name])
                self.params_changed.emit()
            finally:
                self._suppress_preset_dirty = False

    def _save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save Preset As", "Preset name:")
        if not ok or not name.strip():
            return
        name = name.strip()
        if name == _PRESET_NONE or name in reserved_preset_names(self.filter_id):
            QMessageBox.warning(self, "Save Preset", f'"{name}" is a reserved preset name.')
            return
        if name in self._presets:
            reply = QMessageBox.question(
                self,
                "Overwrite Preset",
                f'Replace the saved preset "{name}"?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self._presets[name] = self.reusable_params()
        save_presets(self.filter_id, self._presets)
        self._populate_preset_combo()
        self._set_combo_to(name)

    def _delete_preset(self) -> None:
        name = self._preset_combo.currentText()
        if name in reserved_preset_names(self.filter_id):
            QMessageBox.warning(self, "Delete Preset", f'Cannot delete the "{name}" preset.')
            return
        if name not in self._presets:
            return
        reply = QMessageBox.question(
            self,
            "Delete Preset",
            f'Delete the saved preset "{name}"?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        del self._presets[name]
        save_presets(self.filter_id, self._presets)
        self._populate_preset_combo()
        self._set_combo_to("Last")

    def save_last_preset(self) -> None:
        if not self.filter_id:
            return
        if self.supports_presets:
            self._presets["Last"] = self.reusable_params()
            save_presets(self.filter_id, self._presets)
        elif FILTERS[self.filter_id].batch_enabled:
            # No preset menu, but batch steps still start from the last values.
            fdef = FILTERS[self.filter_id]
            save_last_params(self.filter_id, fdef.default_params, self.reusable_params())

    def set_input_brightness(
        self,
        data: np.ndarray,
        is_grayscale: bool,
        *,
        noise_texture_scale: float | None = None,
        noise_chromatic: bool | None = None,
    ) -> None:
        self._input_info = measure_brightness(data, is_grayscale)
        self._input_data = np.asarray(data, dtype=np.float32)
        self._input_is_grayscale = is_grayscale
        # Session-pinned noise context (from document at load). Survives filter
        # applies so absolute noise stays comparable across enhance dialogs.
        self._noise_texture_scale = noise_texture_scale
        self._noise_chromatic = noise_chromatic
        self._input_label.setText(self._input_info.format_line("Input — "))
        if self.supports_channel_readouts:
            self._input_channel_info = measure_channel_brightness(data, is_grayscale)
            self._output_channel_info = {}
            self._channel_output_unavailable = ""
            self._refresh_channel_readouts()
        self._histogram_source = self._input_data
        self._histogram_is_grayscale = is_grayscale
        self.update_histogram_display(data)

    def update_histogram_display(self, data: np.ndarray | None) -> None:
        if self._histogram is None:
            return
        if data is None:
            if self._histogram_source is not None:
                self._histogram.set_data(
                    self._histogram_source,
                    self._histogram_is_grayscale,
                )
            return
        self._histogram.set_data(data, self._histogram_is_grayscale)

    def update_output_brightness(
        self,
        info: BrightnessInfo | None,
        increase_pct: float | None = None,
        noise_level: float | None = None,
        source_noise_level: float | None = None,
        channel_info: dict[str, BrightnessInfo] | None = None,
    ) -> None:
        if self.supports_channel_readouts:
            self._output_channel_info = (channel_info or {}) if info is not None else {}
            self._channel_output_unavailable = "(preview off)" if info is None else ""
            self._refresh_channel_readouts()
        if info is None:
            self._output_label.setText("Output — (preview off)")
            if self._increase_label is not None:
                self._increase_label.setText("Brightness increase —")
            if self._noise_label is not None:
                self._noise_label.setText("Noise —")
            return
        self._output_label.setText(info.format_line("Output — "))
        if self._increase_label is not None:
            if increase_pct is None:
                self._increase_label.setText("Brightness increase —")
            else:
                sign = "+" if increase_pct >= 0 else ""
                self._increase_label.setText(
                    f"Brightness increase — {sign}{increase_pct:.1f}%  (before clipping)"
                )
        if self._noise_label is not None:
            if noise_level is None and source_noise_level is None:
                self._noise_label.setText("Noise —")
            elif (
                source_noise_level is not None
                and noise_level is not None
                and abs(source_noise_level - noise_level) >= 0.005
            ):
                # Source is identical across enhance dialogs; result tracks params.
                self._noise_label.setText(
                    f"Noise — {source_noise_level:.2f} → {noise_level:.2f}"
                    f"  (before clipping)"
                )
            else:
                shown = noise_level if noise_level is not None else source_noise_level
                self._noise_label.setText(
                    f"Noise — {shown:.2f}  (before clipping)"
                )

    def update_preview_details(self, details: object) -> None:
        """Show a preview's tool-specific results; None means preview is off."""

    def _selected_readout_channel(self) -> str | None:
        return None

    def _refresh_channel_readouts(self) -> None:
        if self._channel_input_label is None or self._channel_output_label is None:
            return
        channel = self._selected_readout_channel()
        visible = channel in self._input_channel_info
        self._channel_input_label.setVisible(visible)
        self._channel_output_label.setVisible(visible)
        if not visible:
            return
        self._channel_input_label.setText(
            self._input_channel_info[channel].format_line(f"{channel} input — ")
        )
        output = self._output_channel_info.get(channel)
        self._channel_output_label.setText(
            output.format_line(f"{channel} output — ") if output is not None
            else f"{channel} output — {self._channel_output_unavailable}".rstrip()
        )

    def _add_double(
        self,
        label: str,
        default: float,
        minimum: float,
        maximum: float,
        step: float = 0.1,
        decimals: int = 1,
        on_change: Callable[[], None] | None = None,
        **slider: float,
    ) -> QDoubleSpinBox:
        spin = DoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(default)
        changed = on_change or self.params_changed.emit
        spin.valueChanged.connect(lambda _: changed())
        add_spin_row(self._form, label, spin, **slider)
        return spin

    def _on_clamp_high_toggled(self, enabled: bool) -> None:
        if self.clamp_low is not None:
            self.clamp_low.setEnabled(enabled)
            if not enabled:
                self.clamp_low.setChecked(False)

    def get_params(self) -> dict[str, Any]:
        p: dict[str, Any] = {}
        if self.clamp_channels is not None:
            p[CLAMP_PARAM] = self.clamp_channels.isChecked()
        if self.clamp_low is not None:
            p[CLAMP_LOW_PARAM] = (
                self.clamp_low.isChecked() and self.clamp_channels is not None
                and self.clamp_channels.isChecked()
            )
        return p

    def _build_filter_params(self) -> None:
        """Subclasses add filter-specific controls here."""

    def set_params(self, params: dict[str, Any]) -> None:
        clamp_val = params.get(CLAMP_PARAM, params.get("rescale", False))
        if self.clamp_channels is not None:
            self.clamp_channels.blockSignals(True)
            self.clamp_channels.setChecked(clamp_val)
            self.clamp_channels.blockSignals(False)
        if self.clamp_low is not None:
            low_val = params.get(CLAMP_LOW_PARAM, False)
            self.clamp_low.blockSignals(True)
            self.clamp_low.setEnabled(bool(clamp_val))
            self.clamp_low.setChecked(low_val and clamp_val)
            self.clamp_low.blockSignals(False)

    def build_filter_func(self) -> FilterFunc:
        if not self.filter_id:
            raise NotImplementedError
        params = self.get_params()

        def func(data: np.ndarray, is_grayscale: bool) -> np.ndarray:
            return apply_filter(self.filter_id, data, is_grayscale, params)

        return func

    def build_preview_func(self):
        """Capture controls on the UI thread; evaluate pixels/readouts together."""
        from planetary_tools.ui.preview import PreviewResult

        if not self.filter_id:
            filter_func = self.build_filter_func()

            def measured(data: np.ndarray, is_grayscale: bool) -> PreviewResult:
                pixels = filter_func(data, is_grayscale)
                return PreviewResult(
                    pixels, FilterOutputStats(measure_brightness(pixels, pixels.ndim == 2)))

            return measured

        filter_id = self.filter_id
        params = self.get_params()
        texture_scale = getattr(self, "_noise_texture_scale", None)
        chromatic = getattr(self, "_noise_chromatic", None)
        noise_cache = getattr(self, "_source_noise_cache", None)
        if noise_cache is None:
            noise_cache = self._source_noise_cache = {}

        def func(data: np.ndarray, is_grayscale: bool) -> PreviewResult:
            key = (id(data), is_grayscale, texture_scale, chromatic)
            hit = noise_cache.get(key)
            cached = hit[1] if (hit is not None and hit[0] is data) else None
            pixels, stats = apply_filter_and_output_stats(
                filter_id, data, is_grayscale, params,
                texture_scale=texture_scale, chromatic=chromatic,
                source_noise=cached,
            )
            if stats.source_noise_level is not None and cached is None:
                noise_cache.clear()
                noise_cache[key] = (data, stats.source_noise_level)
            return PreviewResult(pixels, stats)

        return func

    def _accept(self) -> None:
        self.accepted.emit()

    def _reject(self) -> None:
        self.rejected.emit()


PER_CHANNEL_NOTE = (
    "Per-channel amounts can't be adjusted by hand: the amounts above show "
    "green's, and changing any setting applies one set of amounts to all "
    "three channels."
)


PER_CHANNEL_READOUT_NOTE = (
    "The amounts above show green's. Changing any\n"
    "setting applies one set of amounts to all three\n"
    "channels, and these can't be adjusted by hand."
)


class _AutoSearchMixin:
    """An Auto button that stays pressed while its search result is unaltered.

    While pressed, ``auto`` is saved with the params, so Last values, presets
    and the Current workflow give batch steps that search each image. Editing
    any amount, option or target releases it, and so does clicking it again.
    Loading params with ``auto`` searches the current image again, like FFT
    Denoise's Auto.
    """

    _auto_selected = False
    # Per-channel Auto results, one entry per RGB channel, while Auto is pressed.
    _channel_results: list | None = None

    def _add_per_channel_option(self, auto_layout: QHBoxLayout) -> None:
        """Add the Each RGB channel option beside Auto, and its result readout."""
        self.per_channel = QCheckBox("Each RGB channel")
        self.per_channel.setToolTip(
            "Auto searches red, green and blue separately, giving each channel "
            "its own amounts. Not available with Luminance, which sharpens "
            "one channel.\n" + PER_CHANNEL_NOTE
        )
        auto_layout.insertWidget(1, self.per_channel)
        self.channel_readout = QLabel()
        self.channel_readout.setVisible(False)
        self._form.addRow(self.channel_readout)
        self.luminance.toggled.connect(lambda _: self._sync_per_channel())
        self._sync_per_channel()

    def _sync_per_channel(self) -> None:
        """Luminance sharpens one channel, so Each RGB channel does not apply."""
        luminance = self.luminance.isChecked()
        if luminance and self.per_channel.isChecked():
            self.per_channel.blockSignals(True)
            self.per_channel.setChecked(False)
            self.per_channel.blockSignals(False)
        self.per_channel.setEnabled(not self._is_grayscale and not luminance)

    def _per_channel_active(self) -> bool:
        return (self.per_channel.isChecked() and not self._is_grayscale
                and not self.luminance.isChecked())

    def _show_channel_results(self) -> None:
        results = self._channel_results
        self.channel_readout.setVisible(bool(results))
        # Per-channel amounts sharpen each channel, so Luminance does not apply.
        self.luminance.setEnabled(not self._is_grayscale and not results)
        if results:
            lines = [f"{name}: {self._format_channel_result(r)}"
                     for name, r in zip(("Red", "Green", "Blue"), results)]
            # Short fixed lines: a wrapped label is mis-measured in the form.
            heading = self._channel_result_heading
            self.channel_readout.setText(
                "Per-channel Auto amounts"
                + (f"\n({heading}):\n" if heading else ":\n")
                + "\n".join(lines) + "\n" + PER_CHANNEL_READOUT_NOTE
            )

    def _saved_channel_results(self) -> list | None:
        if not (self._auto_selected and self._channel_results):
            return None
        return [list(r) if isinstance(r, (list, tuple)) else r
                for r in self._channel_results]

    def _load_per_channel(self, params: dict[str, Any]) -> None:
        per_channel = bool(params.get("per_channel", False))
        if per_channel and params.get("auto"):
            # Auto searches each channel, ignoring Luminance, so keep that.
            self.luminance.blockSignals(True)
            self.luminance.setChecked(False)
            self.luminance.blockSignals(False)
        self.per_channel.blockSignals(True)
        self.per_channel.setChecked(per_channel)
        self.per_channel.blockSignals(False)
        self._sync_per_channel()
        amounts = params.get("channel_amounts")
        valid = (params.get("auto") and self._per_channel_active()
                 and isinstance(amounts, (list, tuple)) and len(amounts) == 3)
        self._channel_results = list(amounts) if valid else None
        self._show_channel_results()

    def _progress_label(self, channel: int | None = None) -> str:
        if channel is None:
            return "Calculating…"
        name = ("red", "green", "blue")[channel]
        return (f"Calculating the {name} channel ({channel + 1} of 3)…\n\n"
                + PER_CHANNEL_NOTE)

    def _init_auto_button(self, controls) -> None:
        self.auto_apply.setCheckable(True)
        self.auto_apply.clicked.connect(lambda _: self._auto_clicked())
        for control in controls:
            signal = control.toggled if isinstance(control, QCheckBox) else control.valueChanged
            signal.connect(lambda *_: self._set_auto_selected(False))

    def _auto_clicked(self) -> None:
        """A pressed Auto, its result unaltered, releases; otherwise search."""
        if self._auto_selected:
            # The amounts stay; per-channel ones give way to the shared set.
            self._set_auto_selected(False)
            self.params_changed.emit()
        else:
            self._run_auto_search()

    def _set_auto_selected(self, selected: bool) -> None:
        self._auto_selected = selected
        if not selected and self._channel_results is not None:
            # Edited amounts apply to every channel alike.
            self._channel_results = None
            self._show_channel_results()
        self.auto_apply.blockSignals(True)
        self.auto_apply.setChecked(selected)
        self.auto_apply.blockSignals(False)

    def _restore_auto(self, params: dict[str, Any]) -> None:
        self._set_auto_selected(bool(params.get("auto", False)))
        if self._auto_selected and getattr(self, "_input_data", None) is not None:
            self._run_auto_search(loaded=True)

    def set_input_brightness(self, data, is_grayscale, **kwargs) -> None:
        super().set_input_brightness(data, is_grayscale, **kwargs)
        if self._auto_selected:
            self._run_auto_search(loaded=True)


class WaveletSharpenDialog(_AutoSearchMixin, _FilterDialog):
    filter_id = "wavelet_sharpen"
    supports_presets = True
    supports_difference = True
    supports_clamp = True
    _channel_result_heading = "fine / medium / coarse / chunky"

    def __init__(self, is_grayscale: bool, parent: QWidget | None = None) -> None:
        self._is_grayscale = is_grayscale
        self._auto_running = False
        super().__init__("Wavelet Sharpen", parent)

    def _build_filter_params(self) -> None:
        from planetary_tools.filters.wavelet_auto import (
            auto_wavelet_sharpen_channel_params,
            auto_wavelet_sharpen_params,
        )

        self._auto_wavelet_sharpen_params = auto_wavelet_sharpen_params
        self._auto_wavelet_sharpen_channel_params = auto_wavelet_sharpen_channel_params

        fdef = FILTERS[self.filter_id]
        self.fine = self._add_double("Fine", fdef.default_params["fine"], 0.0, 300.0, power=2)
        self.medium = self._add_double("Medium", fdef.default_params["medium"], 0.0, 300.0, power=2)
        self.coarse = self._add_double("Coarse", fdef.default_params["coarse"], 0.0, 300.0, power=2)
        self.chunky = self._add_double("Chunky", fdef.default_params["chunky"], 0.0, 300.0, power=2)

        self.luminance = QCheckBox("Luminance (BT.709)")
        self.luminance.setToolTip(
            "Sharpens BT.709 luminance and adds the change back to RGB. "
            "Decreases colour noise but lowers saturation."
        )
        self.luminance.setChecked(
            fdef.default_params.get("luminance", False) and not self._is_grayscale
        )
        self.luminance.setEnabled(not self._is_grayscale)
        self.luminance.toggled.connect(lambda _: self.params_changed.emit())
        self._form.addRow(self.luminance)

        auto_row = QWidget()
        auto_layout = QHBoxLayout(auto_row)
        auto_layout.setContentsMargins(0, 0, 0, 0)
        self.auto_apply = QPushButton("Auto")
        self.auto_apply.setToolTip(
            "Search fine/medium/coarse/chunky to meet the target noise and contrast "
            "without exceeding either. Stays pressed until a setting is changed "
            "or it is clicked again; while pressed, batch steps search each image."
        )
        auto_layout.addWidget(self.auto_apply)
        auto_layout.addStretch(1)
        self._form.addRow(auto_row)
        self._add_per_channel_option(auto_layout)

        self.target_noise = DoubleSpinBox()
        self.target_noise.setRange(0.0, 20.0)
        self.target_noise.setDecimals(1)
        self.target_noise.setSingleStep(0.1)
        self.target_noise.setValue(float(fdef.default_params.get("target_noise", 3.0)))
        self.target_noise.setToolTip("Maximum peak-normalized noise score to allow.")
        add_spin_row(self._form, "Target noise", self.target_noise)

        self.target_contrast = DoubleSpinBox()
        self.target_contrast.setRange(0.0, 100.0)
        self.target_contrast.setDecimals(0)
        self.target_contrast.setSingleStep(1.0)
        self.target_contrast.setValue(
            float(fdef.default_params.get("target_contrast", 15.0))
        )
        self.target_contrast.setToolTip(
            "Target brightness increase (percent), matched without going over."
        )
        add_spin_row(self._form, "Target contrast", self.target_contrast)
        self._init_auto_button((
            self.fine, self.medium, self.coarse, self.chunky, self.luminance,
            self.per_channel, self.target_noise, self.target_contrast,
        ))
        self.per_channel.toggled.connect(lambda _: self.params_changed.emit())

    @staticmethod
    def _format_channel_result(amounts) -> str:
        return " / ".join(f"{float(a):.1f}" for a in amounts)

    def _set_amount_spins(
        self, fine: float, medium: float, coarse: float, chunky: float
    ) -> None:
        spins = (
            (self.fine, fine),
            (self.medium, medium),
            (self.coarse, coarse),
            (self.chunky, chunky),
        )
        for spin, value in spins:
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def _run_auto_search(self, loaded: bool = False) -> None:
        # Clicking toggled the button; it is pressed only by a completed search.
        # Loaded amounts came from another image, so a cancel releases Auto.
        self._set_auto_selected(False)
        if self._auto_running:
            return
        data = getattr(self, "_input_data", None)
        if data is None:
            return
        is_grayscale = bool(getattr(self, "_input_is_grayscale", False))

        prior = (
            self.fine.value(),
            self.medium.value(),
            self.coarse.value(),
            self.chunky.value(),
        )

        per_channel = self._per_channel_active()
        progress_dlg = QProgressDialog(
            self._progress_label(0 if per_channel else None), "Cancel", 0, 0, self,
        )
        progress_dlg.setWindowTitle("Auto Wavelet Sharpen")
        progress_dlg.setWindowModality(Qt.WindowModality.WindowModal)
        progress_dlg.setMinimumDuration(0)
        progress_dlg.show()

        class _Cancelled(Exception):
            pass

        from PyQt6.QtWidgets import QApplication

        def progress(
            fine: float,
            medium: float,
            coarse: float,
            chunky: float,
            _noise: float,
            _contrast: float,
        ) -> None:
            self._set_amount_spins(fine, medium, coarse, chunky)
            QApplication.processEvents()
            if progress_dlg.wasCanceled():
                raise _Cancelled

        def channel_started(index: int) -> None:
            progress_dlg.setLabelText(self._progress_label(index))

        self._auto_running = True
        self.auto_apply.setEnabled(False)
        # The progress window offers Cancel, so no hourglass.
        with cancellable():
            try:
                targets = {
                    "target_noise": self.target_noise.value(),
                    "target_contrast": self.target_contrast.value(),
                    "progress": progress,
                    "texture_scale": getattr(self, "_noise_texture_scale", None),
                    "chromatic": getattr(self, "_noise_chromatic", None),
                }
                if per_channel:
                    results = self._auto_wavelet_sharpen_channel_params(
                        data, channel_started=channel_started, **targets,
                    )
                    amounts = [(r.fine, r.medium, r.coarse, r.chunky) for r in results]
                    # The spins show green, the channel that dominates luminance.
                    self._set_amount_spins(*amounts[1])
                    self._set_auto_selected(True)
                    self._channel_results = amounts
                else:
                    result = self._auto_wavelet_sharpen_params(
                        data, is_grayscale, luminance=self.luminance.isChecked(), **targets,
                    )
                    self._set_amount_spins(
                        result.fine, result.medium, result.coarse, result.chunky
                    )
                    self._set_auto_selected(True)
                    self._channel_results = None
            except _Cancelled:
                self._set_amount_spins(*prior)
            finally:
                self._auto_running = False
                self.auto_apply.setEnabled(True)
                progress_dlg.close()
                self._show_channel_results()
        # A load's caller updates the preview itself.
        if not loaded:
            self.params_changed.emit()

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        p.update({
            "fine": self.fine.value(),
            "medium": self.medium.value(),
            "coarse": self.coarse.value(),
            "chunky": self.chunky.value(),
            "luminance": self.luminance.isChecked(),
            "target_noise": self.target_noise.value(),
            "target_contrast": self.target_contrast.value(),
            "auto": self._auto_selected,
            "per_channel": self.per_channel.isChecked(),
            "channel_amounts": self._saved_channel_results(),
        })
        return p

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        spins = (
            self.fine, self.medium, self.coarse, self.chunky,
            self.target_noise, self.target_contrast,
        )
        for spin in spins:
            spin.blockSignals(True)
        self.luminance.blockSignals(True)
        self.fine.setValue(params.get("fine", self.fine.value()))
        self.medium.setValue(params.get("medium", self.medium.value()))
        self.coarse.setValue(params.get("coarse", self.coarse.value()))
        # Older presets predate the chunky scale: treat missing as 0.
        self.chunky.setValue(params.get("chunky", 0.0))
        self.luminance.setChecked(
            bool(params.get("luminance", self.luminance.isChecked()))
            and not self._is_grayscale
        )
        self.target_noise.setValue(
            float(params.get("target_noise", self.target_noise.value()))
        )
        self.target_contrast.setValue(
            float(params.get("target_contrast", self.target_contrast.value()))
        )
        self._load_per_channel(params)
        for spin in spins:
            spin.blockSignals(False)
        self.luminance.blockSignals(False)
        self._restore_auto(params)


class WaveletDenoiseDialog(_FilterDialog):
    filter_id = "wavelet_denoise"
    supports_presets = True
    supports_difference = True
    supports_clamp = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Wavelet Denoise", parent)

    def _build_filter_params(self) -> None:
        fdef = FILTERS[self.filter_id]
        self.fine = self._add_double("Fine", fdef.default_params["fine"], 0.0, 20.0)
        self.medium = self._add_double("Medium", fdef.default_params["medium"], 0.0, 20.0)
        self.coarse = self._add_double("Coarse", fdef.default_params["coarse"], 0.0, 20.0)

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        p.update({
            "fine": self.fine.value(),
            "medium": self.medium.value(),
            "coarse": self.coarse.value(),
        })
        return p

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        self.fine.blockSignals(True)
        self.medium.blockSignals(True)
        self.coarse.blockSignals(True)
        self.fine.setValue(params.get("fine", self.fine.value()))
        self.medium.setValue(params.get("medium", self.medium.value()))
        self.coarse.setValue(params.get("coarse", self.coarse.value()))
        self.fine.blockSignals(False)
        self.medium.blockSignals(False)
        self.coarse.blockSignals(False)


class MoonEnhanceDialog(_FilterDialog):
    filter_id = "moon_enhance"
    supports_presets = True
    supports_difference = True
    # MainWindow connects canvas clicks and the moon markers; clicks pick
    # moons only while Select is pressed.
    picks_canvas_region = True
    markers_changed = pyqtSignal(object)
    region_pick_toggled = pyqtSignal(bool)
    # Clicked positions fit this image only.
    image_specific_params = ("selected_moons",)
    # Radius of the circle marking a selected moon, in image pixels.
    _MARKER_RADIUS = 12.0

    def __init__(self, parent: QWidget | None = None) -> None:
        self._selected_moons: list[tuple[int, int]] = []
        super().__init__("Moon Enhance", parent)
        self.set_help_text(
            "Detects faint moons outside the planet's disk and ring envelope "
            "and brightens them toward the target brightness. Enable Retain "
            "relative brightness to set the brightest moon's target while "
            "keeping fainter moons proportionally fainter. Pseudo-relative "
            "brightness lifts faint moons more while retaining their brightness "
            "order. The planet and "
            "empty sky are left untouched. Detection re-runs when Sensitivity, "
            "Planet margin, or Max moons change; brightness, relative "
            "brightness, and Radius scale update instantly. Enhance shows "
            "OKLab lightness so faint moons stand out; with Select pressed, "
            "click a moon to brighten it first, even if it is not detected."
        )

    def _build_filter_params(self) -> None:
        fdef = FILTERS[self.filter_id]
        self.brightness = self._add_double(
            "Max moon brightness", fdef.default_params["brightness"], 0.0, 100.0,
            step=1.0, decimals=0,
        )
        self.brightness.setSuffix(" %")
        self.brightness.setToolTip(
            "Target peak brightness of the brightest detected moon, as a "
            "percentage of full scale. With Retain relative brightness off, "
            "each moon is independently boosted toward this target. "
            "Does not dim moons already above the target; very faint moons "
            "may be limited by the maximum gain."
        )
        self.retain_relative_brightness = QCheckBox("Retain relative brightness")
        self.retain_relative_brightness.setChecked(
            fdef.default_params["retain_relative_brightness"]
        )
        self.retain_relative_brightness.setToolTip(
            "Apply the same boost to all detected moons, based on the brightest "
            "moon, so fainter moons stay proportionally fainter."
        )
        self.retain_relative_brightness.toggled.connect(
            lambda _: self.params_changed.emit()
        )
        self._form.addRow(self.retain_relative_brightness)
        self.pseudo_relative_brightness = QCheckBox("Pseudo-relative brightness")
        self.pseudo_relative_brightness.setToolTip(
            "Compress relative brightness differences with a square root: a "
            "moon at 1% of the brightest moon targets 10% of its brightness. "
            "Requires Retain relative brightness; maximum gain still applies."
        )
        self.pseudo_relative_brightness.setEnabled(False)
        self.pseudo_relative_brightness.toggled.connect(
            lambda _: self.params_changed.emit()
        )
        self.retain_relative_brightness.toggled.connect(self._on_relative_toggled)
        self._form.addRow(self.pseudo_relative_brightness)
        self.sensitivity = self._add_double(
            "Sensitivity", fdef.default_params["sensitivity"], 1.0, 50.0,
            step=0.5, decimals=1,
        )
        self.sensitivity.setToolTip(
            "Detection threshold in local signal-to-noise. Lower finds "
            "fainter moons but risks false positives from sky noise."
        )
        self.radius_scale = self._add_double(
            "Radius scale", fdef.default_params["radius_scale"], 0.2, 3.0,
            step=0.1, decimals=1,
        )
        self.radius_scale.setToolTip(
            "Multiplier on each moon's measured size for the brightening "
            "region."
        )
        self.planet_margin = DoubleSpinBox()
        self.planet_margin.setRange(1.0, 2000.0)
        self.planet_margin.setDecimals(0)
        self.planet_margin.setSingleStep(1.0)
        self.planet_margin.setValue(50.0)
        self.planet_margin.setToolTip(
            "Exclusion distance around the planet in pixels."
        )
        self.planet_margin.valueChanged.connect(lambda _: self.params_changed.emit())
        self.margin_auto = QCheckBox("Auto")
        self.margin_auto.setChecked(True)
        self.margin_auto.setToolTip(
            "Follow the local glow around the disk and rings while retaining "
            "nearby moons. The displayed value is the largest local padding, "
            "not a uniform distance. Uses a conservative size-based "
            "margin if there is insufficient surrounding sky."
        )
        self.margin_auto.toggled.connect(self._on_margin_auto_toggled)
        self.margin_auto.toggled.connect(lambda _: self.params_changed.emit())
        self.planet_margin.setEnabled(False)
        margin_row = QWidget()
        margin_layout = QHBoxLayout(margin_row)
        margin_layout.setContentsMargins(0, 0, 0, 0)
        margin_layout.addLayout(slider_row(self.planet_margin, power=2), stretch=1)
        margin_layout.addWidget(self.margin_auto)
        self._form.addRow("Planet margin", margin_row)
        self.max_moons = self._add_double(
            "Max moons", fdef.default_params["max_moons"], 1.0, 100.0,
            step=1.0, decimals=0, power=2,
        )
        self.max_moons.setToolTip(
            "Keep at most this many detections, strongest first.\n"
            "Confirm the expected moons with an ephemerides tool, such as WinJUPOS."
        )

        view_row = QWidget()
        view_layout = QHBoxLayout(view_row)
        view_layout.setContentsMargins(0, 0, 0, 0)
        self.select = QPushButton("Select")
        self.select.setCheckable(True)
        self.select.setToolTip(
            "While pressed, click a moon on the image to keep it first, even "
            "if it is too faint or close to the planet to be detected; click "
            "it again to remove it. Selected moons count toward Max moons and "
            "apply to this image only, not to presets or batch steps."
        )
        self.select.toggled.connect(self._on_select_toggled)
        self.clear_selected = QPushButton("Clear")
        self.clear_selected.setToolTip("Remove every selected moon.")
        self.clear_selected.setEnabled(False)
        self.clear_selected.clicked.connect(self._clear_selected_moons)
        self._make_enhance_button()
        view_layout.addWidget(self.select)
        view_layout.addWidget(self.clear_selected)
        view_layout.addStretch(1)
        view_layout.addWidget(self.enhance)
        self._form.addRow(view_row)
        self.select_hint = QLabel()
        self.select_hint.setWordWrap(True)
        self.select_hint.setVisible(False)
        self._form.addRow(self.select_hint)
        self._update_select_hint()

    # --- views and moon selection ---------------------------------------

    def region_pick_active(self) -> bool:
        return self.select.isChecked()

    def _on_select_toggled(self, checked: bool) -> None:
        self._update_select_hint()
        self.region_pick_toggled.emit(checked)

    def _update_select_hint(self, text: str = "") -> None:
        count = len(self._selected_moons)
        if not text:
            text = ("Click a moon on the image; click a selected moon to "
                    "remove it. Shift-drag pans.")
            if count:
                text += f" Selected: {count}."
        self.select_hint.setText(text)
        self.select_hint.setVisible(self.select.isChecked())
        self.clear_selected.setEnabled(bool(count))

    def set_picked_region(self, x: int, y: int, width: int, height: int) -> None:
        """A canvas click (zero size) or dragged box selects or removes a moon."""
        data = getattr(self, "_input_data", None)
        if data is None or not self.select.isChecked():
            return
        from planetary_tools.filters.moon_enhance import (
            SELECT_SEARCH_PX,
            locate_selected_moon,
        )

        cx, cy = x + width / 2.0, y + height / 2.0
        size = max(width, height)
        search = size / 2.0 + 4.0 if size > 0 else SELECT_SEARCH_PX
        for moon in self._selected_moons:
            if np.hypot(moon[0] - cx, moon[1] - cy) <= max(self._MARKER_RADIUS, size / 2.0):
                self._selected_moons.remove(moon)
                break
        else:
            gray = bool(getattr(self, "_input_is_grayscale", False))
            params = self.get_params()
            with busy_cursor():
                found = locate_selected_moon(
                    data, gray, cx, cy, search,
                    sensitivity=params["sensitivity"],
                    planet_margin=params["planet_margin"],
                    max_moons=int(params["max_moons"]),
                )
            if found is None:
                self._update_select_hint("No moon found there. Click closer to "
                                         "it, or drag a box around it.")
                return
            if found in self._selected_moons:
                return
            self._selected_moons.append(found)
        self._selected_moons_changed()

    def _clear_selected_moons(self) -> None:
        if self._selected_moons:
            self._selected_moons = []
            self._selected_moons_changed()

    def _selected_moons_changed(self) -> None:
        self._update_select_hint()
        self.refresh_markers()
        # Not a preset edit: selections are kept out of presets.
        self._emit_params_changed_quietly()

    def refresh_markers(self) -> None:
        self.markers_changed.emit(
            [(x, y, self._MARKER_RADIUS) for x, y in self._selected_moons])

    def _on_relative_toggled(self, checked: bool) -> None:
        self.pseudo_relative_brightness.setEnabled(checked)
        if not checked:
            self.pseudo_relative_brightness.setChecked(False)

    def _on_margin_auto_toggled(self, checked: bool) -> None:
        self.planet_margin.setEnabled(not checked)
        if checked:
            self.planet_margin.blockSignals(True)
            self._refresh_auto_margin_display()
            self.planet_margin.blockSignals(False)

    def _refresh_auto_margin_display(self) -> None:
        data = getattr(self, "_input_data", None)
        if data is None:
            return
        from planetary_tools.filters.moon_enhance import auto_planet_margin

        gray = bool(getattr(self, "_input_is_grayscale", False))
        self.planet_margin.setValue(auto_planet_margin(data, gray))

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        p.update({
            "brightness": self.brightness.value(),
            "retain_relative_brightness": self.retain_relative_brightness.isChecked(),
            "pseudo_relative_brightness": (
                self.retain_relative_brightness.isChecked()
                and self.pseudo_relative_brightness.isChecked()
            ),
            "sensitivity": self.sensitivity.value(),
            "radius_scale": self.radius_scale.value(),
            "planet_margin": (
                0.0 if self.margin_auto.isChecked() else self.planet_margin.value()
            ),
            "max_moons": int(self.max_moons.value()),
            "selected_moons": [list(moon) for moon in self._selected_moons],
        })
        return p

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        # Presets have no selections, so choosing one keeps the clicked moons.
        if "selected_moons" in params:
            self._selected_moons = [
                (int(x), int(y)) for x, y in params.get("selected_moons") or ()]
            self._update_select_hint()
            self.refresh_markers()
        spins = (
            (self.brightness, "brightness"),
            (self.sensitivity, "sensitivity"),
            (self.radius_scale, "radius_scale"),
            (self.max_moons, "max_moons"),
        )
        for spin, key in spins:
            spin.blockSignals(True)
            spin.setValue(float(params.get(key, spin.value())))
            spin.blockSignals(False)
        self.retain_relative_brightness.blockSignals(True)
        self.retain_relative_brightness.setChecked(
            bool(params.get("retain_relative_brightness", False))
        )
        self.retain_relative_brightness.blockSignals(False)
        self.pseudo_relative_brightness.blockSignals(True)
        self.pseudo_relative_brightness.setChecked(
            bool(params.get("pseudo_relative_brightness", False))
        )
        self._on_relative_toggled(self.retain_relative_brightness.isChecked())
        self.pseudo_relative_brightness.blockSignals(False)
        margin = float(params.get("planet_margin", 0.0))
        auto = margin <= 0.0
        self.margin_auto.blockSignals(True)
        self.margin_auto.setChecked(auto)
        self.margin_auto.blockSignals(False)
        self.planet_margin.blockSignals(True)
        if auto:
            self._refresh_auto_margin_display()
        else:
            self.planet_margin.setValue(margin)
        self.planet_margin.setEnabled(not auto)
        self.planet_margin.blockSignals(False)

    def set_input_brightness(
        self,
        data: np.ndarray,
        is_grayscale: bool,
        *,
        noise_texture_scale: float | None = None,
        noise_chromatic: bool | None = None,
    ) -> None:
        super().set_input_brightness(
            data,
            is_grayscale,
            noise_texture_scale=noise_texture_scale,
            noise_chromatic=noise_chromatic,
        )
        if self.margin_auto.isChecked():
            self.planet_margin.blockSignals(True)
            self._refresh_auto_margin_display()
            self.planet_margin.blockSignals(False)


class AdaptiveDeconvDialog(_AutoSearchMixin, _FilterDialog):
    filter_id = "adaptive_deconv"
    supports_presets = True
    supports_difference = True
    supports_clamp = True
    _channel_result_heading = ""

    def __init__(self, is_grayscale: bool, parent: QWidget | None = None) -> None:
        self._is_grayscale = is_grayscale
        self._auto_running = False
        super().__init__("Adaptive Deconvolution", parent)

    def _build_filter_params(self) -> None:
        from planetary_tools.filters.adaptive_deconv_auto import (
            auto_adaptive_deconv_channel_params,
            auto_adaptive_deconv_params,
        )

        self._auto_adaptive_deconv_params = auto_adaptive_deconv_params
        self._auto_adaptive_deconv_channel_params = auto_adaptive_deconv_channel_params

        fdef = FILTERS[self.filter_id]
        self.amount = self._add_double(
            "Amount", fdef.default_params["amount"], 0.0, ADAPTIVE_MAX_AMOUNT,
            step=0.1, decimals=1, power=2,
        )
        self.adaptive = QCheckBox("Contrast Adaptive")
        self.adaptive.setToolTip(
            "Increases sharpening in areas of higher contrast."
        )
        self.adaptive.setChecked(fdef.default_params["adaptive"])
        self.adaptive.toggled.connect(lambda _: self.params_changed.emit())
        self._form.addRow(self.adaptive)
        self.luminance = QCheckBox("Luminance (BT.709)")
        self.luminance.setToolTip(
            "Sharpens BT.709 luminance and adds the change back to RGB. "
            "Decreases colour noise but lowers saturation."
        )
        self.luminance.setChecked(
            fdef.default_params["luminance"] and not self._is_grayscale
        )
        self.luminance.setEnabled(not self._is_grayscale)
        self.luminance.toggled.connect(lambda _: self.params_changed.emit())
        self._form.addRow(self.luminance)

        auto_row = QWidget()
        auto_layout = QHBoxLayout(auto_row)
        auto_layout.setContentsMargins(0, 0, 0, 0)
        self.auto_apply = QPushButton("Auto")
        self.auto_apply.setToolTip(
            "Search amount to meet the target noise and contrast "
            "without exceeding either. Stays pressed until a setting is changed "
            "or it is clicked again; while pressed, batch steps search each image."
        )
        auto_layout.addWidget(self.auto_apply)
        auto_layout.addStretch(1)
        self._form.addRow(auto_row)
        self._add_per_channel_option(auto_layout)

        self.target_noise = DoubleSpinBox()
        self.target_noise.setRange(0.0, 20.0)
        self.target_noise.setDecimals(1)
        self.target_noise.setSingleStep(0.1)
        self.target_noise.setValue(float(fdef.default_params.get("target_noise", 3.5)))
        self.target_noise.setToolTip("Maximum peak-normalized noise score to allow.")
        add_spin_row(self._form, "Target noise", self.target_noise)

        self.target_contrast = DoubleSpinBox()
        self.target_contrast.setRange(0.0, 100.0)
        self.target_contrast.setDecimals(0)
        self.target_contrast.setSingleStep(1.0)
        self.target_contrast.setValue(
            float(fdef.default_params.get("target_contrast", 15.0))
        )
        self.target_contrast.setToolTip(
            "Target brightness increase (percent), matched without going over."
        )
        add_spin_row(self._form, "Target contrast", self.target_contrast)
        self._init_auto_button((
            self.amount, self.adaptive, self.luminance,
            self.per_channel, self.target_noise, self.target_contrast,
        ))
        self.per_channel.toggled.connect(lambda _: self.params_changed.emit())

    @staticmethod
    def _format_channel_result(amount) -> str:
        return f"{float(amount):.1f}"

    def _set_amount_spin(self, amount: float) -> None:
        self.amount.blockSignals(True)
        self.amount.setValue(amount)
        self.amount.blockSignals(False)

    def _run_auto_search(self, loaded: bool = False) -> None:
        # Clicking toggled the button; it is pressed only by a completed search.
        # Loaded amounts came from another image, so a cancel releases Auto.
        self._set_auto_selected(False)
        if self._auto_running:
            return
        data = getattr(self, "_input_data", None)
        if data is None:
            return
        is_grayscale = bool(getattr(self, "_input_is_grayscale", False))
        prior = self.amount.value()
        per_channel = self._per_channel_active()

        progress_dlg = QProgressDialog(
            self._progress_label(0 if per_channel else None), "Cancel", 0, 0, self,
        )
        progress_dlg.setWindowTitle("Auto Adaptive Deconvolution")
        progress_dlg.setWindowModality(Qt.WindowModality.WindowModal)
        progress_dlg.setMinimumDuration(0)
        progress_dlg.show()

        class _Cancelled(Exception):
            pass

        from PyQt6.QtWidgets import QApplication

        def progress(amount: float, _noise: float, _contrast: float) -> None:
            self._set_amount_spin(amount)
            QApplication.processEvents()
            if progress_dlg.wasCanceled():
                raise _Cancelled

        def channel_started(index: int) -> None:
            progress_dlg.setLabelText(self._progress_label(index))

        self._auto_running = True
        self.auto_apply.setEnabled(False)
        # The progress window offers Cancel, so no hourglass.
        with cancellable():
            try:
                targets = {
                    "target_noise": self.target_noise.value(),
                    "target_contrast": self.target_contrast.value(),
                    "adaptive": self.adaptive.isChecked(),
                    "progress": progress,
                    "texture_scale": getattr(self, "_noise_texture_scale", None),
                    "chromatic": getattr(self, "_noise_chromatic", None),
                }
                if per_channel:
                    results = self._auto_adaptive_deconv_channel_params(
                        data, channel_started=channel_started, **targets,
                    )
                    # The spin shows green, the channel that dominates luminance.
                    self._set_amount_spin(results[1].amount)
                    self._set_auto_selected(True)
                    self._channel_results = [r.amount for r in results]
                else:
                    result = self._auto_adaptive_deconv_params(
                        data, is_grayscale, luminance=self.luminance.isChecked(), **targets,
                    )
                    self._set_amount_spin(result.amount)
                    self._set_auto_selected(True)
                    self._channel_results = None
            except _Cancelled:
                self._set_amount_spin(prior)
            finally:
                self._auto_running = False
                self.auto_apply.setEnabled(True)
                progress_dlg.close()
                self._show_channel_results()
        # A load's caller updates the preview itself.
        if not loaded:
            self.params_changed.emit()

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        p.update({
            "amount": self.amount.value(),
            "adaptive": self.adaptive.isChecked(),
            "luminance": self.luminance.isChecked(),
            "target_noise": self.target_noise.value(),
            "target_contrast": self.target_contrast.value(),
            "auto": self._auto_selected,
            "per_channel": self.per_channel.isChecked(),
            "channel_amounts": self._saved_channel_results(),
        })
        return p

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        self.amount.blockSignals(True)
        self.adaptive.blockSignals(True)
        self.luminance.blockSignals(True)
        self.target_noise.blockSignals(True)
        self.target_contrast.blockSignals(True)
        self.amount.setValue(params.get("amount", self.amount.value()))
        self.adaptive.setChecked(params.get("adaptive", self.adaptive.isChecked()))
        self.luminance.setChecked(
            params.get("luminance", self.luminance.isChecked())
            and not self._is_grayscale
        )
        self.target_noise.setValue(
            float(params.get("target_noise", self.target_noise.value()))
        )
        self.target_contrast.setValue(
            float(params.get("target_contrast", self.target_contrast.value()))
        )
        self._load_per_channel(params)
        self.amount.blockSignals(False)
        self.adaptive.blockSignals(False)
        self.luminance.blockSignals(False)
        self.target_noise.blockSignals(False)
        self.target_contrast.blockSignals(False)
        self._restore_auto(params)


class WienerDeconvDialog(_FilterDialog):
    filter_id = "wiener_deconv"
    supports_presets = True
    supports_difference = True
    supports_clamp = True

    def __init__(self, is_grayscale: bool, parent: QWidget | None = None) -> None:
        self._is_grayscale = is_grayscale
        super().__init__("Wiener Deconvolution", parent)

    def _build_filter_params(self) -> None:
        fdef = FILTERS[self.filter_id]
        self.amount = self._add_double(
            "Amount", fdef.default_params["amount"], 0.0, 200.0, step=0.1, decimals=1,
            power=2,
        )
        self.adaptive = QCheckBox("Contrast Adaptive")
        self.adaptive.setToolTip(
            "Reduces the filter effect in areas of higher contrast "
            "(opposite of adaptive deconvolution)."
        )
        self.adaptive.setChecked(fdef.default_params["adaptive"])
        self.adaptive.toggled.connect(lambda _: self.params_changed.emit())
        self._form.addRow(self.adaptive)
        self.oklab = QCheckBox("OKLab luminance")
        self.oklab.setToolTip(
            "Filters on the luminance layer, reducing colour noise but "
            "leaving chroma detail unchanged."
        )
        self.oklab.setChecked(fdef.default_params["oklab"] and not self._is_grayscale)
        self.oklab.setEnabled(not self._is_grayscale)
        self.oklab.toggled.connect(lambda _: self.params_changed.emit())
        self._form.addRow(self.oklab)

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        p.update({
            "amount": self.amount.value(),
            "adaptive": self.adaptive.isChecked(),
            "oklab": self.oklab.isChecked(),
        })
        return p

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        self.amount.blockSignals(True)
        self.adaptive.blockSignals(True)
        self.oklab.blockSignals(True)
        self.amount.setValue(params.get("amount", self.amount.value()))
        self.adaptive.setChecked(params.get("adaptive", self.adaptive.isChecked()))
        self.oklab.setChecked(
            params.get("oklab", self.oklab.isChecked()) and not self._is_grayscale
        )
        self.amount.blockSignals(False)
        self.adaptive.blockSignals(False)
        self.oklab.blockSignals(False)


class DeglowDialog(_FilterDialog):
    filter_id = "deglow"
    supports_presets = True
    supports_difference = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Deglow", parent)
        self.set_help_text(
            "Reduces diffuse sky glow while protecting the bright disk and rings. "
            "Lower Protect above or increase Protection margin to protect more of "
            "the subject. Glow scale follows the diffuse halo. "
            "Blackpoint compensation applies a perceptual Value curve after glow removal: "
            "Corner (Min, 0), Smooth (Max, Max), on the Curves 0–100% scale. "
            "Toggle Preview on canvas to compare with the original."
        )

    def _build_filter_params(self) -> None:
        self._deglow_spins = {}
        self.blackpoint_compensation = QCheckBox('Blackpoint compensation')
        self.blackpoint_compensation.setChecked(True)
        self.blackpoint_compensation.setToolTip(
            'Apply the blackpoint curve to the whole image after glow removal, even when Amount is zero.')
        for key, label, lo, hi, decimals, suffix, tip in DEGLOW_CONTROLS:
            if key == 'blackpoint_min':
                self._form.addRow(self.blackpoint_compensation)
            spin = self._add_double(label, FILTERS[self.filter_id].default_params[key],
                                    lo, hi, step=0.1 if key.startswith('blackpoint_') else 1.0,
                                    decimals=decimals, **_deglow_slider(key))
            spin.setSuffix(suffix)
            spin.setToolTip(tip)
            spin.setKeyboardTracking(False)
            self._deglow_spins[key] = spin
        self.blackpoint_compensation.toggled.connect(self._sync_blackpoint_controls)
        self.blackpoint_compensation.toggled.connect(lambda _: self.params_changed.emit())
        for key in ('blackpoint_min', 'blackpoint_max'):
            self._deglow_spins[key].valueChanged.connect(self._sync_blackpoint_controls)
        self._sync_blackpoint_controls()

    def _sync_blackpoint_controls(self, *_) -> None:
        minimum = self._deglow_spins['blackpoint_min']
        maximum = self._deglow_spins['blackpoint_max']
        minimum.setMaximum(maximum.value() - 0.1)
        maximum.setMinimum(minimum.value() + 0.1)
        for spin in (minimum, maximum):
            spin.setEnabled(self.blackpoint_compensation.isChecked())

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        params.update({key: spin.value() for key, spin in self._deglow_spins.items()})
        params['blackpoint_compensation'] = self.blackpoint_compensation.isChecked()
        return params

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        for spin in self._deglow_spins.values():
            spin.blockSignals(True)
        # Release the previous pair's limits before loading another preset.
        self._deglow_spins['blackpoint_min'].setMaximum(99.9)
        self._deglow_spins['blackpoint_max'].setMinimum(0.1)
        for key, spin in self._deglow_spins.items():
            spin.setValue(float(params.get(key, FILTERS[self.filter_id].default_params[key])))
        self.blackpoint_compensation.blockSignals(True)
        self.blackpoint_compensation.setChecked(bool(params.get('blackpoint_compensation', True)))
        self.blackpoint_compensation.blockSignals(False)
        self._sync_blackpoint_controls()
        for spin in self._deglow_spins.values():
            spin.blockSignals(False)


class StretchContrastDialog(_FilterDialog):
    """Stretch Contrast OKLab — preview only, no presets or clamp."""

    filter_id = "stretch_contrast"
    supports_presets = False
    supports_clamp = False

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Stretch Contrast OKLab", parent)

    def _build_filter_params(self) -> None:
        fdef = FILTERS[self.filter_id]
        self.amount = DoubleSpinBox()
        self.amount.setRange(0.0, 100.0)
        self.amount.setDecimals(0)
        self.amount.setSingleStep(1.0)
        self.amount.setSuffix(" %")
        self.amount.setValue(float(fdef.default_params.get("amount", 100.0)))
        self.amount.setToolTip(
            "Peak level to stretch to. 100% stretches luminance to the full "
            "range; lower values stretch or contract the image to that peak; "
            "0% is black."
        )
        self.amount.valueChanged.connect(lambda _: self.params_changed.emit())
        add_spin_row(self._form, "Stretch to", self.amount)

        self.set_help_text(
            "Stretches OKLab luminance using proportional RGB scaling so the "
            "peak lands at the chosen level: 100% is the full range; lower "
            "values contract the image to that peak."
        )

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        p["amount"] = self.amount.value()
        return p

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        self.amount.blockSignals(True)
        self.amount.setValue(float(params.get("amount", 100.0)))
        self.amount.blockSignals(False)


class SaturationVibranceDialog(_FilterDialog):
    """OKLab saturation and vibrance with preset save/load."""

    filter_id = "saturation_vibrance"
    supports_presets = True
    supports_clamp = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Saturation & Vibrance", parent)

    def _build_filter_params(self) -> None:
        fdef = FILTERS[self.filter_id]
        self.saturation = self._add_double(
            "Saturation",
            fdef.default_params["saturation"],
            0.0,
            10.0,
            step=0.05,
            decimals=2,
            **_NEUTRAL_AT_ONE,
        )
        self.saturation.setToolTip("1.00 = 100% saturation (no change).")
        self.vibrance = self._add_double(
            "Vibrance",
            fdef.default_params["vibrance"],
            0.0,
            10.0,
            step=0.05,
            decimals=2,
            **_NEUTRAL_AT_ONE,
        )
        self.vibrance.setToolTip(
            "1.00 = 100% vibrance (no change). Boosts low-chroma areas more than "
            "already-saturated colours."
        )
        self.set_help_text(
            "Adjusts chroma in OKLab. 1.00 on each control leaves the image unchanged."
        )

        reset_btn = QPushButton("Reset")
        reset_btn.setToolTip("Reset saturation and vibrance to 1.00 (no change).")
        reset_btn.clicked.connect(self._reset_defaults)
        self._form.addRow(reset_btn)

    def _reset_defaults(self) -> None:
        self.set_params(FILTERS[self.filter_id].default_params)
        self.params_changed.emit()
        self.preview_now.emit()

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        p.update({
            "saturation": self.saturation.value(),
            "vibrance": self.vibrance.value(),
        })
        return p

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        self.saturation.blockSignals(True)
        self.vibrance.blockSignals(True)
        self.saturation.setValue(params.get("saturation", self.saturation.value()))
        self.vibrance.setValue(params.get("vibrance", self.vibrance.value()))
        self.saturation.blockSignals(False)
        self.vibrance.blockSignals(False)


def _make_levels_clamp_box(checked: bool = True) -> QCheckBox:
    box = QCheckBox("Clamp to 100%")
    box.setChecked(checked)
    box.setToolTip(
        "Limit highlights during Levels adjustments. Disable to retain values "
        "above 100% for further processing."
    )
    return box


class LevelsDialog(_FilterDialog):
    """Per-channel input/output levels with preset save/load."""

    filter_id = "levels"
    supports_presets = True
    supports_clamp = False
    supports_channel_readouts = True

    def __init__(self, parent: QWidget | None = None) -> None:
        self._channel_params = default_levels_params()
        self._loading_channel = False
        self._editing_channel = "L"
        self._input_data: np.ndarray | None = None
        self._is_grayscale = False
        super().__init__("Levels", parent)
        self._form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint,
        )

    def _build_filter_params(self) -> None:
        self._channel_combo = QComboBox()
        for ch in LEVEL_CHANNELS:
            self._channel_combo.addItem(_LEVEL_CHANNEL_LABELS[ch], ch)
        self._channel_combo.currentIndexChanged.connect(self._on_channel_changed)
        ch_row = QWidget()
        ch_layout = QHBoxLayout(ch_row)
        ch_layout.setContentsMargins(0, 0, 0, 0)
        ch_layout.addWidget(self._channel_combo, stretch=1)
        stretch_btn = QPushButton("Stretch")
        stretch_btn.setToolTip(
            "Set this channel's input maximum to its peak value."
        )
        stretch_btn.clicked.connect(self._stretch_channel)
        ch_layout.addWidget(stretch_btn)
        self._form.addRow("Channel", ch_row)

        in_row, self._in_min, self._in_max = _make_level_pct_pair_row(
            0.0, 100.0, on_change=self._on_level_spin_changed,
        )
        for spin in (self._in_min, self._in_max):
            # Each limit moves the other, so part of a typed number must not count.
            spin.setKeyboardTracking(False)
        self._in_min.setToolTip("Input minimum")
        self._in_max.setToolTip("Input maximum")
        self._form.addRow("Input", in_row)

        self._gamma = DoubleSpinBox()
        self._gamma.setRange(0.10, 10.0)
        self._gamma.setDecimals(2)
        self._gamma.setSingleStep(0.05)
        self._gamma.setValue(1.0)
        self._gamma.valueChanged.connect(lambda _: self._on_level_spin_changed())
        add_spin_row(self._form, "Gamma", self._gamma, **_NEUTRAL_AT_ONE)
        self._gamma.setToolTip("1.00 = no midtone change. Values above 1 brighten midtones.")

        out_row, self._out_min, self._out_max = _make_level_pct_pair_row(
            0.0, 100.0, on_change=self._on_level_spin_changed,
        )
        self._out_min.setToolTip("Output minimum")
        self._out_max.setToolTip("Output maximum")
        self._form.addRow("Output", out_row)

        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        auto_balance = QPushButton("Auto Balance")
        auto_balance.setToolTip(
            "Set RGB input levels from 2% / 98% histogram percentiles "
            "(GIMP Auto Input Levels), then set RGB output maximum to the "
            "highest input maximum. Luminance is not changed."
        )
        auto_balance.clicked.connect(self._auto_balance)
        reset_ch = QPushButton("Reset")
        reset_ch.setToolTip("Reset the selected channel")
        reset_ch.clicked.connect(self._reset_channel)
        reset_all = QPushButton("Reset all")
        reset_all.clicked.connect(self._reset_all)
        layout.addWidget(auto_balance)
        layout.addWidget(reset_ch)
        layout.addWidget(reset_all)
        self._form.addRow(row)

        self._clamp_high = _make_levels_clamp_box()
        self._clamp_high.toggled.connect(lambda _: self.params_changed.emit())
        self._form.addRow(self._clamp_high)

        self.set_help_text(
            "Luminance uses OKLab L as the brightness measure, applied by "
            "scaling RGB like Stretch Contrast OKLab. RGB matches GIMP "
            "perceptual gamma (sRGB-encoded); output is applied before input."
        )
        self._load_channel_into_spins(self._current_channel())

    def _current_channel(self) -> str:
        data = self._channel_combo.currentData()
        return str(data) if data is not None else "L"

    def _selected_readout_channel(self) -> str | None:
        channel = self._current_channel()
        return _LEVEL_CHANNEL_LABELS[channel] if channel in ("R", "G", "B") else None

    def _on_channel_changed(self) -> None:
        if self._loading_channel:
            return
        new_ch = self._current_channel()
        if new_ch != self._editing_channel:
            self._store_spins_in_channel(self._editing_channel)
            self._editing_channel = new_ch
        self._load_channel_into_spins(new_ch)
        self._refresh_channel_readouts()

    def _on_level_spin_changed(self) -> None:
        if self._loading_channel:
            return
        step = self._in_min.singleStep()
        if self._in_min.value() >= self._in_max.value():
            self._loading_channel = True
            try:
                if self.sender() is self._in_max:
                    val = max(0.0, self._in_max.value() - step)
                    self._in_min.setValue(val)
                    if self._in_max.value() <= self._in_min.value():
                        self._in_max.setValue(min(100.0, self._in_min.value() + step))
                else:
                    val = min(100.0, self._in_min.value() + step)
                    self._in_max.setValue(val)
                    if self._in_min.value() >= self._in_max.value():
                        self._in_min.setValue(max(0.0, self._in_max.value() - step))
            finally:
                self._loading_channel = False
        self._store_spins_in_channel(self._editing_channel)
        self.params_changed.emit()

    def _accept(self) -> None:
        # OK may not take the focus, which would otherwise enter a typed limit.
        self._in_min.interpretText()
        self._in_max.interpretText()
        super()._accept()

    def _store_spins_in_channel(self, channel: str) -> None:
        self._channel_params[channel] = {
            "in_min": self._in_min.value() / 100.0,
            "in_max": self._in_max.value() / 100.0,
            "gamma": self._gamma.value(),
            "out_min": self._out_min.value() / 100.0,
            "out_max": self._out_max.value() / 100.0,
        }

    def _level_spins(self) -> tuple[QDoubleSpinBox, ...]:
        return (self._in_min, self._in_max, self._gamma, self._out_min, self._out_max)

    def _load_channel_into_spins(self, channel: str) -> None:
        levels = self._channel_params[channel]
        self._loading_channel = True
        for spin in self._level_spins():
            spin.blockSignals(True)
        self._in_min.setValue(levels["in_min"] * 100.0)
        self._in_max.setValue(levels["in_max"] * 100.0)
        self._gamma.setValue(levels["gamma"])
        self._out_min.setValue(levels["out_min"] * 100.0)
        self._out_max.setValue(levels["out_max"] * 100.0)
        for spin in self._level_spins():
            spin.blockSignals(False)
        self._loading_channel = False

    def _notify_params_changed(self, *, immediate: bool = False) -> None:
        self._store_spins_in_channel(self._editing_channel)
        self.params_changed.emit()
        if immediate:
            self.preview_now.emit()

    def _reset_channel(self) -> None:
        ch = self._editing_channel
        self._channel_params[ch] = identity_levels()
        self._load_channel_into_spins(ch)
        self._notify_params_changed(immediate=True)

    def _reset_all(self) -> None:
        self._channel_params = default_levels_params()
        self._load_channel_into_spins(self._editing_channel)
        self._notify_params_changed(immediate=True)

    def set_input_brightness(
        self,
        data: np.ndarray,
        is_grayscale: bool,
        *,
        noise_texture_scale: float | None = None,
        noise_chromatic: bool | None = None,
    ) -> None:
        super().set_input_brightness(
            data,
            is_grayscale,
            noise_texture_scale=noise_texture_scale,
            noise_chromatic=noise_chromatic,
        )
        self._input_data = np.asarray(data, dtype=np.float32)
        self._is_grayscale = is_grayscale

    def _stretch_channel(self) -> None:
        if self._input_data is None:
            return
        self._store_spins_in_channel(self._editing_channel)
        ch = self._editing_channel
        peak = channel_input_peak(self._input_data, ch)
        if peak < 1e-6:
            peak = 1.0
        self._channel_params[ch]["in_max"] = peak
        self._load_channel_into_spins(ch)
        self._notify_params_changed(immediate=True)

    def _auto_balance(self) -> None:
        if self._input_data is None:
            return
        self._store_spins_in_channel(self._editing_channel)
        lum = dict(self._channel_params["L"])
        with busy_cursor():
            balanced = auto_balance_levels(
                self._input_data,
                is_grayscale=self._is_grayscale,
            )
        balanced["L"] = lum
        self._channel_params = balanced
        self._load_channel_into_spins(self._editing_channel)
        self._notify_params_changed(immediate=True)

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        self._store_spins_in_channel(self._editing_channel)
        p[CLAMP_PARAM] = self._clamp_high.isChecked()
        p["channels"] = {
            ch: dict(self._channel_params[ch]) for ch in LEVEL_CHANNELS
        }
        return p

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        self._channel_params = normalize_levels_params(params)
        self._clamp_high.blockSignals(True)
        self._clamp_high.setChecked(bool(params.get(CLAMP_PARAM, True)))
        self._clamp_high.blockSignals(False)
        self._editing_channel = self._current_channel()
        self._load_channel_into_spins(self._editing_channel)


class MergeWaveletDetailDialog(_FilterDialog):
    """Merge fine wavelet detail from a secondary (NIR) image into the main image."""

    filter_id = "merge_wavelet_detail"
    supports_presets = False
    supports_clamp = True

    def __init__(
        self,
        secondary_path: str,
        secondary_data: np.ndarray,
        parent: QWidget | None = None,
    ) -> None:
        self._secondary_path = secondary_path
        self._secondary_data = secondary_data
        super().__init__("Merge Wavelet Detail", parent)

    def _build_filter_params(self) -> None:
        name = os.path.basename(self._secondary_path) if self._secondary_path else "(none)"
        lbl = QLabel(name)
        lbl.setWordWrap(True)
        self._form.addRow("Secondary:", lbl)

        self._scales_spin = SpinBox()
        self._scales_spin.setRange(0, 4)
        self._scales_spin.setValue(3)
        self._scales_spin.setToolTip(
            "Number of finest wavelet scales to take from the secondary image.\n"
            "0 = none (main image unchanged, for comparison),\n"
            "1 = fine only, 2 = fine + medium, 3 = fine + medium + coarse (default),\n"
            "4 = all four scales including the coarsest detail band."
        )
        self._scales_spin.valueChanged.connect(lambda _: self.params_changed.emit())
        add_spin_row(self._form, "Scales:", self._scales_spin)

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        p.update({
            "n_secondary_scales": self._scales_spin.value(),
            "secondary_data": self._secondary_data,
        })
        return p


class ExtractComponentDialog(_FilterDialog):
    """Extract one greyscale colour component or invert the full image."""

    filter_id = ""
    supports_presets = False
    supports_clamp = False

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Extract Component", parent)

    def _build_filter_params(self) -> None:
        from planetary_tools.filters.extract_component import (
            COMPONENT_LABELS,
            COMPONENT_ORDER,
        )

        descriptions = {
            "luminance": "Extract BT.709 luminance as greyscale.\n"
                         "Weights linear RGB by its contribution to brightness.",
            "oklab_l": "Extract OKLab lightness (L) as greyscale.\n"
                       "Represents perceptual lightness rather than a single RGB channel.",
            "average": "Extract the average of red, green and blue as greyscale.\n"
                       "Each channel contributes equally: (R + G + B) / 3.",
            "red": "Extract the red channel as greyscale.",
            "green": "Extract the green channel as greyscale.",
            "blue": "Extract the blue channel as greyscale.",
            "cyan": "Extract cyan as greyscale.\n"
                    "Average of green and blue: (G + B) / 2.",
            "magenta": "Extract magenta as greyscale.\n"
                       "Average of red and blue: (R + B) / 2.",
            "yellow": "Extract yellow as greyscale.\n"
                      "Average of red and green: (R + G) / 2.",
            "invert": "Invert the whole image, preserving colour channels.\n"
                      "Black becomes white and white becomes black.",
        }
        self.component = QComboBox()
        for index, key in enumerate(COMPONENT_ORDER):
            self.component.addItem(COMPONENT_LABELS[key], key)
            self.component.setItemData(index, descriptions[key], Qt.ItemDataRole.ToolTipRole)
        self.component.currentIndexChanged.connect(self._update_component_help)
        self.component.currentIndexChanged.connect(lambda _: self.params_changed.emit())
        self._update_component_help()
        self._form.addRow("Component", self.component)

    def _update_component_help(self) -> None:
        self.component.setToolTip(str(self.component.currentData(Qt.ItemDataRole.ToolTipRole)))

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        p["component"] = str(self.component.currentData() or "luminance")
        return p

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        key = str(params.get("component", "luminance"))
        idx = self.component.findData(key)
        if idx < 0:
            idx = 0
        self.component.blockSignals(True)
        self.component.setCurrentIndex(idx)
        self.component.blockSignals(False)
        self._update_component_help()

    def build_filter_func(self) -> FilterFunc:
        from planetary_tools.filters.extract_component import extract_component

        component = str(self.component.currentData() or "luminance")

        def func(data: np.ndarray, is_grayscale: bool) -> np.ndarray:
            return extract_component(data, is_grayscale, component)

        return func


class ColourMatrixDialog(_FilterDialog):
    """3×3 colour correction matrix with preset save/load."""

    filter_id = "colour_matrix"
    supports_presets = True
    supports_clamp = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Colour Correction Matrix", parent)

    def _build_filter_params(self) -> None:
        fdef = FILTERS[self.filter_id]
        matrix = fdef.default_params["matrix"]
        panel, self._matrix_widgets = _make_matrix_grid(
            matrix,
            on_change=lambda: self.params_changed.emit(),
        )
        self._form.addRow(QLabel("Matrix (linear RGB):"))
        self._form.addRow(panel)

        reset_btn = QPushButton("Reset to identity")
        reset_btn.clicked.connect(self._reset_identity)
        self._form.addRow(reset_btn)

    def _reset_identity(self) -> None:
        _set_matrix_widgets(self._matrix_widgets, IDENTITY_MATRIX)
        self.params_changed.emit()

    def get_params(self) -> dict[str, Any]:
        p = super().get_params()
        p["matrix"] = _matrix_from_widgets(self._matrix_widgets)
        return p

    def set_params(self, params: dict[str, Any]) -> None:
        super().set_params(params)
        matrix = params.get("matrix", IDENTITY_MATRIX)
        _set_matrix_widgets(self._matrix_widgets, matrix)


# class InstantFilterDialog(_FilterDialog):
#     """Dialog for parameterless Colour filters (e.g. OKLab Luminance)."""
#
#     supports_presets = False
#     supports_clamp = False
#
#     def __init__(self, title: str, filter_id: str, parent: QWidget | None = None) -> None:
#         self.filter_id = filter_id
#         super().__init__(title, parent)
#
#     def _build_filter_params(self) -> None:
#         self._form.addRow(QLabel("This filter has no adjustable parameters."))


def _apply_params_to_batch_widgets(
    filter_id: str,
    widgets: dict[str, Any],
    params: dict[str, Any],
    defaults: dict[str, Any],
) -> None:
    """Push a params dict into widgets built by ``edit_filter_params``."""
    merged = {**defaults, **(params or {})}

    if filter_id == 'deglow':
        for key, lo, hi in (('blackpoint_min', 0., 99.9), ('blackpoint_max', .1, 100.)):
            spin = widgets[key]
            spin.blockSignals(True)
            spin.setRange(lo, hi)
            spin.blockSignals(False)

    if "_levels_channels" in widgets:
        channel_data = widgets["_levels_channels"]
        normalized = normalize_levels_params(merged)
        for ch in LEVEL_CHANNELS:
            channel_data[ch] = dict(normalized[ch])
        if "_levels_reload" in widgets:
            widgets["_levels_reload"]()

    for key, widget in widgets.items():
        if key.startswith("_") or key.startswith("_levels"):
            continue
        if key not in merged:
            continue
        value = merged[key]
        if key == "matrix":
            _set_matrix_widgets(widget, value)
        elif isinstance(widget, QDoubleSpinBox):
            widget.blockSignals(True)
            widget.setValue(float(value))
            widget.blockSignals(False)
        elif isinstance(widget, QCheckBox):
            widget.blockSignals(True)
            widget.setChecked(bool(value))
            widget.blockSignals(False)
        elif isinstance(widget, QComboBox):
            index = widget.findData(value)
            widget.blockSignals(True)
            widget.setCurrentIndex(index if index >= 0 else widget.findData(defaults[key]))
            widget.blockSignals(False)

    # Refresh auto/manual enable state (or scale aspect linking) after a preset.
    sync_auto = widgets.get("_sync_auto")
    if callable(sync_auto):
        if "auto" in widgets:
            sync_auto(bool(widgets["auto"].isChecked()))
        else:
            sync_auto()
    sync_relative = widgets.get("_sync_relative")
    if callable(sync_relative):
        sync_relative(widgets["retain_relative_brightness"].isChecked())


def _step_per_channel_box(params: dict[str, Any], is_grayscale: bool) -> QCheckBox:
    box = QCheckBox("Each RGB channel")
    box.setToolTip(
        "With Auto, search red, green and blue separately for each image, "
        "giving each channel its own amounts. Not available with Luminance, "
        "which sharpens one channel."
    )
    box.setChecked(bool(params.get("per_channel", False)) and not is_grayscale)
    return box


def _link_step_per_channel(widgets: dict[str, Any], auto: bool) -> None:
    """Keep Luminance and Each RGB channel from both being ticked."""
    luminance, per_channel = widgets["luminance"], widgets["per_channel"]
    if luminance.isChecked() and per_channel.isChecked():
        # Auto searches each channel, ignoring Luminance, so keep that.
        (luminance if auto else per_channel).setChecked(False)
    luminance.toggled.connect(lambda checked: checked and per_channel.setChecked(False))


def _sync_step_per_channel(widgets: dict[str, Any], auto: bool, is_grayscale: bool) -> None:
    widgets["per_channel"].setEnabled(
        auto and not is_grayscale and not widgets["luminance"].isChecked()
    )
    widgets["luminance"].setEnabled(
        not is_grayscale and not (auto and widgets["per_channel"].isChecked())
    )


def edit_filter_params(
    filter_id: str,
    params: dict[str, Any],
    is_grayscale: bool,
    parent: QWidget | None = None,
    *,
    preset_name: str | None = None,
) -> tuple[dict[str, Any], str | None] | None:
    """Small modal editor for batch pipeline step parameters.

    Returns ``(params, preset_name)`` on accept, or ``None`` on cancel.
    ``preset_name`` is the selected saved preset, or ``None`` if parameters
    were hand-edited away from a named preset.
    """
    if filter_id == "curves":
        from planetary_tools.ui.curves_dialog import edit_curves_params
        return edit_curves_params(params, is_grayscale, parent, preset_name)
    fdef = FILTERS[filter_id]
    dlg = QDialog(parent)
    dlg.setWindowTitle(fdef.label)
    dlg.setWindowFlags(
        Qt.WindowType.Tool
        | Qt.WindowType.WindowTitleHint
        | Qt.WindowType.WindowCloseButtonHint
    )
    dlg.setMinimumWidth(FILTER_PANEL_WIDTH)
    layout = QVBoxLayout(dlg)
    form = QFormLayout()
    layout.addLayout(form)
    widgets: dict[str, Any] = {}

    presets = ensure_builtin_presets(filter_id, fdef.default_params)
    selected_preset: list[str | None] = [
        preset_name if preset_name in presets else None
    ]
    suppress_dirty = [False]

    preset_row = QWidget()
    preset_layout = QHBoxLayout(preset_row)
    preset_layout.setContentsMargins(0, 0, 0, 0)
    preset_layout.addWidget(QLabel("Preset:"))
    preset_combo = QComboBox()
    preset_combo.addItem(_PRESET_NONE)
    for name in sorted(presets.keys()):
        preset_combo.addItem(name)
    if selected_preset[0] is not None:
        idx = preset_combo.findText(selected_preset[0])
        if idx >= 0:
            preset_combo.setCurrentIndex(idx)
    else:
        preset_combo.setCurrentIndex(0)
    preset_layout.addWidget(preset_combo, stretch=1)
    layout.insertWidget(0, preset_row)

    if filter_id == "wavelet_sharpen":
        for key in ("fine", "medium", "coarse", "chunky"):
            spin = DoubleSpinBox()
            spin.setRange(0.0, 300.0)
            spin.setValue(params.get(key, fdef.default_params.get(key, 0.0)))
            add_spin_row(form, key.capitalize(), spin, power=2, step=0.1)
            widgets[key] = spin
        luminance = QCheckBox("Luminance (BT.709)")
        luminance.setToolTip(
            "Sharpens BT.709 luminance and adds the change back to RGB. "
            "Decreases colour noise but lowers saturation."
        )
        luminance.setChecked(
            bool(params.get("luminance", fdef.default_params.get("luminance", False)))
            and not is_grayscale
        )
        luminance.setEnabled(not is_grayscale)
        form.addRow(luminance)
        widgets["luminance"] = luminance
        auto_box = QCheckBox("Auto")
        auto_box.setToolTip(
            "Per image, search fine/medium/coarse/chunky to meet the noise and "
            "contrast targets without exceeding either. Manual amounts are ignored."
        )
        auto_box.setChecked(bool(params.get("auto", fdef.default_params.get("auto", False))))
        form.addRow(auto_box)
        widgets["auto"] = auto_box
        per_channel = _step_per_channel_box(params, is_grayscale)
        form.addRow(per_channel)
        widgets["per_channel"] = per_channel
        target_noise = DoubleSpinBox()
        target_noise.setRange(0.0, 20.0)
        target_noise.setDecimals(1)
        target_noise.setSingleStep(0.1)
        target_noise.setValue(
            float(params.get("target_noise", fdef.default_params.get("target_noise", 3.0)))
        )
        add_spin_row(form, "Target noise", target_noise)
        widgets["target_noise"] = target_noise
        target_contrast = DoubleSpinBox()
        target_contrast.setRange(0.0, 100.0)
        target_contrast.setDecimals(0)
        target_contrast.setSingleStep(1.0)
        target_contrast.setValue(
            float(
                params.get(
                    "target_contrast",
                    fdef.default_params.get("target_contrast", 15.0),
                )
            )
        )
        add_spin_row(form, "Target contrast", target_contrast)
        widgets["target_contrast"] = target_contrast

        def _sync_wavelet_auto(checked: bool) -> None:
            for key in ("fine", "medium", "coarse", "chunky"):
                widgets[key].setEnabled(not checked)
            widgets["target_noise"].setEnabled(checked)
            widgets["target_contrast"].setEnabled(checked)
            _sync_step_per_channel(widgets, checked, is_grayscale)

        auto_box.toggled.connect(_sync_wavelet_auto)
        per_channel.toggled.connect(lambda _: _sync_wavelet_auto(auto_box.isChecked()))
        _link_step_per_channel(widgets, auto_box.isChecked())
        luminance.toggled.connect(lambda _: _sync_wavelet_auto(auto_box.isChecked()))
        _sync_wavelet_auto(auto_box.isChecked())
        widgets["_sync_auto"] = _sync_wavelet_auto
    elif filter_id == "fft_denoise":
        from planetary_tools.filters.fft_denoise import MAX_FEATHER, MIN_START
        for key, label, lo, hi in (("start", "Start (% Nyquist)", MIN_START, 141.4),
                                   ("feather", "Feather width (%)", .5, MAX_FEATHER),
                                   ("curve", "Curve", -5., 5.)):
            spin = DoubleSpinBox()
            spin.setRange(lo, hi)
            spin.setDecimals(1)
            spin.setKeyboardTracking(False)
            spin.setValue(params.get(key, fdef.default_params[key]))
            add_spin_row(form, label, spin, step=0.1 if key == "curve" else 1.0)
            widgets[key] = spin
        auto_box = QCheckBox("Auto")
        auto_box.setToolTip("Choose a new denoise curve for each image, after preceding batch steps.")
        auto_box.setChecked(bool(params.get("auto", False)))
        form.addRow(auto_box)
        widgets["auto"] = auto_box

        def _sync_fft_auto(checked):
            for key in ("start", "feather", "curve"):
                widgets[key].setEnabled(not checked)

        auto_box.toggled.connect(_sync_fft_auto)
        _sync_fft_auto(auto_box.isChecked())
        widgets["_sync_auto"] = _sync_fft_auto
    elif filter_id == "wavelet_denoise":
        for key in ("fine", "medium", "coarse"):
            spin = DoubleSpinBox()
            spin.setRange(0.0, 20.0)
            spin.setValue(params.get(key, fdef.default_params[key]))
            add_spin_row(form, key.capitalize(), spin, step=0.1)
            widgets[key] = spin
    elif filter_id == "adaptive_deconv":
        amount = DoubleSpinBox()
        amount.setRange(0.0, ADAPTIVE_MAX_AMOUNT)
        amount.setDecimals(1)
        amount.setSingleStep(0.1)
        amount.setValue(params.get("amount", fdef.default_params["amount"]))
        add_spin_row(form, "Amount", amount, power=2)
        widgets["amount"] = amount
        adaptive = QCheckBox("Contrast Adaptive")
        adaptive.setToolTip(
            "Increases sharpening in areas of higher contrast."
        )
        adaptive.setChecked(params.get("adaptive", fdef.default_params["adaptive"]))
        form.addRow(adaptive)
        widgets["adaptive"] = adaptive
        luminance = QCheckBox("Luminance (BT.709)")
        luminance.setToolTip(
            "Sharpens BT.709 luminance and adds the change back to RGB. "
            "Decreases colour noise but lowers saturation."
        )
        luminance.setChecked(
            params.get("luminance", fdef.default_params["luminance"]) and not is_grayscale
        )
        luminance.setEnabled(not is_grayscale)
        form.addRow(luminance)
        widgets["luminance"] = luminance
        auto_box = QCheckBox("Auto")
        auto_box.setToolTip(
            "Per image, search amount to meet the noise and contrast "
            "targets without exceeding either. Manual amount is ignored."
        )
        auto_box.setChecked(bool(params.get("auto", fdef.default_params.get("auto", False))))
        form.addRow(auto_box)
        widgets["auto"] = auto_box
        per_channel = _step_per_channel_box(params, is_grayscale)
        form.addRow(per_channel)
        widgets["per_channel"] = per_channel
        target_noise = DoubleSpinBox()
        target_noise.setRange(0.0, 20.0)
        target_noise.setDecimals(1)
        target_noise.setSingleStep(0.1)
        target_noise.setValue(
            float(params.get("target_noise", fdef.default_params.get("target_noise", 3.5)))
        )
        add_spin_row(form, "Target noise", target_noise)
        widgets["target_noise"] = target_noise
        target_contrast = DoubleSpinBox()
        target_contrast.setRange(0.0, 100.0)
        target_contrast.setDecimals(0)
        target_contrast.setSingleStep(1.0)
        target_contrast.setValue(
            float(
                params.get(
                    "target_contrast",
                    fdef.default_params.get("target_contrast", 15.0),
                )
            )
        )
        add_spin_row(form, "Target contrast", target_contrast)
        widgets["target_contrast"] = target_contrast

        def _sync_deconv_auto(checked: bool) -> None:
            widgets["amount"].setEnabled(not checked)
            widgets["target_noise"].setEnabled(checked)
            widgets["target_contrast"].setEnabled(checked)
            _sync_step_per_channel(widgets, checked, is_grayscale)

        auto_box.toggled.connect(_sync_deconv_auto)
        per_channel.toggled.connect(lambda _: _sync_deconv_auto(auto_box.isChecked()))
        _link_step_per_channel(widgets, auto_box.isChecked())
        luminance.toggled.connect(lambda _: _sync_deconv_auto(auto_box.isChecked()))
        _sync_deconv_auto(auto_box.isChecked())
        widgets["_sync_auto"] = _sync_deconv_auto
    elif filter_id == "wiener_deconv":
        amount = DoubleSpinBox()
        amount.setRange(0.0, 200.0)
        amount.setDecimals(1)
        amount.setSingleStep(0.1)
        amount.setValue(params.get("amount", fdef.default_params["amount"]))
        add_spin_row(form, "Amount", amount, power=2)
        widgets["amount"] = amount
        adaptive = QCheckBox("Contrast Adaptive")
        adaptive.setToolTip(
            "Reduces the filter effect in areas of higher contrast "
            "(opposite of adaptive deconvolution)."
        )
        adaptive.setChecked(params.get("adaptive", fdef.default_params["adaptive"]))
        form.addRow(adaptive)
        widgets["adaptive"] = adaptive
        oklab = QCheckBox("OKLab luminance")
        oklab.setToolTip(
            "Filters on the luminance layer, reducing colour noise but "
            "leaving chroma detail unchanged."
        )
        oklab.setChecked(params.get("oklab", fdef.default_params["oklab"]) and not is_grayscale)
        oklab.setEnabled(not is_grayscale)
        form.addRow(oklab)
        widgets["oklab"] = oklab
    elif filter_id == "stretch_contrast":
        amount = DoubleSpinBox()
        amount.setRange(0.0, 100.0)
        amount.setDecimals(0)
        amount.setSingleStep(1.0)
        amount.setSuffix(" %")
        amount.setValue(
            float(params.get("amount", fdef.default_params.get("amount", 100.0)))
        )
        add_spin_row(form, "Stretch to", amount)
        widgets["amount"] = amount
    elif filter_id == "colour_matrix":
        matrix = params.get("matrix", fdef.default_params["matrix"])
        panel, matrix_widgets = _make_matrix_grid(matrix)
        form.addRow(QLabel("Matrix (linear RGB):"))
        form.addRow(panel)
        widgets["matrix"] = matrix_widgets
    elif filter_id == "saturation_vibrance":
        for key, label in (("saturation", "Saturation"), ("vibrance", "Vibrance")):
            spin = DoubleSpinBox()
            spin.setRange(0.0, 10.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.05)
            spin.setValue(params.get(key, fdef.default_params[key]))
            add_spin_row(form, label, spin, **_NEUTRAL_AT_ONE)
            widgets[key] = spin
    elif filter_id == "levels":
        channel_data = normalize_levels_params(params)
        clamp_box = _make_levels_clamp_box(bool(params.get(CLAMP_PARAM, True)))
        form.addRow(clamp_box)
        widgets[CLAMP_PARAM] = clamp_box
        channel_combo = QComboBox()
        for ch in LEVEL_CHANNELS:
            channel_combo.addItem(_LEVEL_CHANNEL_LABELS[ch], ch)
        form.addRow("Channel", channel_combo)

        level_spins: dict[str, QDoubleSpinBox] = {}

        in_row, level_spins["in_min"], level_spins["in_max"] = _make_level_pct_pair_row(
            0.0, 100.0,
        )
        form.addRow("Input", in_row)

        gamma_spin = DoubleSpinBox()
        gamma_spin.setRange(0.10, 10.0)
        gamma_spin.setDecimals(2)
        add_spin_row(form, "Gamma", gamma_spin, step=0.05, **_NEUTRAL_AT_ONE)
        level_spins["gamma"] = gamma_spin

        out_row, level_spins["out_min"], level_spins["out_max"] = _make_level_pct_pair_row(
            0.0, 100.0,
        )
        form.addRow("Output", out_row)

        def _load_batch_channel(ch: str) -> None:
            lv = channel_data[ch]
            for spin in level_spins.values():
                spin.blockSignals(True)
            level_spins["in_min"].setValue(lv["in_min"] * 100.0)
            level_spins["in_max"].setValue(lv["in_max"] * 100.0)
            level_spins["gamma"].setValue(lv["gamma"])
            level_spins["out_min"].setValue(lv["out_min"] * 100.0)
            level_spins["out_max"].setValue(lv["out_max"] * 100.0)
            for spin in level_spins.values():
                spin.blockSignals(False)

        def _store_batch_channel(ch: str) -> None:
            channel_data[ch] = {
                "in_min": level_spins["in_min"].value() / 100.0,
                "in_max": level_spins["in_max"].value() / 100.0,
                "gamma": level_spins["gamma"].value(),
                "out_min": level_spins["out_min"].value() / 100.0,
                "out_max": level_spins["out_max"].value() / 100.0,
            }

        def _on_batch_channel_changed() -> None:
            prev = channel_combo.property("_prev_channel")
            if prev:
                _store_batch_channel(str(prev))
            ch = str(channel_combo.currentData())
            channel_combo.setProperty("_prev_channel", ch)
            _load_batch_channel(ch)

        def _reload_levels_current() -> None:
            ch = str(channel_combo.currentData() or "L")
            _load_batch_channel(ch)

        channel_combo.currentIndexChanged.connect(_on_batch_channel_changed)
        channel_combo.setProperty("_prev_channel", "L")
        _load_batch_channel("L")
        widgets["_levels_channels"] = channel_data
        widgets["_levels_channel_combo"] = channel_combo
        widgets["_levels_store"] = _store_batch_channel
        widgets["_levels_reload"] = _reload_levels_current

        for spin in level_spins.values():
            spin.valueChanged.connect(lambda _: _mark_preset_dirty())
    elif filter_id == "scale_image":
        percent = DoubleSpinBox()
        percent.setRange(0.01, 10_000.0)
        percent.setDecimals(2)
        percent.setSingleStep(1.0)
        percent.setSuffix(" %")
        percent.setValue(float(params.get("percent", fdef.default_params["percent"])))
        percent.setToolTip(
            "Scale factor applied to each image. Width and height follow this "
            "when aspect ratio is maintained."
        )
        add_spin_row(form, "Scale", percent, **SCALE_PERCENT_SLIDER)
        widgets["percent"] = percent

        width_percent = DoubleSpinBox()
        width_percent.setRange(0.01, 10_000.0)
        width_percent.setDecimals(2)
        width_percent.setSingleStep(1.0)
        width_percent.setSuffix(" %")
        width_percent.setValue(
            float(params.get("width_percent", fdef.default_params["width_percent"]))
        )
        width_percent.setToolTip("Horizontal scale relative to each image's original width.")
        add_spin_row(form, "Width", width_percent, **SCALE_PERCENT_SLIDER)
        widgets["width_percent"] = width_percent

        height_percent = DoubleSpinBox()
        height_percent.setRange(0.01, 10_000.0)
        height_percent.setDecimals(2)
        height_percent.setSingleStep(1.0)
        height_percent.setSuffix(" %")
        height_percent.setValue(
            float(params.get("height_percent", fdef.default_params["height_percent"]))
        )
        height_percent.setToolTip("Vertical scale relative to each image's original height.")
        add_spin_row(form, "Height", height_percent, **SCALE_PERCENT_SLIDER)
        widgets["height_percent"] = height_percent

        aspect = QCheckBox("Maintain aspect ratio")
        aspect.setChecked(
            bool(params.get("maintain_aspect", fdef.default_params["maintain_aspect"]))
        )
        aspect.setToolTip("Keep width and height scale factors equal.")
        form.addRow(aspect)
        widgets["maintain_aspect"] = aspect

        interpolation = make_interpolation_combo(
            params.get("interpolation", fdef.default_params["interpolation"])
        )
        form.addRow("Interpolation", interpolation)
        widgets["interpolation"] = interpolation

        syncing = [False]

        def _sync_scale_aspect(_checked: bool | None = None) -> None:
            linked = aspect.isChecked()
            if linked and not syncing[0]:
                syncing[0] = True
                try:
                    height_percent.setValue(width_percent.value())
                    percent.setValue(width_percent.value())
                finally:
                    syncing[0] = False

        def _on_scale_percent(value: float) -> None:
            if syncing[0]:
                return
            syncing[0] = True
            try:
                width_percent.setValue(value)
                if aspect.isChecked():
                    height_percent.setValue(value)
            finally:
                syncing[0] = False

        def _on_scale_width(value: float) -> None:
            if syncing[0]:
                return
            syncing[0] = True
            try:
                percent.setValue(value)
                if aspect.isChecked():
                    height_percent.setValue(value)
            finally:
                syncing[0] = False

        def _on_scale_height(value: float) -> None:
            if syncing[0]:
                return
            syncing[0] = True
            try:
                if aspect.isChecked():
                    width_percent.setValue(value)
                    percent.setValue(value)
            finally:
                syncing[0] = False

        percent.valueChanged.connect(_on_scale_percent)
        width_percent.valueChanged.connect(_on_scale_width)
        height_percent.valueChanged.connect(_on_scale_height)
        aspect.toggled.connect(_sync_scale_aspect)
        widgets["_sync_auto"] = _sync_scale_aspect
    elif filter_id == "rotate_image":
        angle = DoubleSpinBox()
        angle.setRange(-3600.0, 3600.0)
        angle.setDecimals(2)
        angle.setSingleStep(0.01)
        angle.setSuffix(" °")
        angle.setValue(float(params.get("angle", fdef.default_params["angle"])))
        angle.setToolTip(
            "Rotation angle in degrees. Positive = counter-clockwise (CCW). "
            "The canvas expands to fit unless cropped."
        )
        add_spin_row(form, "Angle", angle, lo=-180.0, hi=180.0, centre=0.0, power=3)
        widgets["angle"] = angle

        presets_row = QHBoxLayout()
        btn_ccw = QPushButton("90° CCW")
        btn_ccw.setToolTip("Rotate 90° counter-clockwise.")
        btn_ccw.clicked.connect(lambda: angle.setValue(90.0))
        presets_row.addWidget(btn_ccw)
        btn_cw = QPushButton("90° CW")
        btn_cw.setToolTip("Rotate 90° clockwise (−90°).")
        btn_cw.clicked.connect(lambda: angle.setValue(-90.0))
        presets_row.addWidget(btn_cw)
        btn_180 = QPushButton("180°")
        btn_180.setToolTip("Rotate 180°.")
        btn_180.clicked.connect(lambda: angle.setValue(180.0))
        presets_row.addWidget(btn_180)
        form.addRow("Presets", presets_row)

        crop = QCheckBox("Crop to original size")
        crop.setChecked(
            bool(params.get("crop_to_original", fdef.default_params["crop_to_original"]))
        )
        crop.setToolTip(
            "After expanding to fit the rotated image, centre-crop back to "
            "the original width and height."
        )
        form.addRow(crop)
        widgets["crop_to_original"] = crop
    elif filter_id == "crop_image":
        autocrop = QCheckBox("Autocrop")
        autocrop.setChecked(
            bool(params.get("autocrop", fdef.default_params["autocrop"]))
        )
        autocrop.setToolTip(
            "Detect the central bright object on each image and set the "
            "canvas to its bounding box plus the border. If the border "
            "reaches past the frame, the canvas expands (new pixels are "
            "black). Recommended for mixed image sizes."
        )
        form.addRow(autocrop)
        widgets["autocrop"] = autocrop

        border = DoubleSpinBox()
        border.setRange(0.0, 65535.0)
        border.setDecimals(0)
        border.setSuffix(" px")
        border.setValue(float(params.get("border_px", fdef.default_params["border_px"])))
        border.setToolTip(
            "Pixels kept around the detected object on every side. "
            "If that reaches past the frame, the canvas expands."
        )
        add_spin_row(form, "Border", border, hi=1000.0, power=2)
        widgets["border_px"] = border

        min_bright = DoubleSpinBox()
        min_bright.setRange(0.0, 100.0)
        min_bright.setDecimals(1)
        min_bright.setSuffix(" %")
        min_bright.setValue(
            float(
                params.get(
                    "min_brightness_pct",
                    fdef.default_params["min_brightness_pct"],
                )
            )
        )
        min_bright.setToolTip(
            "Pixels at least this bright relative to each image's peak "
            "luminance are treated as the central object."
        )
        add_spin_row(form, "Min brightness", min_bright)
        widgets["min_brightness_pct"] = min_bright

        width = DoubleSpinBox()
        width.setRange(0.0, 65535.0)
        width.setDecimals(0)
        width.setSuffix(" px")
        width.setSpecialValueText("Same as image")
        width.setValue(float(params.get("width", fdef.default_params["width"])))
        width.setToolTip(
            "Output width in pixels. Same as image uses each file's full "
            "width. Larger than an image expands the canvas (black padding)."
        )
        add_spin_row(form, "Width", width, hi=4096.0)
        widgets["width"] = width

        height = DoubleSpinBox()
        height.setRange(0.0, 65535.0)
        height.setDecimals(0)
        height.setSuffix(" px")
        height.setSpecialValueText("Same as image")
        height.setValue(float(params.get("height", fdef.default_params["height"])))
        height.setToolTip(
            "Output height in pixels. Same as image uses each file's full "
            "height. Larger than an image expands the canvas (black padding)."
        )
        add_spin_row(form, "Height", height, hi=4096.0)
        widgets["height"] = height

        offset_x = DoubleSpinBox()
        offset_x.setRange(-65535.0, 65535.0)
        offset_x.setDecimals(0)
        offset_x.setSuffix(" px")
        offset_x.setValue(
            float(params.get("offset_x", fdef.default_params["offset_x"]))
        )
        offset_x.setToolTip(
            "Horizontal shift of the crop centre from each image's middle. "
            "Positive moves the crop to the right."
        )
        add_spin_row(form, "Offset X", offset_x, lo=-2048.0, hi=2048.0)
        widgets["offset_x"] = offset_x

        offset_y = DoubleSpinBox()
        offset_y.setRange(-65535.0, 65535.0)
        offset_y.setDecimals(0)
        offset_y.setSuffix(" px")
        offset_y.setValue(
            float(params.get("offset_y", fdef.default_params["offset_y"]))
        )
        offset_y.setToolTip(
            "Vertical shift of the crop centre from each image's middle. "
            "Positive moves the crop down."
        )
        add_spin_row(form, "Offset Y", offset_y, lo=-2048.0, hi=2048.0)
        widgets["offset_y"] = offset_y

        def _sync_crop_mode(_checked: bool | None = None) -> None:
            auto = autocrop.isChecked()
            border.setEnabled(auto)
            min_bright.setEnabled(auto)
            width.setEnabled(not auto)
            height.setEnabled(not auto)
            offset_x.setEnabled(not auto)
            offset_y.setEnabled(not auto)

        autocrop.toggled.connect(_sync_crop_mode)
        _sync_crop_mode()
        widgets["_sync_auto"] = _sync_crop_mode
    elif filter_id == "deglow":
        blackpoint = QCheckBox('Blackpoint compensation')
        blackpoint.setChecked(bool(params.get('blackpoint_compensation', True)))
        blackpoint.setToolTip(
            'Apply the perceptual blackpoint curve after glow removal, even when Amount is zero.')
        widgets['blackpoint_compensation'] = blackpoint
        for key, label, lo, hi, decimals, suffix, tip in DEGLOW_CONTROLS:
            if key == 'blackpoint_min':
                form.addRow(blackpoint)
            spin = DoubleSpinBox()
            spin.setObjectName(key)
            spin.setRange(lo, hi)
            spin.setDecimals(decimals)
            spin.setSingleStep(.1 if key.startswith('blackpoint_') else 1.)
            spin.setSuffix(suffix)
            spin.setToolTip(tip)
            spin.setKeyboardTracking(False)
            spin.setValue(float(params.get(key, fdef.default_params[key])))
            add_spin_row(form, label, spin, **_deglow_slider(key))
            widgets[key] = spin

        def _sync_blackpoint(*_) -> None:
            minimum, maximum = widgets['blackpoint_min'], widgets['blackpoint_max']
            minimum.setMaximum(maximum.value() - .1)
            maximum.setMinimum(minimum.value() + .1)
            minimum.setEnabled(blackpoint.isChecked())
            maximum.setEnabled(blackpoint.isChecked())

        blackpoint.toggled.connect(_sync_blackpoint)
        for key in ('blackpoint_min', 'blackpoint_max'):
            widgets[key].valueChanged.connect(_sync_blackpoint)
        _sync_blackpoint()
        widgets['_sync_auto'] = _sync_blackpoint
    elif filter_id == "moon_enhance":
        specs = (
            ("brightness", "Max moon brightness", 0.0, 100.0, 0, " %", {}),
            ("sensitivity", "Sensitivity", 1.0, 50.0, 1, "", {"step": 0.5}),
            ("radius_scale", "Radius scale", 0.2, 3.0, 1, "", {"step": 0.1}),
            ("planet_margin", "Planet margin", 0.0, 2000.0, 0, "", {"power": 2}),
            ("max_moons", "Max moons", 1.0, 100.0, 0, "", {"power": 2}),
        )
        for key, label, lo, hi, decimals, suffix, slider in specs:
            spin = DoubleSpinBox()
            spin.setRange(lo, hi)
            spin.setDecimals(decimals)
            if suffix:
                spin.setSuffix(suffix)
            if key == "planet_margin":
                spin.setSpecialValueText("Auto")
                spin.setToolTip(
                    "Set to 0 for Auto (measure the surrounding planet/ring glow)."
                )
            spin.setValue(float(params.get(key, fdef.default_params[key])))
            add_spin_row(form, label, spin, **slider)
            widgets[key] = spin
        relative = QCheckBox("Retain relative brightness")
        relative.setChecked(bool(params.get(
            "retain_relative_brightness", fdef.default_params["retain_relative_brightness"]
        )))
        relative.setToolTip(
            "Use Max moon brightness as the brightest detected moon's target "
            "and give all moons the same boost. With this off, each moon is "
            "independently boosted toward the target."
        )
        form.addRow(relative)
        widgets["retain_relative_brightness"] = relative
        pseudo = QCheckBox("Pseudo-relative brightness")
        pseudo.setChecked(bool(params.get("pseudo_relative_brightness", False)))
        pseudo.setToolTip(
            "Lift faint moons more using square-root brightness ratios while "
            "keeping their brightness order. Requires Retain relative brightness."
        )
        form.addRow(pseudo)
        widgets["pseudo_relative_brightness"] = pseudo

        def _sync_relative(checked: bool) -> None:
            pseudo.setEnabled(checked)
            if not checked:
                pseudo.setChecked(False)

        relative.toggled.connect(_sync_relative)
        widgets["_sync_relative"] = _sync_relative
        _sync_relative(relative.isChecked())
    elif filter_id == "align_rgb":
        mask = QCheckBox("Mask dim pixels")
        mask.setToolTip("Ignore dim pixels while estimating alignment, without removing them.")
        mask.setChecked(bool(params.get("mask", fdef.default_params["mask"])))
        form.addRow(mask)
        widgets["mask"] = mask
        mask_percent = DoubleSpinBox()
        mask_percent.setRange(0.0, 100.0)
        mask_percent.setDecimals(1)
        mask_percent.setSuffix(" %")
        mask_percent.setValue(
            float(params.get("mask_percent", fdef.default_params["mask_percent"])))
        add_spin_row(form, "Brightness mask", mask_percent)
        widgets["mask_percent"] = mask_percent
        derotate = QCheckBox("Derotate")
        derotate.setToolTip(
            "Rotate red and blue to match green as well as shifting them.\n"
            "Each image's channels are measured separately.")
        derotate.setChecked(bool(params.get("derotate", fdef.default_params["derotate"])))
        form.addRow(derotate)
        widgets["derotate"] = derotate
        max_angle = DoubleSpinBox()
        max_angle.setRange(MIN_SEARCH_ANGLE, MAX_SEARCH_ANGLE)
        max_angle.setSuffix(" °")
        max_angle.setValue(float(params.get("max_angle", fdef.default_params["max_angle"])))
        add_spin_row(form, "Max search angle", max_angle, power=2)
        widgets["max_angle"] = max_angle

        def _sync_align() -> None:
            mask_percent.setEnabled(mask.isChecked())
            max_angle.setEnabled(derotate.isChecked())

        mask.toggled.connect(lambda _: _sync_align())
        derotate.toggled.connect(lambda _: _sync_align())
        _sync_align()
        widgets["_sync_auto"] = _sync_align
    elif filter_id == "optical_correction":
        saved = params.get("psf")
        if isinstance(saved, dict):
            source = str(saved.get("source", "")) or "another capture"
            use_saved = QCheckBox(f"Use saved PSF from {source}")
            use_saved.setChecked(True)
            use_saved.setToolTip(
                "Correct every image with the PSF loaded in the Correct Optical "
                "Aberrations panel instead of measuring its moons. Untick to "
                "measure each image's moons.")
            form.addRow(use_saved)
            widgets["_use_saved_psf"] = use_saved
        auto_box = QCheckBox("Auto-select moons")
        auto_box.setChecked(bool(params.get("auto", fdef.default_params["auto"])))
        auto_box.setToolTip("Measure and combine the suitable moons again in every image.")
        form.addRow(auto_box)
        widgets["auto"] = auto_box
        from planetary_tools.filters.optical_correction import manual_moons
        picks = manual_moons(params)
        chosen = QLabel(", ".join(f"({x:.0f}, {y:.0f})" for x, y in picks) or "None")
        chosen.setWordWrap(True)
        chosen.setToolTip(
            "Moon positions in pixels; each image uses the moon nearest each, "
            "within 30 px. Pick them in the Correct Optical Aberrations panel.")
        form.addRow("Chosen moons", chosen)
        widgets["_chosen_moons"] = chosen
        per_channel = QCheckBox("Measure each colour channel")
        per_channel.setChecked(bool(params.get("per_channel", fdef.default_params["per_channel"])))
        form.addRow(per_channel)
        widgets["per_channel"] = per_channel
        for key, label in (("coma", "Coma/collimation"), ("trefoil", "Trefoil")):
            box = QCheckBox(label)
            box.setChecked(bool(params.get(key, fdef.default_params[key])))
            form.addRow(box)
            widgets[key] = box
        protect = QCheckBox("Protect background")
        protect.setChecked(bool(params.get(
            "protect_background", fdef.default_params["protect_background"])))
        protect.setToolTip("Leave sky that holds only noise unchanged.")
        form.addRow(protect)
        widgets["protect_background"] = protect

        def _sync_optical_auto(checked: bool) -> None:
            saved_on = "_use_saved_psf" in widgets and widgets["_use_saved_psf"].isChecked()
            auto_box.setEnabled(not saved_on)
            widgets["_chosen_moons"].setEnabled(not checked and not saved_on)
            ok_btn = widgets.get("_ok_btn")
            if ok_btn is not None:
                ok_btn.setEnabled(bool(saved_on or checked or picks))

        if "_use_saved_psf" in widgets:
            widgets["_use_saved_psf"].toggled.connect(
                lambda _: _sync_optical_auto(auto_box.isChecked()))

        auto_box.toggled.connect(_sync_optical_auto)
        widgets["_sync_auto"] = _sync_optical_auto
        _sync_optical_auto(auto_box.isChecked())
    else:
        layout.addWidget(QLabel("No numeric parameters for this filter."))

    if filter_id in CLAMP_FILTER_IDS:
        clamp_box = QCheckBox("Clamp to 100% when clipping")
        clamp_val = params.get(
            CLAMP_PARAM,
            params.get("rescale", fdef.default_params.get(CLAMP_PARAM, False)),
        )
        clamp_box.setChecked(clamp_val)
        form.addRow(clamp_box)
        widgets[CLAMP_PARAM] = clamp_box

        clamp_low_box = QCheckBox("Clamp to 0% when clipping")
        clamp_low_box.setChecked(params.get(
            CLAMP_LOW_PARAM,
            fdef.default_params.get(CLAMP_LOW_PARAM, False),
        ) and clamp_val)
        clamp_low_box.setEnabled(clamp_val)
        form.addRow(clamp_low_box)
        widgets[CLAMP_LOW_PARAM] = clamp_low_box

        def _sync_clamp_low(checked: bool) -> None:
            clamp_low_box.setEnabled(checked)
            if not checked:
                clamp_low_box.setChecked(False)

        clamp_box.toggled.connect(_sync_clamp_low)

    def _mark_preset_dirty() -> None:
        if suppress_dirty[0]:
            return
        if preset_combo.currentText() != _PRESET_NONE:
            preset_combo.blockSignals(True)
            preset_combo.setCurrentIndex(0)
            preset_combo.blockSignals(False)
        selected_preset[0] = None

    def _on_preset_chosen(name: str) -> None:
        if name == _PRESET_NONE or name not in presets:
            selected_preset[0] = None
            return
        suppress_dirty[0] = True
        try:
            _apply_params_to_batch_widgets(
                filter_id, widgets, presets[name], fdef.default_params
            )
            selected_preset[0] = name
        finally:
            suppress_dirty[0] = False

    preset_combo.currentTextChanged.connect(_on_preset_chosen)

    for key, widget in widgets.items():
        if key.startswith("_levels"):
            continue
        if isinstance(widget, QDoubleSpinBox):
            widget.valueChanged.connect(lambda _: _mark_preset_dirty())
        elif isinstance(widget, QCheckBox):
            widget.toggled.connect(lambda _: _mark_preset_dirty())
        elif isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(lambda _: _mark_preset_dirty())
        elif key == "matrix":
            for row in widget:
                for spin in row:
                    spin.valueChanged.connect(lambda _: _mark_preset_dirty())

    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    layout.addWidget(buttons)
    if filter_id == "optical_correction":
        widgets["_ok_btn"] = buttons.button(QDialogButtonBox.StandardButton.Ok)
        widgets["_sync_auto"](widgets["auto"].isChecked())

    if dlg.exec() != dlg.DialogCode.Accepted:
        return None

    out = dict(params)
    if "_levels_channels" in widgets:
        store = widgets["_levels_store"]
        combo = widgets["_levels_channel_combo"]
        store(str(combo.currentData()))
        out["channels"] = {
            ch: dict(widgets["_levels_channels"][ch]) for ch in LEVEL_CHANNELS
        }
    for key, widget in widgets.items():
        if key.startswith("_levels"):
            continue
        if key == "matrix":
            out[key] = _matrix_from_widgets(widget)
        elif isinstance(widget, QDoubleSpinBox):
            out[key] = widget.value()
        elif isinstance(widget, QCheckBox):
            out[key] = widget.isChecked()
        elif isinstance(widget, QComboBox):
            out[key] = widget.currentData()
    if not out.pop("_use_saved_psf", True):
        out["psf"] = None
    if CLAMP_LOW_PARAM in out and not out.get(CLAMP_PARAM, False):
        out[CLAMP_LOW_PARAM] = False
    name = selected_preset[0]
    if name == _PRESET_NONE:
        name = None
    return out, name
