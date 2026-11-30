"""RGB registration controls hosted in the shared preview dock."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PyQt6.QtWidgets import QCheckBox, QLabel

from planetary_tools.core.align import align_channel_with_match
from planetary_tools.core.brightness import measure_brightness
from planetary_tools.core.field_derotate import RigidMatch
from planetary_tools.filters.registry import FilterOutputStats
from planetary_tools.ui.dialogs import _FilterDialog
from planetary_tools.ui.preview import PreviewResult
from planetary_tools.ui.value_slider import DoubleSpinBox, add_spin_row


class AlignRgbDialog(_FilterDialog):
    def __init__(self, parent=None) -> None:
        super().__init__("Align RGB", parent)

    def _build_filter_params(self) -> None:
        self._match_labels = {name: QLabel(f"{name} —") for name in ("Red", "Blue")}
        for label in self._match_labels.values():
            label.setStyleSheet("font-weight: bold;")
            label.setToolTip(
                "How this channel is moved to match green, in pixels and degrees.\n"
                "Positive dx is right, positive dy is down and positive angles\n"
                "are counter-clockwise. The channel is rotated about the image\n"
                "centre, then shifted."
            )
            self._form.addRow(label)
        hint = QLabel("Align red and blue to green. Green and the canvas size stay unchanged.")
        hint.setWordWrap(True)
        self._form.addRow(hint)

        self._mask_enabled = QCheckBox("Mask dim pixels")
        self._mask_enabled.setChecked(True)
        self._mask_enabled.setToolTip(
            "Ignore dim pixels while estimating alignment.\n"
            "Masking does not remove pixels from the resulting image."
        )
        self._form.addRow(self._mask_enabled)
        self._mask_percent = DoubleSpinBox()
        self._mask_percent.setRange(0, 100)
        self._mask_percent.setDecimals(1)
        self._mask_percent.setValue(25)
        self._mask_percent.setSuffix(" %")
        self._mask_percent.setKeyboardTracking(False)
        self._mask_percent.setToolTip(
            "Exclude this bottom percentage of each channel's\n"
            "own minimum-to-maximum perceptual brightness range."
        )
        add_spin_row(self._form, "Brightness mask", self._mask_percent)

        self._derotate = QCheckBox("Derotate")
        self._derotate.setChecked(True)
        self._derotate.setToolTip(
            "Rotate red and blue to match green as well as shifting them.\n"
            "Uncheck for faster, shift-only alignment."
        )
        self._form.addRow(self._derotate)
        self._max_angle = DoubleSpinBox()
        self._max_angle.setRange(.5, 180)
        self._max_angle.setDecimals(2)
        self._max_angle.setValue(45)
        self._max_angle.setSuffix(" °")
        self._max_angle.setKeyboardTracking(False)
        self._max_angle.setToolTip("Search this many degrees either side of zero.")
        add_spin_row(self._form, "Max search angle", self._max_angle, power=2)

        self._mask_enabled.toggled.connect(self._mask_percent.setEnabled)
        self._derotate.toggled.connect(self._max_angle.setEnabled)
        self._mask_enabled.toggled.connect(self.params_changed.emit)
        self._mask_percent.valueChanged.connect(self.params_changed.emit)
        self._derotate.toggled.connect(self.params_changed.emit)
        self._max_angle.valueChanged.connect(self.params_changed.emit)

    def update_preview_details(self, details: tuple[RigidMatch, RigidMatch] | None) -> None:
        if details is None:
            for name, label in self._match_labels.items():
                label.setText(f"{name} — (preview off)")
            return
        for (name, label), match in zip(self._match_labels.items(), details):
            # Adding zero turns a rounded -0.0 into 0.0.
            dx, dy, angle = (round(v, 2) + 0.0 for v in (match.dx, match.dy, match.angle_deg))
            text = f"{name} — dx {dx:+.2f} px, dy {dy:+.2f} px, {angle:+.2f}°"
            if match.status != "OK":
                text += f"\n{name}: {match.status.lower()}"
            label.setText(text)

    def build_filter_func(self):
        align = self._build_align_func()
        return lambda data, is_grayscale: align(data, is_grayscale)[0]

    def build_preview_func(self):
        align = self._build_align_func()

        def preview(data: np.ndarray, is_grayscale: bool) -> PreviewResult:
            pixels, matches = align(data, is_grayscale)
            return PreviewResult(
                pixels, FilterOutputStats(measure_brightness(pixels, False)), matches)

        return preview

    def _build_align_func(self):
        # Snapshot controls before the preview worker starts. Each render uses
        # the original RGB source, never a previously aligned preview.
        fraction = self._mask_percent.value() / 100 if self._mask_enabled.isChecked() else None
        rotate = self._derotate.isChecked()
        angle = self._max_angle.value()

        def apply(
            data: np.ndarray, is_grayscale: bool,
        ) -> tuple[np.ndarray, tuple[RigidMatch, RigidMatch]]:
            if is_grayscale or data.ndim != 3 or data.shape[2] != 3:
                raise ValueError("Align RGB requires an RGB image.")
            green = data[..., 1]
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_red = pool.submit(
                    align_channel_with_match, green, data[..., 0],
                    mask_fraction=fraction, rotate=rotate, max_angle=angle,
                )
                f_blue = pool.submit(
                    align_channel_with_match, green, data[..., 2],
                    mask_fraction=fraction, rotate=rotate, max_angle=angle,
                )
                red, red_match = f_red.result()
                blue, blue_match = f_blue.result()
            pixels = np.stack([red, green, blue], axis=-1).astype(np.float32, copy=False)
            return pixels, (red_match, blue_match)

        return apply
