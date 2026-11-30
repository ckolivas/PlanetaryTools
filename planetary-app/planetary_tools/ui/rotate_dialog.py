"""Rotate image dialog."""

from __future__ import annotations

from PyQt6.QtCore import QEventLoop, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QVBoxLayout,
)

from planetary_tools.ui.value_slider import DoubleSpinBox, add_spin_row


class RotateImageDialog(QDialog):
    """Set rotation angle, flips and optional crop-to-original."""

    params_changed = pyqtSignal()
    preview_toggled = pyqtSignal(bool)

    def __init__(self, width: int, height: int, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Rotate Image")
        self._orig_w = max(1, int(width))
        self._orig_h = max(1, int(height))

        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        layout.addWidget(
            QLabel(f"Original size: {self._orig_w} × {self._orig_h} px")
        )
        layout.addWidget(
            QLabel(
                "Positive angles rotate counter-clockwise.\n"
                "The canvas expands to fit the image."
            )
        )

        form = QFormLayout()
        self._angle = DoubleSpinBox()
        self._angle.setRange(-3600.0, 3600.0)
        self._angle.setDecimals(2)
        self._angle.setSingleStep(0.01)
        self._angle.setSuffix(" °")
        self._angle.setValue(0.0)
        self._angle.setKeyboardTracking(False)
        self._angle.valueChanged.connect(self.params_changed.emit)
        self._angle.setToolTip(
            "Rotation angle in degrees. Positive = counter-clockwise (CCW). "
            "Uses high-quality bicubic resampling (best Pillow allows for float)."
        )
        add_spin_row(form, "Angle", self._angle, lo=-180.0, hi=180.0, centre=0.0, power=3)

        presets = QHBoxLayout()
        btn_ccw = QPushButton("90° CCW")
        btn_ccw.setToolTip("Rotate 90° counter-clockwise.")
        btn_ccw.clicked.connect(lambda: self._angle.setValue(90.0))
        presets.addWidget(btn_ccw)

        btn_cw = QPushButton("90° CW")
        btn_cw.setToolTip("Rotate 90° clockwise (−90°).")
        btn_cw.clicked.connect(lambda: self._angle.setValue(-90.0))
        presets.addWidget(btn_cw)

        btn_180 = QPushButton("180°")
        btn_180.setToolTip("Rotate 180°.")
        btn_180.clicked.connect(lambda: self._angle.setValue(180.0))
        presets.addWidget(btn_180)
        form.addRow("Presets", presets)

        self._flip_horizontal = QCheckBox("Flip horizontal")
        self._flip_horizontal.setToolTip("Mirror left and right after rotation.")
        self._flip_horizontal.toggled.connect(self.params_changed.emit)
        form.addRow(self._flip_horizontal)
        self._flip_vertical = QCheckBox("Flip vertical")
        self._flip_vertical.setToolTip("Mirror top and bottom after rotation.")
        self._flip_vertical.toggled.connect(self.params_changed.emit)
        form.addRow(self._flip_vertical)

        self._crop = QCheckBox("Crop to original size")
        self._crop.setChecked(False)
        self._crop.toggled.connect(self.params_changed.emit)
        self._crop.setToolTip(
            "After expanding to fit the rotated image, centre-crop back to "
            "the original width and height."
        )
        form.addRow(self._crop)

        layout.addLayout(form)

        self.preview = QCheckBox("Preview")
        self.preview.setChecked(True)
        self.preview.setToolTip("Show the rotation and flips on the main image canvas.")
        self.preview.toggled.connect(self.preview_toggled.emit)
        layout.addWidget(self.preview)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def exec(self) -> int:
        # Non-modal so the user can zoom and pan the main canvas during preview.
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        loop = QEventLoop(self)
        self.finished.connect(loop.quit)
        try:
            self.show()
            self.raise_()
            self.activateWindow()
            loop.exec()
        finally:
            self.finished.disconnect(loop.quit)
        return self.result()

    def angle_deg(self) -> float:
        return float(self._angle.value())

    def crop_to_original(self) -> bool:
        return self._crop.isChecked()

    def flip_horizontal(self) -> bool:
        return self._flip_horizontal.isChecked()

    def flip_vertical(self) -> bool:
        return self._flip_vertical.isChecked()

    def batch_params(self) -> dict[str, float | bool]:
        """Settings for a Rotate Image batch step, which has no flips."""
        return {"angle": self.angle_deg(), "crop_to_original": self.crop_to_original()}
