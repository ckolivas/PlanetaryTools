from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QSlider,
    QSpinBox,
    QWidget,
)

_POSITIONS = 1000


class _UnfocusedWheelGuard(QObject):
    """Ignore wheel events on unfocused combo boxes so parent scroll areas scroll."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel and isinstance(obj, QWidget) and not obj.hasFocus():
            event.ignore()
            return True
        return False


def guard_combo_wheels(root: QWidget) -> None:
    guard = _UnfocusedWheelGuard(root)
    for combo in root.findChildren(QComboBox):
        combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        combo.installEventFilter(guard)


class _SliderSpin:
    """Keeps the paired slider in step even when the spin box's signals are blocked."""

    value_slider: ValueSlider | None = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _sync_slider(self) -> None:
        if self.value_slider is not None:
            self.value_slider.sync()

    def setValue(self, value) -> None:
        super().setValue(value)
        self._sync_slider()

    def setMinimum(self, value) -> None:
        super().setMinimum(value)
        self._sync_slider()

    def setMaximum(self, value) -> None:
        super().setMaximum(value)
        self._sync_slider()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange and self.value_slider is not None:
            self.value_slider.setEnabled(self.isEnabled())


class DoubleSpinBox(_SliderSpin, QDoubleSpinBox):
    pass


class SpinBox(_SliderSpin, QSpinBox):
    pass


class ValueSlider(QSlider):
    """Slider for a fully configured spin box.

    lo/hi default to the spin box's range and may be narrower; values beyond
    them stay typeable and pin the handle. A power above 1 gives finer control
    near lo, or near centre (the mid-travel value) when given. Dragged values
    are multiples of step, by default the spin box's own.
    """

    def __init__(
        self,
        spin: DoubleSpinBox | SpinBox,
        lo: float | None = None,
        hi: float | None = None,
        centre: float | None = None,
        power: float = 1.0,
        step: float | None = None,
    ) -> None:
        super().__init__(Qt.Orientation.Horizontal)
        self._spin = spin
        self._lo = spin.minimum() if lo is None else lo
        self._hi = spin.maximum() if hi is None else hi
        self._origin = self._lo if centre is None else centre
        self._origin_at = 0 if centre is None else _POSITIONS // 2
        self._power = power
        self._step = step or spin.singleStep()
        self.setRange(0, _POSITIONS)
        # A page must span at least one step or clicking the groove does nothing.
        self.setPageStep(max(
            _POSITIONS // 10,
            round(_POSITIONS * self._step / max(self._hi - self._lo, self._step)),
        ))
        self.setMinimumWidth(60)
        # The spin box beside it already takes the keyboard.
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setEnabled(spin.isEnabled())
        self.sync()
        self.valueChanged.connect(self._moved)
        spin.value_slider = self
        spin.valueChanged.connect(lambda _: self.sync())

    def _side(self, above: bool) -> tuple[float, int]:
        if above:
            return self._hi - self._origin, _POSITIONS - self._origin_at
        return self._lo - self._origin, -self._origin_at

    def _moved(self, position: int) -> None:
        if position == 0:
            value = self._lo
        elif position == _POSITIONS:
            value = self._hi
        else:
            span, travel = self._side(position >= self._origin_at)
            value = self._origin + span * ((position - self._origin_at) / travel) ** self._power
            value = min(max(round(value / self._step) * self._step, self._lo), self._hi)
        self._spin.setValue(round(value) if isinstance(self._spin, QSpinBox) else value)

    def sync(self) -> None:
        value = min(max(self._spin.value(), self._lo), self._hi)
        span, travel = self._side(value >= self._origin)
        fraction = (value - self._origin) / span if span else 0.0
        blocked = self.blockSignals(True)
        self.setValue(self._origin_at + round(travel * fraction ** (1 / self._power)))
        self.blockSignals(blocked)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            self.setToolTip(self._spin.toolTip())
        return super().event(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        # Let a panel scroll without altering the values under the pointer.
        event.ignore()


def slider_row(spin: DoubleSpinBox | SpinBox, **slider) -> QHBoxLayout:
    row = QHBoxLayout()
    row.addWidget(ValueSlider(spin, **slider), stretch=3)
    row.addWidget(spin, stretch=2)
    return row


def add_spin_row(
    form: QFormLayout, label: str, spin: DoubleSpinBox | SpinBox, **slider
) -> None:
    row = slider_row(spin, **slider)
    form.addRow(label, row)
    form.labelForField(row).setBuddy(spin)
