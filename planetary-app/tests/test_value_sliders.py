import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtWidgets import QAbstractSlider, QAbstractSpinBox, QApplication, QDialog, QFormLayout, QWidget

from planetary_tools.filters.registry import FILTERS
from planetary_tools.ui import dialogs
from planetary_tools.ui.align_rgb_dialog import AlignRgbDialog
from planetary_tools.ui.fft_denoise_dialog import FftDenoiseDialog
from planetary_tools.ui.scale_dialog import ScaleImageDialog
from planetary_tools.ui.value_slider import DoubleSpinBox, SpinBox, ValueSlider, add_spin_row


class ValueSliderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def make(self, cls, lo, hi, step, value, /, **options):
        host = QWidget()
        self.addCleanup(host.close)
        spin = cls(host)
        spin.setRange(lo, hi)
        spin.setSingleStep(step)
        spin.setValue(value)
        add_spin_row(QFormLayout(host), 'Value', spin, **options)
        return spin, spin.value_slider

    def test_every_setting_maps_both_ways_and_reaches_its_limits(self):
        for cls, lo, hi, step, options in (
            (DoubleSpinBox, 0., 300., .1, dict(power=2)),
            (DoubleSpinBox, .5, 180., 1., dict(power=2)),
            (DoubleSpinBox, .1, 10., .05, dict(centre=1., power=2)),
            (DoubleSpinBox, -180., 180., .01, dict(centre=0., power=3)),
            (SpinBox, 0, 4, 1, {}),
            (SpinBox, 1, 2, 1, dict(hi=2, centre=1)),
            (SpinBox, 0, 0, 1, dict(power=2)),
        ):
            with self.subTest(lo=lo, hi=hi, options=options):
                spin, slider = self.make(cls, lo, hi, step, lo, **options)
                slider.setValue(slider.maximum())
                self.assertAlmostEqual(spin.value(), hi)
                previous = spin.value()
                for position in range(slider.maximum() - 1, -1, -7):
                    slider.setValue(position)
                    self.assertLessEqual(spin.value(), previous)
                    previous = spin.value()
                slider.setValue(0)
                self.assertAlmostEqual(spin.value(), lo)

    def test_slider_follows_blocked_updates_and_out_of_range_values(self):
        spin, slider = self.make(DoubleSpinBox, 0, 1000, 1, 0, hi=100)
        spin.blockSignals(True)
        spin.setValue(50)
        self.assertEqual(slider.value(), 500)
        spin.setMaximum(25)
        self.assertEqual(slider.value(), 250)
        spin.blockSignals(False)
        spin.setMaximum(1000)
        spin.setValue(700)
        self.assertEqual((spin.value(), slider.value()), (700, slider.maximum()))
        spin.stepBy(-650)
        self.assertEqual(slider.value(), 500)
        spin.setEnabled(False)
        self.assertFalse(slider.isEnabled())

    def test_paging_moves_coarse_values_and_wheel_scrolls_instead(self):
        spin, slider = self.make(SpinBox, 0, 4, 1, 3)
        slider.triggerAction(QAbstractSlider.SliderAction.SliderPageStepAdd)
        self.assertEqual(spin.value(), 4)
        slider.triggerAction(QAbstractSlider.SliderAction.SliderPageStepSub)
        self.assertEqual(spin.value(), 3)
        wheel = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, 120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        slider.wheelEvent(wheel)
        self.assertFalse(wheel.isAccepted())
        self.assertEqual(spin.value(), 3)
        spin_wheel = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, 120),
                                 Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                 Qt.ScrollPhase.NoScrollPhase, False)
        spin.wheelEvent(spin_wheel)
        self.assertFalse(spin_wheel.isAccepted())
        self.assertEqual(spin.value(), 3)

    def test_tools_and_batch_steps_have_sliders(self):
        for panel in (dialogs.WaveletSharpenDialog(False), dialogs.LevelsDialog(), dialogs.ColourMatrixDialog(),
                      dialogs.MoonEnhanceDialog(), AlignRgbDialog(), FftDenoiseDialog(), ScaleImageDialog(800, 500)):
            self.addCleanup(panel.close)
            with self.subTest(panel=type(panel).__name__):
                spins = panel.findChildren(QAbstractSpinBox)
                self.assertTrue(spins)
                self.assertEqual(len(panel.findChildren(ValueSlider)), len(spins))

        checked = []

        def check(dlg):
            checked.append((len(dlg.findChildren(QAbstractSpinBox)), len(dlg.findChildren(ValueSlider))))
            return QDialog.DialogCode.Rejected
        with patch.object(QDialog, 'exec', check):
            for filter_id in ('wavelet_sharpen', 'fft_denoise', 'wavelet_denoise', 'adaptive_deconv',
                              'wiener_deconv', 'deglow', 'moon_enhance', 'stretch_contrast', 'colour_matrix',
                              'saturation_vibrance', 'levels', 'align_rgb', 'scale_image', 'rotate_image', 'crop_image'):
                checked.clear()
                dialogs.edit_filter_params(filter_id, dict(FILTERS[filter_id].default_params), False)
                with self.subTest(step=filter_id):
                    self.assertGreater(checked[0][0], 0)
                    self.assertEqual(*checked[0])

    def test_fft_slider_edit_clears_auto_and_tracks_the_graph(self):
        panel = FftDenoiseDialog()
        self.addCleanup(panel.close)
        panel._auto_selected = True
        panel.feather.value_slider.setValue(panel.feather.value_slider.maximum())
        self.assertFalse(panel.get_params()['auto'])
        self.assertEqual(panel.graph.settings['feather'], 200)
        before = panel.start.value_slider.value()
        panel._move_markers(100., 20.)
        self.assertNotEqual(panel.start.value_slider.value(), before)


if __name__ == '__main__':
    unittest.main()
