"""RGB alignment dock settings, immutable previews and edit lifecycle."""
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QCheckBox, QDialog, QDoubleSpinBox
from scipy.ndimage import rotate, shift

from planetary_tools.batch.pipeline import (
    BatchWorkflow, apply_pipeline, load_workflow, save_workflow, steps_from_operations,
)
from planetary_tools.core.align import align_channel
from planetary_tools.core.brightness import measure_brightness
from planetary_tools.core.document import ImageDocument
from planetary_tools.core.field_derotate import (
    RigidMatch, apply_rigid, estimate_rigid, mask_alignment_background,
)
from planetary_tools.ui.align_rgb_dialog import AlignRgbDialog
from planetary_tools.ui.dialogs import ExtractComponentDialog, edit_filter_params
from planetary_tools.ui.main_window import MainWindow
from test_alignment import planet


class AlignRgbDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.presets = Path(folder.name)
        presets = patch('planetary_tools.core.presets.PRESET_DIR', self.presets)
        presets.start()
        self.addCleanup(presets.stop)

    def test_defaults_control_dependencies_and_preview_snapshot(self):
        panel = AlignRgbDialog()
        self.addCleanup(panel.close)
        self.assertTrue(panel._mask_enabled.isChecked())
        self.assertEqual(panel._mask_percent.value(), 25)
        self.assertTrue(panel._derotate.isChecked())
        self.assertEqual(panel._max_angle.value(), 45)
        events = []
        panel.params_changed.connect(lambda: events.append(True))
        default = panel.build_filter_func()
        panel._mask_percent.setValue(50)
        panel._max_angle.setValue(3)
        changed = panel.build_filter_func()
        panel._mask_enabled.setChecked(False)
        panel._derotate.setChecked(False)
        disabled = panel.build_filter_func()
        self.assertFalse(panel._mask_percent.isEnabled())
        self.assertFalse(panel._max_angle.isEnabled())
        self.assertEqual(len(events), 4)
        data = np.random.default_rng(25).random((10, 12, 3), dtype=np.float32)
        for func, expected in ((default, (.25, True, 45)), (changed, (.5, True, 3)),
                               (disabled, (None, False, 3))):
            with patch('planetary_tools.filters.align_rgb.align_channel_with_match',
                       side_effect=lambda ref, target, **kwargs: (target.copy(), RigidMatch(0, 0, 0, 1))) as align:
                np.testing.assert_array_equal(func(data, False), data)
                self.assertEqual(align.call_count, 2)
                for call in align.call_args_list:
                    np.testing.assert_array_equal(call.args[0], data[..., 1])
                    self.assertEqual(call.kwargs, dict(zip(('mask_fraction', 'rotate', 'max_angle'), expected)))
        panel._mask_enabled.setChecked(True)
        panel._derotate.setChecked(True)
        self.assertTrue(panel._mask_percent.isEnabled())
        self.assertTrue(panel._max_angle.isEnabled())

    def test_rotation_and_custom_mask_match_derotate(self):
        ref = planet()
        target = shift(rotate(ref, 1.37, reshape=False, order=3), (2.38, -3.71), order=3)
        original = target.copy()
        for fraction in (None, .25, .5):
            with self.subTest(fraction=fraction):
                a, b = [mask_alignment_background(p, fraction) if fraction is not None else p
                        for p in (ref, target)]
                match = estimate_rigid(a, b, rotate=True, max_angle=3)
                actual = align_channel(ref, target, mask_fraction=fraction, rotate=True, max_angle=3)
                np.testing.assert_array_equal(actual, apply_rigid(target, match, expand=False))
                self.assertAlmostEqual(match.angle_deg, -1.37, delta=.04)
                self.assertEqual(actual.shape, ref.shape)
        np.testing.assert_array_equal(target, original)

    def test_preview_toggle_cancel_apply_and_undo_in_detachable_dock(self):
        green = planet()
        data = np.stack([shift(rotate(green, .8, reshape=False), (2.2, -3.1)),
                         green, shift(rotate(green, -.6, reshape=False), (-1.7, 2.3))], axis=-1)
        window = MainWindow()
        window._set_document(ImageDocument(data.copy()))
        window.show()
        errors = []
        expected = []
        def interact(accept):
            panel = window._active_filter_dlg
            try:
                self.assertIsInstance(panel, AlignRgbDialog)
                panel._max_angle.setValue(2)
                panel._mask_percent.setValue(35)
                window._filter_dock.setFloating(True)
                window._filter_dock.setFloating(False)
                window._preview.update_now()
                deadline = time.monotonic() + 10
                while window._preview._result_generation != window._preview._generation:
                    self.assertLess(time.monotonic(), deadline, 'Preview did not finish')
                    QTest.qWait(10)
                shown = window._preview.display_data().copy()
                self.assertEqual(panel._output_label.text(),
                                 measure_brightness(shown, False).format_line('Output — '))
                for name, channel in (('Red', 0), ('Blue', 2)):
                    match = estimate_rigid(mask_alignment_background(green, .35),
                                           mask_alignment_background(data[..., channel], .35), max_angle=2)
                    np.testing.assert_array_equal(
                        shown[..., channel], apply_rigid(data[..., channel], match, expand=False))
                    text = f'{name} — dx {match.dx:+.2f} px, dy {match.dy:+.2f} px, {match.angle_deg:+.2f}°'
                    self.assertEqual(panel._match_labels[name].text(), text)
                expected[:] = [shown]
                np.testing.assert_array_equal(window._document.data, data)
                np.testing.assert_array_equal(shown[..., 1], green)
                self.assertFalse(np.array_equal(shown[..., 0], data[..., 0]))
                panel.preview.setChecked(False)
                np.testing.assert_array_equal(window._preview.display_data(), data)
                self.assertEqual(panel._output_label.text(), 'Output — (preview off)')
                self.assertEqual(panel._match_labels['Red'].text(), 'Red — (preview off)')
                panel.preview.setChecked(True)
                self.assertEqual(panel._match_labels['Blue'].text(), text)
                panel.preview.setChecked(False)
                # Commit the latest settings even with preview disabled.
                (panel._accept if accept else panel._reject)()
            except BaseException as exc:
                errors.append(exc)
                panel._reject()
        try:
            for accept in (False, True):
                QTimer.singleShot(0, lambda accept=accept: interact(accept))
                window._run_align_rgb()
                self.assertFalse(errors, errors)
                self.assertFalse(window._preview.is_active)
                self.assertFalse(window._filter_dialog_open)
                np.testing.assert_array_equal(window._document.data, expected[0] if accept else data)
                self.assertEqual(window._undo.stack.can_undo(), accept)
            window._undo_action()
            np.testing.assert_array_equal(window._document.data, data)
            window._redo_action()
            np.testing.assert_array_equal(window._document.data, expected[0])
        finally:
            window._document.modified = False
            window.close()

    def test_readout_directions_and_warnings(self):
        marker = np.zeros((41, 41), dtype=np.float32)
        marker[20, 30] = 1
        for match, position in ((RigidMatch(0, 0, 4, 1), (20, 34)), (RigidMatch(0, 4, 0, 1), (24, 30)),
                                (RigidMatch(90, 0, 0, 1), (10, 20)), (RigidMatch(90, 3, 0, 1), (13, 20))):
            moved = apply_rigid(marker, match, expand=False)
            self.assertEqual(np.unravel_index(moved.argmax(), moved.shape), position)
        panel = AlignRgbDialog()
        self.addCleanup(panel.close)
        panel.update_preview_details((RigidMatch(-.001, -2.5, 1.234, .1, 'Weak match'),
                                      RigidMatch(45, 0, 0, 1, 'Hit search limit')))
        self.assertEqual([label.text() for label in panel._match_labels.values()],
                         ['Red — dx +1.23 px, dy -2.50 px, +0.00°\nRed: weak match',
                          'Blue — dx +0.00 px, dy +0.00 px, +45.00°\nBlue: hit search limit'])

    def test_workflow_step_keeps_settings_and_measures_each_image(self):
        green = planet()

        def image(red, blue):
            return np.stack([shift(green, red), green, shift(green, blue)], axis=-1).astype(np.float32)
        first, second = image((2.2, -3.1), (-1.7, 2.3)), image((-4.4, 1.6), (3.3, -2.8))
        params = {'mask': True, 'mask_percent': 30., 'derotate': False, 'max_angle': 5.}
        window = MainWindow()
        self.addCleanup(window.close)
        self.addCleanup(lambda: setattr(window._document, 'modified', False))
        window._set_document(ImageDocument(first.copy()))

        def accept():
            panel = window._active_filter_dlg
            panel.set_params(params)
            panel.params_changed.emit()
            panel._accept()
        QTimer.singleShot(0, accept)
        window._run_align_rgb()
        steps, skipped = steps_from_operations(window._undo.stack.applied_operations())
        self.assertEqual(([(s.filter_id, s.params) for s in steps], skipped),
                         ([('align_rgb', params)], []))
        path = self.presets / 'saved.ptbatch'
        save_workflow(path, BatchWorkflow(steps=steps))
        loaded, warnings = load_workflow(path)
        self.assertEqual(([(s.filter_id, s.params) for s in loaded.steps], warnings),
                         ([('align_rgb', params)], []))
        np.testing.assert_array_equal(
            apply_pipeline(first.copy(), False, loaded.steps), window._document.data)
        aligned = apply_pipeline(second.copy(), False, loaded.steps)
        for channel in (0, 2):
            match = estimate_rigid(green, aligned[..., channel], rotate=False)
            np.testing.assert_allclose((match.dy, match.dx), 0, atol=.1)
        with self.assertRaisesRegex(ValueError, 'Align RGB requires an RGB image'):
            apply_pipeline(green, True, loaded.steps)

        def edit(dlg):
            spins = dlg.findChildren(QDoubleSpinBox)
            self.assertEqual([s.isEnabled() for s in spins], [True, False])
            spins[0].setValue(40)
            next(b for b in dlg.findChildren(QCheckBox) if b.text() == 'Derotate').setChecked(True)
            self.assertTrue(spins[1].isEnabled())
            return QDialog.DialogCode.Accepted
        with patch.object(QDialog, 'exec', edit):
            edited, _ = edit_filter_params('align_rgb', params, False)
        self.assertEqual(edited, {**params, 'mask_percent': 40., 'derotate': True})

    def test_extract_component_measures_its_own_output(self):
        data = np.zeros((20, 30, 3), dtype=np.float32)
        data[5:10, 5:10] = (.2, .4, .6)
        panel = ExtractComponentDialog()
        self.addCleanup(panel.close)
        for component, peak in (('red', 20), ('blue', 60), ('invert', 100)):
            with self.subTest(component=component):
                panel.set_params({'component': component})
                result = panel.build_preview_func()(data, False)
                self.assertAlmostEqual(result.stats.brightness.max_pct, peak, places=4)
                np.testing.assert_array_equal(result.data, panel.build_filter_func()(data, False))

    def test_failed_apply_preserves_document_and_closes_preview(self):
        data = np.zeros((10, 12, 3), dtype=np.float32)
        window = MainWindow()
        window._set_document(ImageDocument(data.copy()))
        def accept():
            window._active_filter_dlg.preview.setChecked(False)
            window._active_filter_dlg._accept()
        try:
            with patch('planetary_tools.filters.align_rgb.align_channel_with_match',
                       side_effect=ValueError('Alignment failed')), \
                 patch('PyQt6.QtWidgets.QMessageBox.critical') as error:
                QTimer.singleShot(0, accept)
                window._run_align_rgb()
                error.assert_called_once()
            np.testing.assert_array_equal(window._document.data, data)
            self.assertFalse(window._preview.is_active)
            self.assertFalse(window._filter_dialog_open)
            self.assertFalse(window._undo.stack.can_undo())
        finally:
            window.close()


if __name__ == '__main__':
    unittest.main()
