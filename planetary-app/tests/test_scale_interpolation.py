"""Scale Image offers linear, cubic and Lanczos, interactively and in batch."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PIL import Image
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication, QComboBox, QDialog

from planetary_tools.batch.pipeline import (
    BatchWorkflow, PipelineStep, apply_pipeline, workflow_from_dict, workflow_to_dict,
)
from planetary_tools.core.document import ImageDocument
from planetary_tools.core.presets import load_presets, save_presets
from planetary_tools.core.scale import scale_image
from planetary_tools.filters.registry import FILTERS, apply_filter
from planetary_tools.ui.dialogs import edit_filter_params
from planetary_tools.ui.main_window import MainWindow
from planetary_tools.ui.scale_dialog import ScaleImageDialog

METHODS = ('linear', 'cubic', 'lanczos')


def image():
    return np.random.default_rng(8).random((30, 40, 3)).astype(np.float32)


class ScaleInterpolationTests(unittest.TestCase):
    def test_each_method_uses_its_own_resampling(self):
        data = image()
        for method, resample in zip(METHODS, (Image.Resampling.BILINEAR,
                                              Image.Resampling.BICUBIC,
                                              Image.Resampling.LANCZOS)):
            for width, height in ((90, 70), (17, 11)):
                with self.subTest(method=method, size=(width, height)):
                    expected = np.stack([
                        np.asarray(Image.fromarray(data[..., c], mode='F').resize(
                            (width, height), resample)) for c in range(3)], axis=-1)
                    result = scale_image(data, width, height, method)
                    self.assertEqual(result.dtype, np.float32)
                    np.testing.assert_array_equal(result, expected)
                    np.testing.assert_array_equal(
                        scale_image(data[..., 0], width, height, method), expected[..., 0])

    def test_lanczos_stays_the_default(self):
        data = image()
        np.testing.assert_array_equal(scale_image(data, 90, 70),
                                      scale_image(data, 90, 70, 'lanczos'))
        # Steps and presets saved before the option existed.
        np.testing.assert_array_equal(apply_filter('scale_image', data, False, {'percent': 150.0}),
                                      scale_image(data, 60, 45, 'lanczos'))

    def test_overshoot_grows_from_linear_to_lanczos(self):
        edge = np.full((20, 40), .2, dtype=np.float32)
        edge[:, 20:] = .8
        linear, cubic, lanczos = (
            float(scale_image(edge, 160, 80, m).max()) - .8 for m in METHODS)
        self.assertAlmostEqual(linear, 0.0, places=6)
        self.assertGreater(cubic, .02)
        self.assertGreater(lanczos, cubic)

    def test_no_method_aliases_when_shrinking(self):
        checker = (np.indices((200, 200)).sum(0) % 2).astype(np.float32)
        for method in METHODS:
            with self.subTest(method=method):
                half = scale_image(checker, 100, 100, method)[10:-10, 10:-10]
                np.testing.assert_allclose(half, .5, atol=1e-3)

    def test_unknown_method_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'nearest'):
            scale_image(image(), 10, 10, 'nearest')


class ScaleInterpolationInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)

        def settings():
            return QSettings(str(root/'settings.ini'), QSettings.Format.IniFormat)
        for target, value in (('planetary_tools.core.presets.PRESET_DIR', root/'presets'),
                              ('planetary_tools.ui.recent_files._settings', settings)):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_dialog_choice_scales_the_image_and_carries_to_batch(self):
        dlg = ScaleImageDialog(40, 30)
        self.addCleanup(dlg.close)
        self.assertEqual(dlg.interpolation(), 'lanczos')
        self.assertEqual([dlg._interpolation.itemText(i) for i in range(3)],
                         ['Linear', 'Cubic', 'Lanczos'])
        for method in METHODS:
            with self.subTest(method=method):
                window = MainWindow()
                source = image()
                window._set_document(ImageDocument(source.copy()))

                def choose(dlg):
                    dlg._percent.setValue(150.0)
                    dlg._interpolation.setCurrentIndex(dlg._interpolation.findData(method))
                    return QDialog.DialogCode.Accepted
                try:
                    with patch.object(ScaleImageDialog, 'exec', choose):
                        window._run_scale_image()
                    expected = scale_image(source, 60, 45, method)
                    np.testing.assert_array_equal(window._document.data, expected)
                    op = window._undo.stack.applied_operations()[-1]
                    step = PipelineStep(op.filter_id, op.params)
                    np.testing.assert_array_equal(apply_pipeline(source, False, [step]), expected)
                    last = load_presets('scale_image', {})['Last']
                    self.assertEqual(last['interpolation'], method)
                finally:
                    window._document.modified = False
                    window.close()

    def edit_step(self, params, change=None, preset_name=None):
        def run(dlg):
            combo = next(c for c in dlg.findChildren(QComboBox) if c.findData('cubic') >= 0)
            presets = next(c for c in dlg.findChildren(QComboBox) if c is not combo)
            if change is not None:
                change(combo, presets)
            return QDialog.DialogCode.Accepted
        with patch.object(QDialog, 'exec', run):
            return edit_filter_params('scale_image', params, False, preset_name=preset_name)

    def test_batch_step_editor_keeps_changes_and_loads_the_choice(self):
        # Kept as it was, including for a step saved before the option.
        params, _ = self.edit_step({'interpolation': 'cubic'})
        self.assertEqual(params['interpolation'], 'cubic')
        self.assertEqual(self.edit_step({'percent': 50.0})[0]['interpolation'], 'lanczos')
        # A hand edit leaves the preset it started from.
        defaults = FILTERS['scale_image'].default_params
        save_presets('scale_image', {'Soft': {**defaults, 'interpolation': 'linear'},
                                     'Old': {'percent': 50.0}})
        params, name = self.edit_step(
            {'interpolation': 'linear'}, preset_name='Soft',
            change=lambda combo, _: combo.setCurrentIndex(combo.findData('cubic')))
        self.assertEqual((params['interpolation'], name), ('cubic', None))
        # Choosing a preset loads its method, or Lanczos if it has none.
        for preset, method in (('Soft', 'linear'), ('Old', 'lanczos')):
            params, name = self.edit_step(
                {'interpolation': 'cubic'},
                change=lambda _, presets, p=preset: presets.setCurrentText(p))
            self.assertEqual((params['interpolation'], name), (method, preset))

    def test_saved_workflows_keep_the_method_and_name_it(self):
        def reload(params):
            workflow = BatchWorkflow(steps=[PipelineStep('scale_image', params)])
            loaded, warnings = workflow_from_dict(workflow_to_dict(workflow))
            self.assertEqual(warnings, [])
            return loaded.steps[0]
        step = reload({'percent': 150.0, 'interpolation': 'cubic'})
        self.assertEqual(step.params['interpolation'], 'cubic')
        self.assertEqual(step.label, 'Scale Image — 150%, Cubic')
        step = reload({'percent': 150.0})
        self.assertEqual(step.params['interpolation'], 'lanczos')
        self.assertEqual(step.label, 'Scale Image — 150%')


if __name__ == '__main__':
    unittest.main()
