"""Adaptive Deconvolution Auto finds the same amount as a full scan, in few trials."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt6.QtWidgets import QApplication, QDialog

from planetary_tools.filters.adaptive_deconv_auto import auto_adaptive_deconv_params
from planetary_tools.filters.adaptive_deconv_auto import _PreparedDeconvolution
from planetary_tools.core.brightness import brightness_increase_pct
from planetary_tools.core.noise import absolute_noise
from test_wavelet_auto import planet

MAX_AMOUNT = 30.0


class DeconvAutoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.image = planet()
        engine = _PreparedDeconvolution(cls.image, True, True, False)
        # Every 0.1 step up to the limit, as (noise, contrast).
        cls.scan = []
        for step in range(int(MAX_AMOUNT * 10) + 1):
            out = engine.apply(round(step * .1, 1))
            cls.scan.append((absolute_noise(out, True, texture_scale=2.0, chromatic=False),
                             brightness_increase_pct(cls.image, out, True)))

    def largest_within(self, noise, contrast):
        """The amount below the first 0.1 step to pass either target."""
        for step, (n, c) in enumerate(self.scan):
            if n > noise + 1e-6 or c > contrast + 1e-6:
                return round((step - 1) * .1, 1)
        return MAX_AMOUNT

    def test_matches_a_full_scan_in_few_trials(self):
        n0 = self.scan[0][0]
        top_n, top_c = self.scan[-1]
        cases = (
            (n0 + .9 * (top_n - n0), 1000.0),  # noise limits
            (100.0, .5 * top_c),               # contrast limits
            (n0 + .5 * (top_n - n0), .8 * top_c),
            (100.0, 1000.0),                   # neither: the full amount
        )
        for noise, contrast in cases:
            with self.subTest(noise=noise, contrast=contrast):
                trials = []
                result = auto_adaptive_deconv_params(
                    self.image, True, noise, contrast, max_amount=MAX_AMOUNT,
                    texture_scale=2.0, chromatic=False,
                    progress=lambda *a: trials.append(a))
                self.assertEqual(result.amount, self.largest_within(noise, contrast))
                self.assertLessEqual(len(trials), 10)
                self.assertEqual(len({t[0] for t in trials}), len(trials))
                self.assertIn((result.amount, result.noise, result.contrast_pct), trials)

    def test_image_already_past_a_target_is_left_alone(self):
        trials = []
        result = auto_adaptive_deconv_params(
            self.image, True, self.scan[0][0] - .1, 15.0, max_amount=MAX_AMOUNT,
            texture_scale=2.0, chromatic=False, progress=lambda *a: trials.append(a))
        self.assertEqual(result.amount, 0.0)
        self.assertEqual(len(trials), 1)

    def test_amounts_over_100_are_limited_in_tool_steps_and_processing(self):
        from planetary_tools.filters.registry import apply_filter
        from planetary_tools.ui.dialogs import AdaptiveDeconvDialog, edit_filter_params
        panel = AdaptiveDeconvDialog(False)
        self.addCleanup(panel.close)
        panel.set_params({'amount': 500.})
        self.assertEqual(panel.get_params()['amount'], 100.)
        self.assertEqual(panel.amount.value_slider.value(), panel.amount.value_slider.maximum())
        with patch.object(QDialog, 'exec', return_value=QDialog.DialogCode.Accepted):
            self.assertEqual(edit_filter_params('adaptive_deconv', {'amount': 500.}, False)[0]['amount'], 100.)
        rgb = np.stack([self.image * gain for gain in (.5, .4, .3)], axis=-1)
        shared = dict(clamp_channels=False, luminance=False)
        per_channel = dict(shared, auto=True, per_channel=True)
        for over, limit in ((dict(shared, amount=500.), dict(shared, amount=100.)),
                            (dict(per_channel, channel_amounts=[500., 40., 101.]),
                             dict(per_channel, channel_amounts=[100., 40., 100.]))):
            np.testing.assert_array_equal(apply_filter('adaptive_deconv', rgb, False, over),
                                          apply_filter('adaptive_deconv', rgb, False, limit))


if __name__ == '__main__':
    unittest.main()
