"""Adaptive Deconvolution Auto finds the same amount as a full scan, in few trials."""
import unittest

import numpy as np

from planetary_tools.filters.adaptive_deconv_auto import auto_adaptive_deconv_params
from planetary_tools.filters.adaptive_deconv_auto import _PreparedDeconvolution
from planetary_tools.core.brightness import brightness_increase_pct
from planetary_tools.core.noise import absolute_noise
from test_wavelet_auto import planet

MAX_AMOUNT = 30.0


class DeconvAutoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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


if __name__ == '__main__':
    unittest.main()
