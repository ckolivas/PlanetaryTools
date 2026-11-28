"""Wavelet Sharpen Auto reaches both targets together, in few trials."""
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from planetary_tools.core.search import largest_within
from planetary_tools.filters.wavelet_auto import auto_wavelet_sharpen_params


def planet(size=160, seed=5):
    """A soft banded disk with faint grain, like an unsharpened stack."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((size, size)).astype(np.float32)
    disk = np.clip((size * .35 - np.hypot(x - size / 2, y - size / 2)) / 2, 0, 1)
    bands = 1 + .15 * np.sin(y / 3.0) + .1 * np.sin(x / 5.0 + y / 7.0)
    image = gaussian_filter(disk * bands * .6, 2.0)
    image = image + rng.normal(0, .0015, image.shape) * (image > .01)
    return np.clip(image, 0, 1).astype(np.float32)


def search(image, noise, contrast):
    trials = []
    result = auto_wavelet_sharpen_params(
        image, True, noise, contrast, progress=lambda *a: trials.append(a))
    return result, trials


class WaveletAutoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = planet()

    def test_mix_reaches_both_targets(self):
        # Fine alone passes the noise target before the contrast target, so
        # medium takes over part of it; the result sits on both targets.
        for noise, contrast in ((3.0, 15.0), (4.0, 25.0), (2.5, 30.0)):
            with self.subTest(noise=noise, contrast=contrast):
                result, trials = search(self.image, noise, contrast)
                self.assertGreater(result.fine, 0.0)
                self.assertGreater(result.medium, 0.0)
                self.assertLessEqual(result.noise, noise + 1e-6)
                self.assertLessEqual(result.contrast_pct, contrast + 1e-6)
                self.assertGreater(result.noise, .97 * noise)
                self.assertGreater(result.contrast_pct, .96 * contrast)
                self.assertLessEqual(len(trials), 30)

    def test_reported_trials_end_on_the_result(self):
        result, trials = search(self.image, 3.0, 15.0)
        amounts = (result.fine, result.medium, result.coarse, result.chunky)
        self.assertIn(amounts + (result.noise, result.contrast_pct), trials)
        # Each trial is measured once.
        self.assertEqual(len({t[:4] for t in trials}), len(trials))

    def test_contrast_target_reached_first_uses_fine_alone(self):
        result, _ = search(self.image, 20.0, 10.0)
        self.assertEqual((result.medium, result.coarse, result.chunky), (0.0, 0.0, 0.0))
        self.assertGreater(result.contrast_pct, .98 * 10.0)
        self.assertLessEqual(result.contrast_pct, 10.0 + 1e-6)

    def test_image_already_past_the_noise_target_is_left_alone(self):
        result, trials = search(self.image, 1.0, 15.0)
        self.assertEqual((result.fine, result.medium, result.coarse, result.chunky),
                         (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(len(trials), 1)

    def test_largest_within_finds_the_boundary_in_few_trials(self):
        for name, f, root in (
            ('linear', lambda x: .37 * x - 15.0, 40),
            ('concave', lambda x: 6 * np.sqrt(x) - 31.0, 26),
            ('convex', lambda x: .002 * x * x + .05 * x - 15.1, 75),
        ):
            with self.subTest(name):
                calls = []

                def counted(x, f=f):
                    calls.append(x)
                    return f(x)
                found = largest_within(counted, 0, 3000, lo_value=f(0), guess=10)
                self.assertEqual(found, root)
                self.assertLessEqual(len(calls), 9)
                self.assertLessEqual(len(calls), len(set(calls)))
        # A feasible upper limit is returned as it is.
        self.assertEqual(largest_within(lambda x: -1.0, 0, 50, lo_value=-1.0, guess=10), 50)
        # Both ends known: the search stays inside them.
        found = largest_within(lambda x: x - 12.5, 3, 30, lo_value=-9.5, hi_value=17.5)
        self.assertEqual(found, 12)


if __name__ == '__main__':
    unittest.main()
