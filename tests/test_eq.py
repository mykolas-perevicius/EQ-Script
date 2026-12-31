import unittest

import numpy as np

from audio_peak_eq import process


class Response(unittest.TestCase):
    def test_tones(self):
        freqs = [100, 500, 1000, 5000]
        for sr in [22050, 44100, 48000]:
            t = np.arange(sr * 2) / sr
            x = 0.05 * sum(np.sin(2 * np.pi * f * t) for f in freqs)
            stereo = np.column_stack([x, x * 0])

            def measure(kind, gain, q, sr=sr, stereo=stereo):
                dry, wet = process(stereo, sr, [(kind, 1000, gain, q)])
                np.testing.assert_array_equal(dry, stereo)
                self.assertFalse(wet[:, 1].any())

                def bins(a):
                    return np.abs(np.fft.rfft(a[-sr:, 0])[freqs])

                db = 20 * np.log10(bins(wet) / bins(dry))
                if sr == 22050:
                    print(kind, gain, db.round(2))
                return db

            boost = measure("peak", 6, 2)
            self.assertAlmostEqual(boost[2], 6)
            self.assertLess(max(boost[0], boost[-1]), 0.1)
            np.testing.assert_allclose(measure("peak", -6, 2), -boost, atol=1e-8)
            np.testing.assert_allclose(measure("peak", 0, 2), 0, atol=1e-8)
            np.testing.assert_allclose(
                measure("lowshelf", 6, 1)[[0, 2, 3]], [6, 3, 0], atol=0.02
            )
            np.testing.assert_allclose(
                measure("highshelf", 6, 1)[[0, 2, 3]], [0, 3, 6], atol=0.02
            )
            for kind, i, j in [("lowpass", 0, 3), ("highpass", 3, 0)]:
                db = measure(kind, 0, 2**-0.5)
                self.assertAlmostEqual(db[2], -3.0103, places=4)
                self.assertLess(db[j], -25)
                self.assertGreater(db[i], -0.02)

    def test_levels(self):
        x = np.random.default_rng(5).uniform(-0.98, 0.98, (48000, 2))
        bands = [("peak", 500, 20, 1), ("highshelf", 8000, -6, 1)]
        for data in [x, x * 0]:
            a, b = process(data, 48000, bands, True)
            self.assertLessEqual(max(abs(a).max(), abs(b).max()), 0.990001)
            self.assertAlmostEqual(np.mean(a * a), np.mean(b * b))
        with self.assertRaises(ValueError):
            process(x, 22050, [("peak", 12000, 1, 1)])
