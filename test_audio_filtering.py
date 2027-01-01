# Run with: python3 -m unittest
import sys
import unittest
from unittest import mock
import matplotlib
matplotlib.use('Agg')
import numpy as np
import audio_filtering as af

RATE = 44100


class TestFilters(unittest.TestCase):
    def test_weights_add_up_to_one(self):
        for kind in ('average', 'sinc'):
            for N in (1, 5, 51):
                self.assertAlmostEqual(af.make_filter(kind, N, 5000, RATE).sum(), 1)

    def test_averaging_cuts_white_noise_power_by_n(self):
        noise = 0.05 * np.random.default_rng(1).standard_normal(200000)
        for N in (5, 20):
            drop = noise.var() / af.apply_filter(noise, af.make_filter('average', N, 0, RATE)).var()
            self.assertAlmostEqual(drop / N, 1, delta=0.05)

    def test_moving_average_silences_its_nulls(self):
        n = np.arange(RATE)
        for k in (1, 2):   # 8820 Hz and 17640 Hz for N = 5
            tone = 0.5 * np.sin(2 * np.pi * k * RATE / 5 * n / RATE)
            out = af.apply_filter(tone, af.make_filter('average', 5, 0, RATE))
            self.assertLess(np.abs(out[10:-10]).max(), 1e-9)

    def test_sinc_keeps_lows_and_removes_highs(self):
        n = np.arange(RATE)
        h = af.make_filter('sinc', 101, 5000, RATE)
        level = lambda hz: np.abs(af.apply_filter(0.5 * np.sin(2 * np.pi * hz * n / RATE), h)[200:-200]).max() / 0.5
        self.assertGreater(level(1000), 0.99)
        self.assertLess(level(8000), 0.01)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.clean, _ = af.demo_tune()
        self.unit = np.random.default_rng(2).standard_normal(len(self.clean))

    def test_default_settings_improve_the_demo(self):
        noisy = af.add_noise(self.clean, 0.05, self.unit)
        filtered = af.apply_filter(noisy, af.make_filter('average', 5, 0, RATE))
        self.assertGreater(af.snr(self.clean, filtered), af.snr(self.clean, noisy) + 3)

    def test_sweep_matches_a_direct_measurement(self):
        noisy = af.add_noise(self.clean, 0.05, self.unit)
        scores = af.sweep(self.clean, noisy, 'average', 0, RATE)
        self.assertAlmostEqual(scores[0], af.snr(self.clean, noisy))
        self.assertLess(scores[-1], scores.max())

    def test_noise_is_clipped(self):
        self.assertLessEqual(np.abs(af.add_noise(self.clean, 5, self.unit)).max(), 1)

    def test_volume_turns_the_sound_down(self):
        player = mock.Mock()
        _, options = af.read_options(['--demo'])
        with mock.patch.dict(sys.modules, sounddevice=player):
            window = af.FilterWindow(self.clean, RATE, self.unit, options)
        window.play('Noisy')
        start = np.abs(player.play.call_args[0][0]).max()
        window.volume.set_val(100)
        window.play('Noisy')
        self.assertLess(start, 0.2 * np.abs(player.play.call_args[0][0]).max())

    def test_window_follows_the_sliders(self):
        _, options = af.read_options(['--demo'])
        window = af.FilterWindow(self.clean, RATE, self.unit, options)
        before = window.signals['Filtered']
        window.N.set_val(31)
        self.assertFalse(np.array_equal(before, window.signals['Filtered']))
        window.kind.set_active(1)
        window.noise.set_val(0)
        window.N.set_val(1)
        window.draw_sweep()   # what letting go of the mouse does
        self.assertEqual(window.sweep_key[:2], ('sinc', 0))


if __name__ == '__main__':
    unittest.main()
