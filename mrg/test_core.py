import math
import unittest

from mrg.core import (exact_multiplicative_gain, g_max,
                      integral_lifetime_from_remaining_fraction, persistence,
                      voc_increment_mv)
from mrg.device import device_table
from mrg.nf_endpoint import endpoint_comparison
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CoreTests(unittest.TestCase):
    def test_ceiling(self):
        self.assertAlmostEqual(g_max(), 0.042 / 0.958, places=14)

    def test_step_bound(self):
        self.assertAlmostEqual(float(persistence("step", 10, 25)), 0.4)
        self.assertEqual(float(persistence("step", 30, 25)), 1.0)

    def test_linear_integral_lifetime(self):
        self.assertAlmostEqual(integral_lifetime_from_remaining_fraction(3, 0.1, "linear"), 3/1.8)

    def test_exponential_integral_lifetime(self):
        self.assertAlmostEqual(integral_lifetime_from_remaining_fraction(3, 0.1, "exponential"), 3/math.log(10))

    def test_exact_soiling(self):
        self.assertAlmostEqual(exact_multiplicative_gain(0.024, 0.026), -0.002624)

    def test_voltage(self):
        self.assertAlmostEqual(voc_increment_mv(), 0.7641541492, places=8)

    def test_all_devices_regime_c(self):
        table = device_table(ROOT / "data/raw/ASTMG173.csv")
        self.assertTrue((table.arithmetic_regime == "C").all())
        self.assertEqual(len(table), 6)

    def test_nf_endpoint_interpretations(self):
        table = endpoint_comparison()
        expected = [0.12, 0.052115337586492255, 0.07008391308874402]
        for observed, target in zip(table.phi_dur, expected):
            self.assertAlmostEqual(observed, target, places=14)
        self.assertTrue((table.N_f == 36).all())


if __name__ == "__main__":
    unittest.main()
