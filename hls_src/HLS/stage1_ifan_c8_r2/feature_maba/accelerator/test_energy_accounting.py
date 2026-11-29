"""Numerical checks for energy integration and conditional energy budgets."""
import unittest

from gpu_energy import integrate_power
from analyze_pl_energy import energy_break_even


class EnergyAccountingTests(unittest.TestCase):
    def test_watts_times_seconds_are_joules(self):
        self.assertAlmostEqual(integrate_power([(0, 10), (0.3, 10), (2, 10)], 0, 2), 20)

    def test_clip_interpolates_boundaries(self):
        # P(t)=2t+1; integral from 0.5 to 1.5 is 3 J.
        self.assertAlmostEqual(integrate_power([(0, 1), (0.2, 1.4), (2, 5)], 0.5, 1.5), 3)

    def test_missing_endpoints_are_not_extrapolated(self):
        with self.assertRaises(ValueError):
            integrate_power([(0.1, 20), (1, 20)], 0, 1)

    def test_invalid_trace_is_rejected(self):
        for samples in ([(0, 1), (0, 2)], [(0, -1), (1, 2)], [(0, float("nan")), (1, 2)]):
            with self.assertRaises(ValueError):
                integrate_power(samples, 0, 1)

    def test_slow_low_power_can_use_more_energy(self):
        gpu_j = 40 * 0.05
        self.assertGreater(3.7 * 1.346, gpu_j)
        limit = energy_break_even(gpu_j, 1.346, 1.2)
        self.assertAlmostEqual(gpu_j / (limit * 1.346), 1.2)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            energy_break_even(2, 0)


if __name__ == "__main__":
    unittest.main()
