"""
Ground-truth checks for Task 5. Run with python -m unittest -v.

PDF reference
  * HW-Robot-Nav.pdf, pp. 3–4 and 7–8, gives the calibration simulation and
    rubric.

Tolerance
  * Noise-free runs must match the simulation to 1e-6, the same idea as the
    1e-9 checks in test_robot.py but allowing for an iterative fit. Noisy
    runs use the bounds stated in each test.
"""

import unittest

import numpy as np

from needle_calibration import (
    NOMINAL_ANGLE_DEG,
    SPIN_PITCH_MM,
    TRUE_DEFLECTION_K,
    calibrate_needle,
    simulate_observations,
)


class NeedleCalibrationTests(unittest.TestCase):
    def report(self, label, result):
        print(f"\n  {label}")
        print(f"    angle helix fit {result['angle_deg']:.6f} deg "
              f"(straight-line fit {result['angle_line_fit_deg']:.3f}), truth {NOMINAL_ANGLE_DEG}")
        print(f"    k {result['deflection_k']:.8f}, truth {TRUE_DEFLECTION_K}; "
              f"free power p {result['power_p']:.3f}, truth 2")

    def test_noise_free_recovery(self):
        result = calibrate_needle(simulate_observations())
        self.report("noise-free", result)
        self.assertAlmostEqual(result["angle_deg"], NOMINAL_ANGLE_DEG, delta=1e-6)
        self.assertAlmostEqual(result["deflection_k"], TRUE_DEFLECTION_K, delta=1e-9)
        np.testing.assert_allclose(result["exit_point_mm"], 0, atol=1e-6)
        np.testing.assert_allclose(result["deflection_mm"],
                                   TRUE_DEFLECTION_K * result["depth_mm"]**2, atol=1e-6)
        self.assertAlmostEqual(result["power_p"], 2.0, delta=0.05)

    def test_noisy_recovery(self):
        result = calibrate_needle(simulate_observations(noise_sd_mm=0.5))
        self.report("marker noise sigma 0.5 mm", result)
        self.assertAlmostEqual(result["angle_deg"], NOMINAL_ANGLE_DEG, delta=0.5)
        self.assertAlmostEqual(result["deflection_k"], TRUE_DEFLECTION_K,
                               delta=0.1 * TRUE_DEFLECTION_K)
        self.assertAlmostEqual(result["power_p"], 2.0, delta=0.25)

    def test_straight_line_fit_is_biased(self):
        # The widening helix biases a plain line fit; the helix model removes it.
        result = calibrate_needle(simulate_observations())
        self.report("straight-line bias check", result)
        self.assertGreater(abs(result["angle_line_fit_deg"] - NOMINAL_ANGLE_DEG), 0.05)

    def test_one_turn_steps_hide_the_spin(self):
        # Steps of exactly one needle turn freeze the bend direction.
        depths = np.arange(0, 60 + 1e-9, SPIN_PITCH_MM / np.sqrt(2))
        result = calibrate_needle(simulate_observations(depths=depths))
        self.report("one-turn steps", result)
        self.assertGreater(abs(result["angle_line_fit_deg"] - NOMINAL_ANGLE_DEG), 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
