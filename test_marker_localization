"""
Ground-truth checks for Task 6. Run with python -m unittest -v.

PDF reference
  * HW-Robot-Nav.pdf, pp. 4–5 and 8, gives the four readout cases and rubric.

Predicted marker positions (hand calculation)
  The robot frame starts on the MRI frame and is rotated about the scanner
  origin, so each marker moves to R M, with M1 = (0, -60, -100),
  M2 = (0, 0, -100), M3 = (0, -10, -20) and cos 30 = 0.8660, sin 30 = 0.5,
  cos 15 = 0.9659, sin 15 = 0.2588.
    Rx(30): (x, y, z) -> (x, 0.866 y - 0.5 z, 0.5 y + 0.866 z)
      M1 (0, -1.96, -116.60), M2 (0, 50.00, -86.60), M3 (0, 1.34, -22.32)
    then Ry(30): (x, y, z) -> (0.866 x + 0.5 z, y, -0.5 x + 0.866 z)
      M1 (-58.30, -1.96, -100.98), M2 (-43.30, 50.00, -75.00),
      M3 (-11.16, 1.34, -19.33)
    or then Rz(15): (x, y, z) -> (0.966 x - 0.259 y, 0.259 x + 0.966 y, z)
      M1 (0.51, -1.89, -116.60), M2 (-12.94, 48.30, -86.60),
      M3 (-0.35, 1.29, -22.32)
  These typed values are checked against the rotation code below.

Tolerance
  * Simulated readouts with exactly known positions: 0.5 mm without noise,
    2.0 mm with noise like the real data and a weak M3. Even without noise
    the readouts are rounded to two decimals, which hides small tilts of
    the marker plane when all three markers share one peak (0.3 mm here).
    Over 90 noisy runs at three poses the worst error was 1.8 mm.
  * Provided readouts: 2.5 mm per marker. The scanner samples every 1 mm, and
    the handout says the readings include localization uncertainty; all four
    files show a common offset of about +1.1 mm in x and +1.4 mm in z.
    Every marker must also be nearest its own prediction, so labels are right.
"""

import os
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from marker_localization import (
    CASES,
    localize_file,
    localize_markers,
    predicted_markers,
    simulate_readout,
)
from mri_to_robot_transform import M_ROBOT, mri_to_robot


HAND_PREDICTIONS = {
    "Case-1-ideal_home.csv": [[0, -60, -100], [0, 0, -100], [0, -10, -20]],
    "Case-2-rx30.csv": [[0, -1.96, -116.60], [0, 50.00, -86.60], [0, 1.34, -22.32]],
    "Case-3-rx30_ry30.csv": [[-58.30, -1.96, -100.98], [-43.30, 50.00, -75.00],
                             [-11.16, 1.34, -19.33]],
    "Case-4-rx30_rz15.csv": [[0.51, -1.89, -116.60], [-12.94, 48.30, -86.60],
                             [-0.35, 1.29, -22.32]],
}
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def report(label, expected, computed):
    error = np.linalg.norm(np.asarray(computed) - np.asarray(expected), axis=1)
    print(f"\n  {label}")
    for m in range(3):
        print(f"    M{m + 1} expected {np.round(expected[m], 2)}, "
              f"localized {np.round(computed[m], 2)}, error {error[m]:.2f} mm")
    return error


class SimulatedReadoutTests(unittest.TestCase):
    """Synthetic readouts where the exact answer is known, including overlaps."""

    def test_noise_free_with_overlaps(self):
        # Home pose: M1 and M2 share z = -100, all three share x = 0.
        truth = M_ROBOT + [0.3, -0.4, 0.7]
        result = localize_markers(*simulate_readout(truth))
        error = report("simulated, noise-free, overlapping peaks", truth,
                       result["markers_mri"])
        self.assertLess(error.max(), 0.5)

    def test_noisy_weak_marker(self):
        # Rotated pose with readout noise like the real files and a weak M3.
        R = Rotation.from_euler("xz", [30, 15], degrees=True).as_matrix()
        truth = (R @ M_ROBOT.T).T + [2.0, -3.0, 4.0]
        result = localize_markers(*simulate_readout(
            truth, areas=(3.0, 1.0, 0.4), noise_sd=0.035, seed=3))
        error = report("simulated, noise 0.035, weak M3", truth, result["markers_mri"])
        self.assertLess(error.max(), 2.0)


class ProvidedReadoutTests(unittest.TestCase):
    """The four scanner readouts supplied with the assignment."""

    def test_hand_predictions_match_rotations(self):
        for name, (_, R) in CASES.items():
            np.testing.assert_allclose(predicted_markers(R), HAND_PREDICTIONS[name],
                                       atol=0.006)

    def check_case(self, name):
        label, R = CASES[name]
        expected = np.array(HAND_PREDICTIONS[name], float)
        result = localize_file(os.path.join(DATA, name))
        error = report(f"{name}: {label}", expected, result["markers_mri"])

        F = mri_to_robot(result["markers_mri"])   # Task 1 on the localized markers
        rotation_error = np.degrees(np.linalg.norm(
            Rotation.from_matrix(F[:3, :3].T @ R.T).as_rotvec()))
        print(f"    rotation recovered by Task 1 within {rotation_error:.2f} deg")

        self.assertLess(error.max(), 2.5)
        nearest = np.linalg.norm(result["markers_mri"][:, None] - expected[None], axis=2)
        np.testing.assert_array_equal(nearest.argmin(axis=1), [0, 1, 2])
        self.assertLess(rotation_error, 2.0)

    def test_case1_ideal_home(self):
        self.check_case("Case-1-ideal_home.csv")

    def test_case2_rx30(self):
        self.check_case("Case-2-rx30.csv")

    def test_case3_rx30_ry30(self):
        self.check_case("Case-3-rx30_ry30.csv")

    def test_case4_rx30_rz15(self):
        self.check_case("Case-4-rx30_rz15.csv")


if __name__ == "__main__":
    unittest.main(verbosity=2)
