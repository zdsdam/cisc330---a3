"""Independent checks for the ideal phantom workflow."""
import unittest
import numpy as np
from targeting_workflow import configuration, TARGETS
from mri_to_robot_transform import mri_to_robot
from geometry import transform_point


class WorkflowTests(unittest.TestCase):
    def test_home(self):
        p = configuration('Home')
        np.testing.assert_allclose(p['tip'], [0, 0, 0], atol=1e-9)
        np.testing.assert_allclose(p['markers'], [[0,-60,-100],[0,0,-100],[0,-10,-20]], atol=1e-9)

    def test_round_trips(self):
        for name, q in TARGETS.items():
            with self.subTest(target=name):
                p = configuration(name, q)
                np.testing.assert_allclose(p['tip'], q, atol=1e-9, rtol=0)
                self.assertAlmostEqual(p['needle_travel_mm'], np.sqrt(2*(q[0]**2+q[1]**2)))
                self.assertLessEqual(p['residual_mm'], 1e-9)

    def test_marker_positions(self):
        for name, (x,y,z) in TARGETS.items():
            with self.subTest(target=name):
                # Independent closed form, without the rotation or transform helpers.
                r = np.hypot(x,y)
                expected = [[60*x/r,60*y/r,z-r-100], [0,0,z-r-100], [10*x/r,10*y/r,z-r-20]]
                np.testing.assert_allclose(configuration(name,(x,y,z))['markers'], expected, atol=1e-9, rtol=0)

    def test_moving_frame(self):
        for name,q in TARGETS.items():
            p = configuration(name,q)
            d = np.hypot(q[0],q[1])
            np.testing.assert_allclose(transform_point(mri_to_robot(p['markers']),q), [0,-d,d], atol=1e-9, rtol=0)

if __name__ == '__main__':
    unittest.main()
