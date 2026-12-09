import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import numpy as np
import targeting_error_simulation as s
from geometry import transform_point
from mri_to_robot_transform import mri_to_robot, M_ROBOT

class Task7Tests(unittest.TestCase):
    def setUp(self):
        self.noise=s.standard_noise(300,42)
        self.points=s.PROSTATE_CENTER+np.array([[0,0,-20],[0,0,20]])
    def test_zero(self):
        s.run_verification()
        np.testing.assert_allclose(s.targeting_errors(self.points,s.registration_transforms(0,self.noise)),0,atol=1e-9)
    def test_translation(self):
        offset=np.array([1.,-2.,.5]); f=s.registration_transforms(1,np.tile(offset,(1,3,1)))
        np.testing.assert_allclose(transform_point(f[0],self.points[0]),self.points[0]-offset,atol=1e-9)
    def test_group_registration(self):
        f=s.registration_transforms(.5,self.noise[:10]); np.testing.assert_allclose(f,[mri_to_robot(M_ROBOT+.5*n) for n in self.noise[:10]])
    def test_vectorized(self):
        f=s.registration_transforms(.5,self.noise[:10]); np.testing.assert_allclose(s.targeting_errors(self.points,f),[[np.linalg.norm(transform_point(t,p)-p) for p in self.points] for t in f])
    def test_noise(self):
        n=s.standard_noise(20000,123).reshape(-1,9); np.testing.assert_allclose(n.mean(0),0,atol=.03); np.testing.assert_allclose(n.std(0),1,atol=.03); self.assertLess(np.max(np.abs(np.corrcoef(n,rowvar=False)-np.eye(9))),.04)
    def test_seeds(self):
        np.testing.assert_array_equal(self.noise,s.standard_noise(300,42)); self.assertFalse(np.array_equal(self.noise,s.standard_noise(300,43)))
    def test_invalid(self):
        with self.assertRaises(ValueError): s.registration_transforms(-1,self.noise)
        with self.assertRaises(ValueError): s.registration_transforms(1,np.zeros((3,3)))
    def test_workspace(self):
        p=s.workspace_candidates(10); self.assertTrue(np.all(s.inside_workspace(p))); self.assertGreater(len(s.workspace_grid(5)),len(s.workspace_grid(10)))
        for x in p: s.check_target_reachability(x)
    def test_surface(self):
        np.testing.assert_allclose(np.linalg.norm(s.sphere_surface(5)-s.PROSTATE_CENTER,axis=1),s.RADIUS)
    def test_search(self):
        with patch.object(s,'GRID_RESOLUTIONS',(15.,10.)),patch.object(s,'LOCAL_RESOLUTIONS',(2.,)):
            a,b,h=s.search_workspace(s.registration_transforms(1,self.noise))
        self.assertTrue(s.inside_workspace(a)); self.assertTrue(s.inside_workspace(b)); self.assertEqual(len(h),3)
        self.assertTrue(np.all(np.diff([r['best_p95_mm'] for r in h])<=1e-9)); self.assertTrue(np.all(np.diff([r['worst_p95_mm'] for r in h])>=-1e-9))
    def test_statistics(self):
        r=s.tre_statistics(np.arange(5.)); self.assertAlmostEqual(r['p95_tre_mm'],3.8); self.assertAlmostEqual(r['success_probability'],.8)
    def test_sweep_and_refinement(self):
        with patch.object(s,'SIGMA_STEP',.5),patch.object(s,'SIGMA_TOLERANCE',.01):
            rows,fail=s.gaussian_sweep(self.points,self.noise)
            self.assertEqual(rows[0]['sigma_mm'],0); self.assertTrue(rows[0]['both_pass'])
            for k,v in fail.items():
                b=s.refine_boundary(self.points,self.noise,v,k); self.assertLessEqual(b['bracket_width_mm'],.01); self.assertTrue(b['passing_result'][k+'_pass']); self.assertFalse(b['failing_result'][k+'_pass'])
    def test_validation(self):
        v=s.validate_sigma(.5,self.points,s.standard_noise(500,43)); self.assertEqual(v['trials'],500)
        for k in ('best','worst'):
            r=v[k]; self.assertLessEqual(r['success_ci_lower'],r['success_probability']); self.assertGreaterEqual(r['success_ci_upper'],r['success_probability'])
        with patch.object(s,'GRID_RESOLUTIONS',(15.,)):
            w=s.validate_workspace(.5,self.points,self.noise)
        self.assertLessEqual(w['best_p95_tre_mm'],w['worst_p95_tre_mm'])
    def test_exports_and_plots(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); rows=[s.evaluate_sigma(x,self.points,self.noise[:30]) for x in (0,.5)]; s.write_csv(p/'x.csv',rows); s.write_json(p/'x.json',rows); self.assertTrue((p/'x.csv').stat().st_size>0)
            h=[{'stage':'global','resolution_mm':10,'best_p95_mm':1,'worst_p95_mm':2}]
            with patch.object(s,'FIGURE_DIR',p): s.plot_results(rows,h,self.points,s.registration_transforms(1,self.noise[:30]),{})
            self.assertEqual(len(list(p.glob('*.png'))),4)

if __name__=='__main__': unittest.main()
