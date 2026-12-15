"""Independent tests of the fractional/shot control and paired scorecard."""
import unittest

import numpy as np

import paired_b as paired
import stress_fixture as sim


class TestFractionalDonors(unittest.TestCase):
    def test_footprint_all_taps(self):
        # A sample at x=1.2,y=1.7 involves four tabulated taps.
        rgb = np.arange(48,dtype=np.uint8).reshape(4,4,3)
        m = np.zeros((4,4),bool)
        ids = np.array([4])
        fn = lambda: sim.bilinear(rgb,m,np.array([1.7]),np.array([1.2]),ids)
        used,p = fn()
        np.testing.assert_array_equal(used,ids)
        z = .24*rgb[1,1]+.06*rgb[1,2]+.56*rgb[2,1]+.14*rgb[2,2]
        np.testing.assert_allclose(p[0],z)
        for ij in [(1,1),(1,2),(2,1),(2,2)]:
            m[ij] = True
            self.assertEqual(len(fn()[0]),0)
            m[ij] = False

    def test_hidden_values_do_not_matter(self):
        rng = np.random.default_rng(120)
        src = rng.integers(0,256,(9,31,37,3),dtype=np.uint8)
        mask = np.zeros(src.shape[:-1],bool)
        for t in range(len(mask)):
            mask[t,6:19,1+2*t:12+2*t] = True
        moves = rng.uniform(-1.,1.,(len(mask),2))
        shots = np.arange(len(mask))//5
        def make(data):
            spatial = sim.spatial_fill(data,mask)
            cam,stats = sim.camera_fill(data,mask,moves,shots,spatial)
            self.assertGreater(stats["valid_donors"],0)
            return spatial, cam
        orig = make(src)
        altered = src.copy()
        altered[mask] = 255-altered[mask]
        for a,b in zip(orig,make(altered)):
            np.testing.assert_array_equal(a,b)
        altered = src.copy()
        altered[shots==0] = 255-altered[shots==0]
        for a,b in zip(orig,make(altered)):
            np.testing.assert_array_equal(a[shots==1],b[shots==1])

    def test_no_visible_time_and_no_crossing_cut(self):
        # No within-shot candidate; an illegal earlier/later donor is tempting.
        mask = np.zeros((2,12,20),bool)
        mask[0,2:5,3:7] = True
        mask[1,5:8,8:12] = True
        raw = np.full((2,12,20,3),255,np.uint8)
        raw[0] = 0
        poses = np.zeros((2,2))
        spatial = sim.spatial_fill(raw,mask)
        out,a = sim.camera_fill(raw,mask,poses,[0,1],spatial)
        self.assertEqual(a["valid_donors"],0)
        self.assertEqual(a["spatial_fallback"],24)
        np.testing.assert_array_equal(out,spatial)
        _,a = sim.camera_fill(raw,mask,poses,[0,0],spatial)
        self.assertEqual(a["valid_donors"],24)
        self.assertEqual(a["taps"],96)


class TestSceneInference(unittest.TestCase):
    def test_seed_and_unit(self):
        self.assertEqual(paired.bootstrap_sha256(),
                         "a5f50ec28265f5f130256ab5d82c6bd54ab89d4d931f79d27f1f4c20fd9d5c10")
        cells = list(range(8))*4
        self.assertEqual(paired.interval(cells,cells,"confirmation"),(3.5,3.5))
        self.assertEqual(paired.interval([0]*8,list(range(8)),"validation"),(None,None))
        with self.assertRaisesRegex(ValueError,"four scenes"):
            paired.interval([0]*31,cells[:-1],"confirmation")

    def test_cell_pairing_and_scene_order(self):
        cells = [1,3]*4
        delta = [-4,0,-2,1,2,5,0,7]
        q = paired.interval(delta,cells,"confirmation")
        idx = paired.indices()
        draws = np.array([delta[i] for i in (0,2,4,6)])[idx[:,1]].sum(axis=1)
        draws += np.array([delta[i] for i in (1,3,5,7)])[idx[:,3]].sum(axis=1)
        np.testing.assert_allclose(q,np.percentile(draws/8,[2.5,97.5]))
        q2 = paired.interval([-v for v in delta],cells,"confirmation")
        np.testing.assert_allclose(q2,[-q[1],-q[0]])


if __name__=="__main__":
    unittest.main()
