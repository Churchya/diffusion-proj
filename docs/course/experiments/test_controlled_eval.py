"""Numerical, no-leakage and safety checks for the optional regression harness."""
import unittest

import numpy as np

from control_sequences import fallback
from run_candidate import diagnostics, run_clip
from mask_sensitivity import score, masks


class EvidenceContracts(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(214)
        self.image=rng.integers(0,256,(4,40,56,3),dtype=np.uint8)
        self.object=np.zeros(self.image.shape[:-1],bool)
        self.object[:,10:20,10:20]=True

    def test_pure_fill_ignores_hidden_content(self):
        hidden=self.image.copy()
        hidden[self.object]=255-hidden[self.object]
        np.testing.assert_array_equal(fallback(self.image,self.object,0),
                                      fallback(hidden,self.object,0))

    def test_outside_identity(self):
        out=fallback(self.image,self.object,.2)
        np.testing.assert_array_equal(out[~self.object],self.image[~self.object])

    def test_projection_direction(self):
        gt=np.full_like(self.image,120)
        overlay=np.full_like(self.image,110)
        overlay[...,0]+=115
        for val,expected in ((120,0.),(140,.25),(200,1.),(240,1.),(40,0.)):
            pred=gt.copy()
            pred[self.object]=val
            q=diagnostics(pred,gt,self.object,overlay,gt)
            self.assertAlmostEqual(q["fg_projection"],expected,places=5)
            self.assertEqual(q["fg_support"],4*6*6)
            self.assertEqual(q["outside_changed_pixels"],0)

    def test_no_false_ghost_zero(self):
        x=self.image
        q=diagnostics(x,x,np.zeros_like(self.object),x,x)
        self.assertIsNone(q["fg_projection"])
        self.assertEqual(q["fg_support"],0)

    def test_prediction_has_no_gt_argument(self):
        class OrderedAccess(dict):
            inferred=False
            def __getitem__(self,key):
                if key=="reference" and not self.inferred:
                    raise RuntimeError("Reference was accessed before prediction")
                return super().__getitem__(key)
        data=OrderedAccess(mask=self.object,overlay=self.image,baseline=self.image.copy(),
                           reference=self.image.copy(),frames=np.arange(4))
        def no_op(src,m,b):
            self.assertFalse(np.shares_memory(src,data["overlay"]))
            self.assertFalse(np.shares_memory(b,data["baseline"]))
            self.assertFalse(np.shares_memory(m,data["mask"]))
            data.inferred=True
            return b,np.zeros_like(m)
        result,_=run_clip(no_op,data,"demo",None,False)
        self.assertEqual(result["X"]["mae"],0)
        self.assertEqual(result["X"]["temporal"],0)

    def test_no_cancellation_in_edge_residual(self):
        pred=np.zeros_like(self.image)
        pred[:,:,14:]=100
        gt=100-pred
        q=score(pred,gt,self.object)
        self.assertEqual(q["gradient_ratio"],1.)
        self.assertAlmostEqual(q["edge_mae"],200*10/180)

    def test_masks_partition(self):
        overlay=np.zeros_like(self.image)
        overlay[self.object]=[165,50,50]
        overlay[0,10:20,10:20]=0
        parts=masks(overlay,np.zeros_like(overlay))
        self.assertEqual(parts["transient_core"].sum(),3*6*6)
        self.assertFalse((parts["transient_core"]&parts["uncertain"]).any())
        np.testing.assert_array_equal(parts["all"],parts["transient_core"]|parts["uncertain"])


if __name__=="__main__":
    unittest.main()
