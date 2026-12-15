"""Read-only black-box checks of Study B's generator. No CORNE file access."""
import unittest

import numpy as np
from robust_controls import MODES, render, supplied, make_baseline


def synthetic_environment(moving, variable):
    # Every signal is generated here. No real source IDs, labels or score data.
    rng = np.random.default_rng(3459)
    bg = rng.integers(1,251,(208,288,3),dtype=np.uint8)
    panel = rng.integers(1,251,(108,90,3),dtype=np.uint8)
    y,x = np.indices((40,44))
    m = ((y-19)**2/18**2+(x-21)**2/18**2 < 1)
    cut = np.stack([x*2,y*3,y],axis=-1).astype(np.uint8)
    return render((bg,panel,cut,m),dict(seed=5133,moving_panel=moving,variable_light=variable))


def nearest_targets(src, m, poses, t, y, x):
    # Independent vectorized world-coordinate oracle, not the candidate aligner.
    world_y = y + poses[t,0]
    world_x = x + poses[t,1]
    qy = world_y[None] - poses[:,0,None]
    qx = world_x[None] - poses[:,1,None]
    T,H,W=m.shape
    valid = (qy>=0)&(qx>=0)&(qy<H)&(qx<W)
    qy, qx = qy.clip(0,H-1), qx.clip(0,W-1)
    index = np.arange(T)[:,None]
    valid &= ~m[index, qy, qx]
    num = np.zeros((len(y),3))
    den = np.zeros(len(y))
    count=0
    for sign in (-1,1):
        gap=(index-t)*sign
        score=np.where(valid&(gap>0),gap,T+1)
        winner=score.argmin(axis=0)
        to=np.flatnonzero(score.min(axis=0)<T)
        donor=winner[to]
        w=1./np.abs(donor-t)
        num[to]+=w[:,None]*src[donor,qy[donor,to],qx[donor,to]]
        den[to]+=w
        count+=len(to)
    seen=den>0
    # The actual fixture stores spatial + temporal donor mixtures in its
    # float32 blur buffer before rounding half-way cases to uint8.
    d64=num[seen]/den[seen,None]
    d32=d64.astype(np.float32)
    diff=np.rint(d64)!=np.rint(d32)
    if diff.any():
        assert (np.abs(np.mod(d64[diff],1.)-.5)<1.e-10).all()
    return seen,np.rint(d32).astype(np.uint8),count


class TestGenerator(unittest.TestCase):
    def test_hidden_donors_cannot_influence_fill(self):
        src,truth,_,poses=synthetic_environment(True,True)
        for mode in MODES:
            m=supplied(truth,mode)
            poisoned=src.copy()
            poisoned[truth|m]=255-poisoned[truth|m]
            for strong in (False,True):
                with self.subTest(mode=mode,strong=strong):
                    original,c=make_baseline(src,truth,m,poses,strong)
                    out,k=make_baseline(poisoned,truth,m,poses,strong)
                    np.testing.assert_array_equal(out[m],original[m])
                    np.testing.assert_array_equal(out[~m],poisoned[~m])
                    self.assertEqual(c,k)

    def test_temporal_sources_and_pose_sign(self):
        for motion in (False,True):
            src,truth,ref,poses=synthetic_environment(motion,motion)
            for mode in MODES:
                with self.subTest(mode=mode,motion=motion):
                    m=supplied(truth,mode)
                    out,meta=make_baseline(src,truth,m,poses,True)
                    masked=truth|m
                    count,missing=0,0
                    for t in range(len(src)):
                        y,x=np.where(m[t])
                        seen,pred,n=nearest_targets(src,masked,poses,t,y,x)
                        observed=out[t,y[seen],x[seen]]
                        np.testing.assert_array_equal(observed,pred)
                        if not motion:
                            np.testing.assert_array_equal(observed,ref[t,y[seen],x[seen]])
                        count+=n
                        missing+=int((~seen).sum())
                    self.assertGreater(count,0)
                    self.assertEqual(count,meta["temporal_samples"])
                    self.assertEqual(missing,meta["no_temporal_support"])

    def test_uneditable_mae_decomposition(self):
        src,truth,ref,poses=synthetic_environment(False,True)
        m=supplied(truth,"eroded")
        omitted=truth&~m
        self.assertTrue(omitted.any())
        for strong in (False,True):
            pred,_=make_baseline(src,truth,m,poses,strong)
            err=np.abs(pred.astype(np.int16)-ref)
            missed=np.abs(src.astype(np.int16)-ref)
            assert err[truth].sum()==err[m&truth].sum()+missed[omitted].sum()
            np.testing.assert_array_equal(pred[omitted],src[omitted])


if __name__=="__main__":
    unittest.main()
