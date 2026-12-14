"""Demonstrate frame-level abstention versus per-pixel direct retrieval."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from run_candidate import load_fn


PIN = "8966951a674156996deb2838eeaa4061680f53ce7c11e3c2c670c4af0f40eb3d"


def build(extra):
    rng=np.random.default_rng(1206)
    h,w=96,176
    yy,xx=np.indices((h,w))
    wall=(110+gaussian_filter(rng.normal(size=(h,w,3))*68,(1.,1.,0.))).clip(0,255)
    wall[:,38:42]=[50,105,51]
    wall=np.rint(wall).astype(np.uint8)
    b=np.repeat(wall[None],9,axis=0)
    rgb=b.copy()
    m=np.zeros(b.shape[:3],bool)
    static=(np.abs(xx-36)<16)&(np.abs(yy-52)<24)
    fixed=np.repeat(static[None],len(m),axis=0)
    for i in range(len(m)):
        m[i]=static
        if extra:
            m[i] |= (np.abs(xx-(64+i*11))<11)&(np.abs(yy-52)<24)
        rgb[i,m[i]]=[194,50,38]
        b[i,static]=rng.integers(76,128,size=b[i,static].shape,dtype=np.uint8)
        b[i,m[i]&~static]=[97,117,69]
    return rgb,m,b,fixed


def main():
    fn=load_fn(Path(__file__).with_name("guarded_residual.py"),"recover",PIN)
    result=[]
    for extra in (False,True):
        a,m,b,static=build(extra)
        p,u=fn(a,m,b)
        assert not u[~m].any()
        np.testing.assert_array_equal(u,(p!=b).any(axis=-1))
        r=dict(moving_occluder_also_present=extra,static_candidates=int(static.sum()),
               changed_static=int(u[static].sum()), changed_moving=int(u[~static].sum()),
               outside=int(u[~m].sum()))
        result.append(r)
    print(json.dumps(dict(sha256=PIN,records=result),indent=2))


if __name__=="__main__":
    main()
