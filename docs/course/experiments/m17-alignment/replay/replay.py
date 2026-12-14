"""Replay one post-hoc failure and its M8 non-trigger control; no other clips."""
from pathlib import Path
import argparse
from hashlib import sha256
import json
import sys
import numpy as np

# Resolve siblings in this repository, independent of cwd or PYTHONPATH.
EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(EXPERIMENTS / "challengers"), str(EXPERIMENTS)]
from check_assets import verify

import guarded_residual as frozen
import guard_crosscheck as trial
import isolate_spike
from archived_clips import decode
from check_visible_background import _red
from paired_study import measure
from frame72_audit import audit


def digest(module):
    return sha256(Path(module.__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--examples', type=Path, default=EXPERIMENTS.parents[2] / 'examples' / 'prove_m')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--render',action='store_true',help='Regenerate the plate and lossless animation using Pillow')
    args=parser.parse_args()
    if not __debug__:
        parser.error("Verification requires assertions. Run without -O.")
    verify()
    assert digest(frozen)=='8966951a674156996deb2838eeaa4061680f53ce7c11e3c2c670c4af0f40eb3d'
    assert digest(isolate_spike)=='e598aa81abc8e6ba69796d73ac40d784fa127c4f96f9b9d80eb7a2f743f9fe23'
    expected=json.loads(Path(__file__).with_name('expected.json').read_text())
    assert digest(trial)==expected['source_sha']
    args.out.mkdir(parents=True,exist_ok=False)
    for cid in (8,17):
        data=decode(args.examples,cid)
        a,b,idx=[data[k] for k in ('overlay','baseline','frames')]
        m=_red(a)
        for arr in (a,b,m):arr.setflags(write=False)
        notes=[]
        g,edited=frozen.recover(a,m,b)
        p,used=trial.recover(a,m,b,audit=notes)
        for candidate,edits in ((g,edited),(p,used)):
            assert not (edits&~m).any()
            np.testing.assert_array_equal(edits,(candidate!=b).any(-1))
        event=[v['t'] for v in notes if v['accept']]
        assert event==([72] if cid==17 else [])
        if cid==8:np.testing.assert_array_equal(g,p)
        signature=sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
        perf=expected['clips'][str(cid)]
        meta=dict(provenance=data['blob'], yuv_sha256=data['yuv_sha256'], rgb_hash=signature,exact_match=signature==perf['sha_rgb'],accepted=event,mask=int(m.sum()))
        assert meta['mask']==perf['mask']
        print(cid,'accepted',event,'exact RGB match',meta['exact_match'],flush=True)
        # Neither G nor GX has access to the reference, clip ID, or evaluation frame.
        if cid==17:
            evidence=audit(a,m,b,g,p,lambda:data['reference'])
            scores = evidence['score_f72']
            assert all(abs(v - perf[k]['f72']) < 1.e-3 for k, v in scores.items())
            (args.out/'frame72.json').write_text(json.dumps(evidence,indent=2)+'\n')
            if args.render:
                from plate import render
                render(data,g,p,data['reference'],args.out)
                verify(args.out)
                name = 'DEV_M17_f72.json'
                published = json.loads((Path(__file__).resolve().parent.parent / name).read_bytes())
                rendered = json.loads((args.out / name).read_bytes())
                same = published['panel_sha256'] == rendered['panel_sha256']
                print('All 45 regenerated crops identical to published crops:', same)
                if meta['exact_match'] and not same:
                    raise ValueError('Exact prediction but mismatching gallery panels')
        ref=data['reference']
        for name,pred in (('B',b),('G',g),('GX',p)):
            details,frames=measure(pred,ref,m,(pred!=b).any(-1),b,idx)
            details['f72']=float(frames['l1'][72]/(3*m[72].sum()))
            meta[name]=details
            for key in ('mae','temporal','f72'):
                assert abs(details[key]-perf[name][key])<1.e-3, (name,key,details[key],perf[name][key])
            print(cid,name,details,flush=True)
        (args.out/('M%04d.json'%cid)).write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':main()
