"""Dependency-free arithmetic check of the two frozen stress readouts.

No models, private imagery, NumPy or network access. This reconstructs scene
means and guard counts from integer sums; study.py verify also recomputes
all stratified intervals and the numeric tables with NumPy, SciPy and Pillow.
"""
from pathlib import Path
import csv
from hashlib import sha256
import json
from math import isclose
from statistics import fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE/"evidence"
SOURCE_LOCK = "04619b4d75f79d53b2b0fbd3b0593e0c1d1ada90f981fe5f703fee1e922bf9fd"
MODES = ("exact","eroded","dilated")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def table(name):
    with (ROOT/(name+".csv")).open(encoding="utf-8",newline="") as fp:
        return list(csv.DictReader(fp))


def same(row, checks):
    for k,v in checks.items():
        s = row[k]
        if v is None:
            require(s=="","Expected empty rate "+k)
        else:
            require(isclose(float(s),v,rel_tol=1e-12,abs_tol=1e-12),"Rate mismatch: "+k)


def verify():
    spec = load(HERE/"STUDY_B_LOCK.json")
    package = load(ROOT/"checksums.json")
    require(sha(HERE/"STUDY_B_LOCK.json")==package["lock"]==SOURCE_LOCK, "Wrong lock")
    for base,manifest in ((HERE,spec),(ROOT,package)):
        for name,h in manifest["files"].items():
            require(sha(base/name)==h,"Hash mismatch: "+name)
    names = list(spec["methods"])
    jobs = load(ROOT/"status.json")
    require(len(jobs)==3*len(names),"Missing job")
    actual = {(r["method"],r["split"]) for r in jobs if r["exit"]==0}
    require(actual=={(k,g) for k in names for g in ("validation","confirmation","procedural")},
            "Failed or incomplete run")
    ids = load(HERE/"sources.json")
    old = set(ids["previous_ids"])
    new = [name for row in ids["reserved"] for name in row["ids"]]
    require(len(set(new))==len(new)==120 and len(old)==90 and not set(new)&old,"Source collision")
    # Disjoint IDs do not prove distinct underlying scenes. Also reject exact
    # binary duplicates against the earlier fixture's published source hashes.
    shared = load(HERE.parent/"challengers"/"controls.json")["file_hashes"]
    b_hashes = set()
    for split in ("validation","confirmation"):
        inventory = load(ROOT/split/"inputs.json")
        for rec in inventory.values():
            b_hashes.update(rec["source_sha256"].values())
    require(len(b_hashes)==160 and not b_hashes.intersection(shared.values()),
            "Repeated or earlier binary source file")
    return names


def pairs(split,names):
    cases = [r for r in load(HERE/"sources.json")["reserved"] if r["split"]==split]
    manifest = load(ROOT/split/"inputs.json")
    scores = table(split)
    require(len(scores)==45*len(names),"Wrong number of summaries")
    runs = {}
    for name in names:
        obj = load(ROOT/split/name/"result.json")
        require(obj["inputs_sha256"]==sha(ROOT/split/"inputs.json"),"Method input drift")
        rows = obj["records"]
        require(len(rows)==3*len(cases)==len(manifest),"Incomplete case")
        runs[name] = {}
        for i,d in enumerate(rows):
            c = cases[i//3]
            mode = MODES[i%3]
            require((d["cell"],d["scene"],d["mode"])==(c["cell"],c["scene"],mode),"Pairing error")
            n, q = d["true_pixels"], d["frame_true_pixels"]
            base,pred = d["baseline"],d["prediction"]
            b,p = base["frame_abs_error"],pred["frame_abs_error"]
            require(sum(q)==n>0 and len(q)==len(b)==len(p)==17,"Area mismatch")
            require(d["changed_outside"]==0 and d["used_outside"]==d["changed_not_used"]==0,
                    "Support mismatch")
            require(base["omitted_error"]==pred["omitted_error"],"Omitted pixels changed")
            for s in (base,pred):
                require(s["abs_error"]==sum(s["frame_abs_error"])==
                        s["editable_error"]+s["omitted_error"],"Wrong integer error sum")
            require(sum(v-u>3*x for v,u,x in zip(p,b,q))==d["frames_worse_one"],"Frame guard")
            runs[name][d["scene"],mode] = d
    for r in scores:
        mode,name,group = r["mode"],r["method"],r["group"]
        key,value = (group.split("=") if group!="all" else ("all",None))
        selected = [c for c in cases if key=="all" or int(c[key])==int(value)]
        subset = lambda method:[runs[method][c["scene"],mode] for c in selected]
        rr = subset(name)
        require(all(a["baseline"]==b["baseline"] for a,b in zip(rr,subset("guard"))),"Wrong eraser")
        def mae(d,side):
            return sum(d[side]["frame_abs_error"])/(3*d["true_pixels"])
        b = [mae(d,"baseline") for d in rr]
        p = [mae(d,"prediction") for d in rr]
        g = [mae(d,"prediction") for d in subset("guard")]
        changes = [(d["prediction"]["abs_error"],d["baseline"]["abs_error"],3*d["true_pixels"]) for d in rr]
        same(r, dict(n=len(rr), B=fmean(b), candidate=fmean(p), G=fmean(g),
                delta_B=fmean(p)-fmean(b), delta_G=fmean(p)-fmean(g),
                wins=sum(x<y for x,y,t in changes), ties=sum(x==y for x,y,t in changes),
                severe=sum(20*x>21*y for x,y,t in changes),abs_gt_1=sum(x-y>t for x,y,t in changes),
                zero_B_worse=sum(x>y==0 for x,y,t in changes),
                identity=sum(d["changed_true"]+d["changed_extra"]==0 for d in rr),
                declared_abstain=sum(d["supported"]==0<d["supplied_pixels"] for d in rr),
                omit_contrib=fmean(d["prediction"]["omitted_error"]/(3*d["true_pixels"]) for d in rr)))
    return scores


def procedures(names):
    scores = table("procedural")
    require(len(scores)==len(names)*13, "Incomplete procedural test")
    for name in names:
        data=load(ROOT/"procedural"/name/"result.json")["records"]
        require(len(data)==52 and all(d["changed_outside"]==0 for d in data),"Procedural drift")
        for r in (s for s in scores if s["method"]==name):
            label = r["condition"]
            if r["test"]=="cross_cut_dependence":
                rows = [d for d in data if d["fill"]=="swap"]
                same(r,dict(worlds=4, influenced=sum(d["post_changed"]>0 for d in rows),
                            post_mae=fmean(d["post_delta_abs"]/(3*d["post_n"]) for d in rows)))
            else:
                cond,fill = (label,"perfect") if r["test"]=="perfect_input_damage" else label.split("_")
                rows = [d for d in data if d["fill"]==fill and d["condition"]==cond]
                p = fmean(d["abs_error"]/(3*d["target"]) for d in rows)
                b = fmean(d["initial_error"]/(3*d["target"]) for d in rows)
                same(r,dict(worlds=4,mae=p,identity=sum(d["changed"]==0 for d in rows),
                            worse_gt_one=sum(d["abs_error"]-d["initial_error"]>3*d["target"] for d in rows)))
                if fill=="perfect":
                    require(b==0 and not r["delta"], "Negative control reported as a recovery baseline")
                else:
                    same(r,dict(initial=b,delta=p-b))
            require({d["seed"] for d in rows}=={691,1291,3079,4951} and len(rows)==4,
                    "Paired worlds missing")
    return scores


if __name__=="__main__":
    methods=verify()
    pairs("validation",methods)
    primary=pairs("confirmation",methods)
    procedures(methods)
    print(f"Verified {len(methods)} methods, 32 transfer scenes x 3 masks, 4 procedural worlds.")
    print("True-mask MAE               exact    eroded   dilated")
    for method in ["input fill"]+methods:
        rows=[r for r in primary if r["group"]=="all" and r["method"]==
              (methods[0] if method=="input fill" else method)]
        k="B" if method=="input fill" else "candidate"
        print(f"{method:25}",*(f"{float(r[k]):8.3f}" for r in rows))
