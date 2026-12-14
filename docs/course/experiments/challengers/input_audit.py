"""Development input perturbations, not held-out confirmatory evidence.

Eight public validation sequences only. Disentangle overlay color from a known
user mask by reconstructing the exact occluder, not the hidden background.
Where the supplied mask is perturbed, score on the unchanged original mask.
No target reference, frame IDs or intervention labels are passed to recover.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from control_sequences import generate, load_object
from paired_study import measure


def untinted(corne, data):
    tint = data["overlay"]
    truth = data["mask"]
    cut, foreground = load_object(corne, data["source"]["distractor"])
    obs = tint.copy()
    # Each exact mask contains the *same* input foreground, translated only.
    for i, m in enumerate(truth):
        obs[i, m] = cut[foreground]
    recreated = np.clip(.55*obs[truth].astype(np.float32)+[115.,0.,0.],
                        0, 255).astype(np.uint8)
    np.testing.assert_array_equal(recreated, tint[truth])
    return obs


def case_metrics(p, used, data, supplied):
    mask = data["mask"]
    base = data["baseline"]
    assert p.dtype == np.uint8 and used.dtype == np.bool_
    np.testing.assert_array_equal((p != base).any(axis=-1), used)
    assert not used[~supplied].any()
    q, _ = measure(p, data["reference"], mask, used & mask, base, data["frames"])
    return dict(mae=q["mae"], temporal=q["temporal"], covered=q["coverage"],
        outside_given=int(used[~supplied].sum()),
        outside_true=int(used[~mask].sum()), masked=int(mask.sum()),
        omitted=int((mask & ~supplied).sum()), extra=int((supplied & ~mask).sum()))


def scenarios(corne, data):
    m = data["mask"].copy()
    original = untinted(corne, data)
    yield "tint", data["overlay"].copy(), m
    yield "raw", original, m
    for op, name in ((binary_erosion, "erode"), (binary_dilation, "dilate")):
        yield name, original, np.stack([op(z, structure=np.ones((5,5),bool))
                                        for z in m])


def main():
    p = ArgumentParser()
    p.add_argument("--corne", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("modules", nargs="+")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    modules = {k:import_module(k) for k in a.modules}
    meta = {k:sha256(Path(v.__file__).read_bytes()).hexdigest()
            for k,v in modules.items()}
    records = []
    for name, data in generate(a.corne, "validation"):
        base = data["baseline"]
        for mode, obs, supplied in scenarios(a.corne, data):
            model_input = (obs, supplied, base)
            for z in model_input:
                z.setflags(write=False)
            result = dict(clip=name, scenario=mode, supplied=int(supplied.sum()))
            result['B'] = case_metrics(base, np.zeros_like(supplied), data, supplied)
            for k, module in modules.items():
                estimate, used = module.recover(*model_input)
                result[k] = case_metrics(estimate, used, data, supplied)
                if mode == "tint":
                    result[k]["prediction_sha256"] = sha256(estimate.tobytes()).hexdigest()
            print(name, mode, *(f"{k}={result[k]['mae']:.3f}" for k in ["B", *modules]), flush=True)
            records.append(result)
    summary = {}
    for mode in ("tint","raw","erode","dilate"):
        group = [row for row in records if row['scenario']==mode]
        assert len(group)==8
        summary[mode] = {}
        for k in ["B",*modules]:
            stats = {field:np.mean([row[k][field] for row in group])
                     for field in ("mae","temporal","covered")}
            stats.update({field:sum(row[k][field] for row in group)
                          for field in ("outside_given","outside_true","masked","extra","omitted")})
            summary[mode][k] = stats
    a.out.write_text(json.dumps(dict(split="validation", sha256=meta, summary=summary,
        records=records), indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
