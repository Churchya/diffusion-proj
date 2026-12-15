"""CPU-only numerical and protocol guards; never loads a real image."""
import json
from pathlib import Path
import unittest

import numpy as np

import evaluate_b as ev
import robust_controls as rc


def toy(targets, excludes, baseline, prediction, reference):
    truth = np.array(targets, bool)[:, None, :]
    mask = np.array(excludes, bool)[:, None, :]
    rgb = lambda x: np.repeat(np.array(x, np.uint8)[:, None, :, None], 3, axis=-1)
    obs = rgb(baseline)
    return (dict(raw=obs.copy(), mask=mask, baseline=obs, reference=rgb(reference), truth=truth),
            rgb(prediction), mask.copy())


class Scores(unittest.TestCase):
    def setUp(self):
        self.case = {"scene":"R_0000", "cell":0}

    def test_signed_full_range_and_temporal(self):
        x = [[1, 1], [1, 1]]
        d, p, used = toy(x, x, [[1, 253],[253, 1]], [[0, 255],[255, 0]], [[255, 0],[0, 255]])
        r = ev.compare(self.case, "exact", d, p, used)
        self.assertEqual(r["prediction"]["mae"], 255.)
        self.assertEqual(r["prediction"]["temporal"], 510.)
        self.assertEqual(r["frames_worse_one"], 2)
        self.assertFalse(r["severe"])
        self.assertIsNone(r["prediction"]["extra_mae"])
        self.assertEqual(r["prediction"]["omitted_contribution"], 0.)

    def test_strict_thresholds(self):
        for new, severe, frames in [(20,False,0), (21,False,0), (22,True,1)]:
            d,p,used = toy([[1]], [[1]], [[20]], [[new]], [[0]])
            r = ev.compare(self.case, "exact", d, p, used)
            self.assertEqual(r["severe"], severe)
            self.assertEqual(r["frames_worse_one"], frames)
            self.assertIsNone(r["prediction"]["temporal"])
        d,p,used = toy([[1]], [[1]], [[0]], [[1]], [[0]])
        self.assertTrue(ev.compare(self.case, "exact", d, p, used)["severe"])

    def test_omission_is_in_denominator(self):
        d,p,used = toy([[1,1,1]], [[1,0,0]], [[30,60,90]], [[0,60,90]], [[0,0,0]])
        r = ev.compare(self.case, "eroded", d, p, used)
        self.assertEqual(r["baseline"]["mae"], 60.)
        self.assertEqual(r["prediction"]["mae"], 50.)
        self.assertEqual(r["prediction"]["editable_mae"], 0.)
        self.assertEqual(r["prediction"]["omitted_contribution"], 50.)
        d,p,used = toy([[1,1]], [[0,0]], [[100,10]], [[100,10]], [[0,0]])
        r = ev.compare(self.case, "eroded", d, p, used)
        self.assertIsNone(r["prediction"]["editable_mae"])
        self.assertEqual(r["prediction"]["mae"], 55.)

    def test_collateral_is_separate(self):
        d,p,used = toy([[1,0,0]], [[1,1,1]], [[30,3,5]], [[0,3,11]], [[0,0,0]])
        r = ev.compare(self.case, "dilated", d, p, used)
        self.assertEqual(r["prediction"]["mae"], 0.)
        self.assertEqual(r["prediction"]["extra_mae"], 7.)
        self.assertEqual(r["baseline"]["extra_mae"], 4.)
        self.assertEqual(r["changed_extra"], 1)
        self.assertEqual(r["extra_change_abs"], 18)
        self.assertEqual(ev.group([r])["changed_extra_fraction"], .5)

    def test_exterior_and_used_consistency(self):
        d,p,used = toy([[1,1]], [[1,0]], [[5,1]], [[4,0]], [[0,0]])
        with self.assertRaisesRegex(ValueError, "outside"):
            ev.compare(self.case, "eroded", d, p, used)
        p[~used] = d["baseline"][~used]
        for broken in (np.zeros_like(used),np.ones_like(used)):
            with self.assertRaisesRegex(ValueError, "support"):
                ev.compare(self.case, "eroded", d, p, broken)

    def test_scene_weights_not_pixels(self):
        rows = []
        for i,n,v in [(0,1,100),(1,100,0)]:
            x = [[1]*n]
            d,p,used = toy(x,x,[[30]*n],[[v]*n],[[0]*n])
            rows.append(ev.compare({"scene":str(i),"cell":i}, "exact", d,p,used))
        self.assertEqual(ev.group(rows)["prediction"]["mae"],50.)
        with self.assertRaisesRegex(ValueError,"paired"):
            ev.group(rows+rows)

    def test_candidate_receives_three_copies_only(self):
        d,p,used = toy([[1,1]],[[1,0]],[[90,70]],[[80,70]],[[0,0]])
        orig = {k:a.copy() for k,a in d.items()}
        def candidate(*inputs):
            self.assertEqual(len(inputs),3)
            raw, m, before = inputs
            for a in inputs:
                self.assertFalse(any(np.shares_memory(a,x) for x in d.values()))
            raw[:], m[:], before[:] = 10, False, 11
            return p, used
        ev.check_fn(candidate,d["raw"],d["mask"],d["baseline"])
        for k,a in orig.items():
            np.testing.assert_array_equal(d[k],a)

    def test_names_seeds_and_cells(self):
        cases = ev.verify_fixture()
        for split,n in [("validation",1),("confirmation",4)]:
            for cell in range(8):
                self.assertEqual(sum(c["split"]==split and c["cell"]==cell for c in cases), n)
        self.assertEqual(len({c["seed"] for c in cases}), 40)
        with self.assertRaisesRegex(ValueError,"public"):
            list(rc.generate(None,"confirmation"))

    def test_inventory_from_names_only(self):
        # Independent salted derivation, not an image or directory access.
        from hashlib import sha256
        spec = json.loads((Path(__file__).parent/"sources.json").read_bytes())
        prior = set(spec["previous_ids"])
        self.assertEqual(len(prior),90)
        for c in spec["reserved"]:
            seed = int.from_bytes(sha256(("robust-B-seed:"+":".join(c["ids"])).encode()).digest()[:8],"little")
            self.assertEqual(c["seed"],seed)
            self.assertFalse(prior.intersection(c["ids"]))


if __name__ == "__main__":
    unittest.main()
