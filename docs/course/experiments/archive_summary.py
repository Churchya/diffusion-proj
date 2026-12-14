"""Read already-scored summary and frame totals. No decoder or model needed."""
import argparse
import csv
import json
from pathlib import Path


def metrics(folder):
    d = json.loads((folder / 'heldout.json').read_bytes())
    m = d['evaluation']['means']
    records = d['records']
    def gain(items):
        return 100*(1-sum(r['V2']['mae'] for r in items)/sum(r['B']['mae'] for r in items))
    total_gain = gain(records)
    pairs = {r['clip']: gain([r]) for r in records}
    influence = {r['clip']: gain([v for v in records if v is not r]) for r in records}
    largest = min(influence, key=influence.get)
    with (folder / 'heldout.csv').open(encoding='utf8', newline='') as fh:
        rows = list(csv.DictReader(fh))
    def frame_details(r):
        n = int(r['mask_pixels'])
        result = dict(clip=r['clip'], frame=int(r['frame']), mask_pixels=n)
        for k in ('B', 'V1', 'V2'):
            result[k] = int(r[k+'_l1'])/(3*n)
        result['V2_delta'] = (int(r['V2_l1'])-int(r['B_l1']))/(3*n)
        result['worse_by_over_one'] = int(r['V2_l1'])-int(r['B_l1']) > 3*n
        return result
    stats = [frame_details(r) for r in rows if int(r['mask_pixels']) > 0]
    geo = json.loads((folder / 'geometry.json').read_bytes())
    cross = {r['clip']: r for r in geo['records']}
    assert all(cross[r['clip']]['mp4_yuv_sha256'] == r['yuv_sha256'] for r in records)
    assert sum(x['worse_by_over_one'] for x in stats)==m['V2']['worse_over_one']
    return dict(
        note='Compressed archive regression. Geometric correction for 5,13,38; all frames rerun. Original thresholds unchanged.',
        scores=m, scored_frames=len(stats), total_frames=len(rows), gain_vs_B_pct=total_gain,
        gain_per_clip_pct=pairs, n_at_least_1pct=sum(v>=1 for v in pairs.values()),
        leave_one_out_gain_pct=influence, largest_contributor=largest,
        exclusion_gain_pct=influence[largest],
        best_frame=min(stats, key=lambda x:x['V2_delta']),
        worst_frame=max(stats, key=lambda x:x['V2_delta']),
        nearest_to_plus_one=min(stats, key=lambda x:abs(x['V2_delta']-1)),
        threshold_sensitivity=[x for x in stats if abs(x['V2_delta']-1)<.05],
        checks=d['evaluation']['checks'], rejected_clips=d['evaluation']['local_failures'],
        pass_stage2=d['evaluation']['passed'],
        preview_panels=sum(len(s) for r in cross.values() for s in r['mae'].values()),
        worst_preview_panel_mae=max(v for r in cross.values() for s in r['mae'].values() for v in s))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=Path(__file__).resolve().parent/'paired')
    print(json.dumps(metrics(p.parse_args().folder), indent=2, allow_nan=False))
