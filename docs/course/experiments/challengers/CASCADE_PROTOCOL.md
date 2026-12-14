# Exploratory support cascade: frozen before Atlas2 regression readout

Input to both calls: exactly the same observed RGB, mask and fallback.
Route by Atlas2's Boolean support, never by its RGB difference to baseline.
At supported pixels use Atlas2, even when its value equals the fallback.
At every other pixel retain Guard exactly. The union of their support maps is
the only output support. Invariant: outside-mask output equals fallback.

The first atlas and Guard regression results were known. No Atlas2 regression
scores or images were inspected by this method's author before committing this
rule. No new parameters, scene-specific thresholds or iterative selection.
Any result is a post-hoc exploratory regression and needs separate confirmation.
No access to the sealed confirmation set in this experiment.

Dependencies: guarded_donor_atlas.py (bbed9b8f), donor_atlas.py (f19583ca),
guarded_residual.py (8966951a), and aligned_background.py, visible_background.py.
Exact normalized LF hashes in cascade.sha256.
