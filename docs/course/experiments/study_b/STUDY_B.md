# Study B: disjoint imperfect-mask and changing-plane stress

Independent diagnostic extension to screening, not a revision of its decision.
This is a synthetic fixture. No new diffusion output or raw PROVE-M is involved.

## Freeze before the public development split

Use the 218 filenames in the local CORNE shot inventory (upstream except
000111.png). Remove SHA-256 filename order 0:18 and 80:84 plus **all** 68
names used in the previous controls, including validation and confirmation.
From the remaining 128 IDs sort by the byte digest SHA256("robust-B-v1:"+name).
Reserve groups of three from the first 120, in order: base background, panel
background, foreground shot plus SAM mask. Never pair or reuse a source ID
across scenes. The scenario seed is the little-endian unsigned 64-bit value
from the first eight SHA256 bytes of "robust-B-seed:"+the three names joined by
a colon. Record the actual list, seeds, and factor assignments in sources.json.

There are 8 open development scenes and 32 **unopened** transfer scenes; seal
before scoring the latter. Each block of eight uses the 2x2x2 factorial:
a textured panel fixed in the camera's world or independently translating;
steady light or sweeping spatial illumination plus an unmarked cast shadow;
spatial nearest-visible fill or a stronger fill combining nearby visible pixels
under **known integer camera translation**. One dev and four transfer scenes
per cell. These factors label different scenes; do not infer a causal treatment
effect from cell contrasts. Target object motion is independent. Always work
with raw RGB (not red overlays), 17 frames at 160 x 240, T=0,...,16.

On the *same scene*, evaluate three supplied masks: exact, eroded and dilated
with a 5x5 square. Ground truth is always evaluated on the identical true object
support. The reference contains the moving background, panel and illumination,
not the foreground or its cast shadow. Both synthetic erasers see only the
observation. They conservatively exclude all actually occluded locations in
addition to the supplied mask, even on the erosion check. This privileged
visibility veto, and the stronger fill's known camera translation, apply **only
to fixture construction** and are never passed to a restoration method. No
clean values behind the target may enter either baseline. Check every donor
center pre-interpolation; integer camera warps do not require neighboring
subpixel taps. Use the spatial fill where neither temporal direction has a
visible donor. Both fallbacks edit only inside the supplied mask. Record
exterior-pixel equality, counts of donor uses and their RGB/mask/input hashes.

Candidates receive only independent copies of (observed uint8 RGB, supplied
Boolean mask, uint8 erasure). No scene ID, seed, factors, reference, motion
labels, true mask or score at inference. Process all 17 frames. Returned
prediction is RGB uint8 plus Boolean supported/changed region. Changes outside
supplied mask invalidate the implementation. Report the irreducible contribution
from omitted true pixels under erosion, and collateral error on extras under
dilation, separately. An unchanged fallback is not observed recovery.

## Scores

One paired unit is a scene, never a frame, crop or pixel. Primary: true-mask
RGB MAE (absolute-error sum divided by three times true pixels, all frames,
including fallback pixels). Report exact, eroded and dilated separately,
equally weighting scenes, with per-scene outcomes, both eraser strata,
two motion strata, two lighting strata and all eight three-factor cells.
Also report MAE on the editable intersection and the uneditable contribution
(normalized over all true pixels), absolute temporal differences in signed
RGB residual on successive true-mask intersections, counts of frames worse
by >1, any scene regressing >5% from its own baseline, and changes inside
extra supplied mask pixels vs the baseline and reference. A stack of 32
scenes x 3 mask variants is still 32 scenes, not 96 independent observations.

No tuning on the 32 confirmation scenes. Lock an explicit method list with
source hashes after development; run all together once. Report every first
result, not just the method that wins. No per-scene method switching, no
repeats to optimize the result, no changing the preceding study's selection.
