# Study B: analysis supplement

This analysis is fixed after inspecting parts of the eight public scenes, and
before opening any of the 32 other scenes. It does not change the generator,
the primary endpoint, or Study A. Study B is an exploratory stress test, not a
claim about a fresh diffusion run. Its erasers are *not* Video-OSOR outputs.

## Comparisons

- Unique unit: a three-source scene. All 17 frames and three variants travel
  together. The score for each mode is a mean of scene MAEs, not a pixel pool.
  Exact-mask MAE is the primary transfer readout. Erosion and dilation are
  reported as separate sensitivity checks, not two extra independent studies.
- Use both fixed erasers: the spatial nearest-visible fill and the
  spatiotemporal fill with known camera translations. Only the baseline
  assigned to that scene is used, both for the candidate input and paired
  comparison. The second is **not guaranteed better** under local motion or
  illumination change. Their cell means describe different scenes.
- Anchors: V2, SATR-G ("guard"), SATR-W ("illum"), W2. Also permit at most one
  independently nominated, frozen and validated entrant per development route
  (residual, occlusion, donor, compositor) by 04:30 Asia/Shanghai. Include
  *all* nominated entries passing the public input, output and dependency
  checks before the lock. No threshold optimization on the transfer set,
  ensembling of winners after inspection or promotion to the default.
  Other developmental variants are not transfer entrants.
- Report mean paired change in 8-bit RGB MAE from both the input eraser and
  SATR-G; negative favors the tested method. Show counts of better / tied /
  worse scenes and worse frames. For each mode, show all scenes, each of the
  six marginal strata and all eight three-bit cells. Each transfer cell has
  four scenes. A spatial panel in steady light combined with known camera
  translation can yield exactly zero baseline error; any positive candidate
  error then satisfies the strict test 20 * error > 21 * original. Preserve
  that test and separately show positive deltas on zero-error baselines,
  their actual magnitude, and absolute scene regressions greater than one.
- A declared abstention means zero supported pixels with nonempty supplied
  mask. Report unchanged predictions separately: declaring support can still
  round to identical RGB values. A fully eroded mask offers no editing choice;
  count this separately, not as abstention. No support does not prove why
  the algorithm withheld a change. Exterior equality means no RGB changes vs
  the baseline outside the supplied mask, not zero error there.
- Under erosion the uneditable error contribution uses **all true** pixels
  in the denominator. The conditional editable-region MAE excludes missing
  support. A zero-area editable, temporal or collateral region is marked
  unavailable, with contributing scene counts. Temporal error is a change in
  signed RGB residual on successive true-mask intersections, not a flicker
  probability or human judgment.

## Uncertainty and reproducibility

Use a paired scene-level stratified nonparametric bootstrap for deltas. Draw
four scene indices with replacement per transfer cell, 20,000 repetitions,
NumPy PCG64 seed 202612150430, cell order 0..7, within cell natural scene
order. Reuse the same indices for every method and mask variant. For each
subgroup retain its constituent cells; its relative frequencies stay fixed.
Report the 2.5 and 97.5 percentiles (linear interpolation). No CI on the
public development split: one scene per cell cannot measure variability.
This quantifies resampling sensitivity conditional on the constructed scenes
and equal cell proportions. It is not a population guarantee or a significance
test. Four examples per cell make cell intervals particularly unstable; no
multiplicity or winner adjustment is implied. No confidence claim on real
archive performance follows.

The source lock includes scorer, generator, this plan, tests, runners, methods
and dependencies; it is not a cryptographic timestamp. Source names and seeds
are fixed independently of score, and the same baseline, RGB, truth, mask and
reference checksums must be present across all methods. Keep all primary
results, procedural failures and any failed jobs; do not rerun for selection.
A later reproducibility command writes a different directory only.
