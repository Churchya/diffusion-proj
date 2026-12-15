# C. Does the correction survive a change in the simulator?

This is a small counterexample search, not another leaderboard. It is independent
of Study B's CORNE assets and uses no video or diffusion output. Four deterministic
procedural worlds (seeds 691, 1291, 3079, 4951); × four **nested**, paired
conditions; × three initial fills. The four worlds are the units. There are not
48 independent observations. No confidence test with four worlds.

## Fixed before candidate nomination

Each sequence is 19 frames of 148 × 226 RGB pixels. A textured foreground moves
across a procedural background. The supplied mask is exact. The first condition
uses a continuous non-integer camera trajectory. In condition 2 the texture also
deforms in a localized region. In condition 3 a soft moving shadow spills beyond
the target. Condition 4 swaps to an unrelated texture at frame 9 (zero-based)
and resets the camera, retaining the deformation and shadow. A hard cut is
not a temporary occlusion. None of these cases is raw model inference.

1. Spatial: fill concealed pixels by nearest visible pixels, then spatially blur
   with sigma 2.15. Never smooth the unfilled target into its own erasure.
2. Camera: nearest earlier/later visible samples redistributed by known camera
   translations. A candidate donor is legal only with all four bilinear taps
   in bounds, visible, and in the same shot. Assert before mixing, then
   inverse-time mix directions and use spatial fill if neither works. This
   constructed baseline has privileged camera motion and cut labels. It knows
   neither the local deformation nor the cast shadow. Both erasers are built
   from observation and masks, not from reference pixels.
3. Perfect: a **negative control only**. Supply the generated clean reference
   *inside* the target and original observed pixels outside. A change inside
   is necessarily error. It is deliberately constructed with the answer, not
   a real eraser, not a baseline in either recovery comparison, and never
   included in a recovery mean, ranking, or acceptance rule.

A separate cut intervention repeats only condition 4 with the camera fill,
changing just the pre-cut texture. Assert that observed pixels, mask, clean
target and filled input on and after the cut are byte-identical in both runs.
A post-cut prediction change indicates dependence on unrelated preceding
content, **not necessarily a worse output**. The change could arise through
whole-clip statistics rather than directly copying texture.

## Execution and report

- All entrants use the exact same implementation hashes as the Study B transfer
  lock. No diagnostic runs or candidate feedback before that lock. Only three
  independent arrays enter inference: observation, exact mask, initial fill.
  No condition IDs, cut or motion information are provided.
- Per world and condition, compute masked RGB MAE and signed change against
  the *same* spatial or camera fill. Average worlds equally, grouping by
  condition and fill. Present perfect-input damage separately as absolute MAE,
  not a percentage. Report all identity outputs and declarations of no support
  separately, count scenes with a degradation greater than 1 RGB MAE and
  record any exterior changes as invalid.
- For the cut intervention, report post-cut prediction MAE against the paired
  prediction, fraction of true post-cut pixels with any RGB difference and
  fraction with a channel difference greater than three. Report how many
  worlds have a nonzero difference. Do not combine with other MAEs.
- Report residual outside the object due to shadow separately: a method can
  preserve every exterior pixel and still fail to remove an external shadow.
- Freeze fixture hashes, RNG, diagnostics and source before opening the
  transfer study. Keep each first readout including failures. The analysis is
  descriptive only: do not relabel the winner of Study A or change the default.
