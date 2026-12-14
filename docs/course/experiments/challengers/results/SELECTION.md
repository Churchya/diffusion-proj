# Screening and one-shot transfer check

All figures here are diagnostics. None of these methods changes default model
inference; none of these tests re-runs a diffusion model. The nine compressed
archive scenes have already informed development. Alternative algorithms,
including illumination interventions, are exploratory. The two development
examples are not part of the nine; the eight controlled validation sequences
were available for development. Post hoc checks do not redefine the mask.

## Before opening the synthetic confirmation controls

1. Apply EVAL_PROTOCOL.md unchanged: lower equal-clip masked RGB MAE wins
   among candidates passing **all ten** archive checks; break exact ties by
   lower temporal error, then lower residual projection. The archive and this
   ranking are descriptive. Identify the best qualifying candidate without a
   retry if it later fails. The first eligible candidate is guarded SATR (G).
2. For the transfer check, keep G and the three separate safety alternatives
   SATR-W, W1, W2 only if each clears all archive checks, records zero exterior
   changes on validation and is no worse than V2 on the three validation
   means (MAE, temporal and residual projection). Always include the formal
   archive winner if it qualifies for validation. Additional entrants do
   not become winners by selective omission of failed checks. Report all
   screened variants and all confirmation candidates, including failures.
3. On exactly the sealed 24 sequences, compare the same nearest-fill control,
   V1, V2 and every shortlisted fixed implementation, with two extra permanent
   controls per candidate. Use every time step including fallbacks, maintain
   the exact split, and never select a candidate per sequence. The selector
   and the generator are frozen in control_sequences.py. Follow the original
   transfer checks: no aggregate MAE, temporal or residual-projection increase
   over V2, no changed channel beyond the provided mask, and no edits to
   either permanently occluded control. A fallback is **abstention**, not a
   recovered pixel. One execution per candidate/split, no tuning on this set.
4. Report camera condition means (pan, zoom, layered parallax, limited
   visibility) and the paired first readout. Temporal change is measured on
   signed errors at matching coordinates; it is not flow-warp error or a
   perceived flicker percentage. Foreground-color projection approximates
   residual color along the inverse-tint direction, not semantic ghosting.
   Report exterior equality against the input erasure separately from error
   against the clean reference. The permanent scene has no new visibility;
   copying the input there can yield high error while correctly abstaining.

## Separate risk evidence, never used to rewrite the formal ranking

- Show frame counts with MAE more than one unit worse than the video erasure,
  the worst regression, the number of clips improved by at least 1%, and
  the smallest gain after deleting one scene. No claim of population-level
  confidence, success on unrelated videos or production robustness.
- Present the same inferred-mask sensitivity analysis for every method. The
  transient interior is a heuristic, not a recovered true mask. Keep the
  full-mask result as the primary one. Compare adjacent RGB differences
  against reference to separate blur from better edge placement.
- The eight procedural pressure cases (two seeds each) are **development
  stress tests**, not the transfer check. Report at least unmarked shadow,
  changing illumination and the perfect-input case, even when a method
  fails. G is the provisional archive choice; SATR-W is the separate
  conservative example for this failure analysis. W1 and W2 are diagnostic
  alternatives. The sealed controls cannot justify switching this emphasis
  after seeing results. Do not change the public raw-inference default.
