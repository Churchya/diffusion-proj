# Post hoc mask sensitivity: never a new gate

The archived overlay is not an original binary mask. A red cabinet can
remain visible and still be mistaken for the erased subject. Examine the
five PNG previews of M_0005 separately, including frame 0 before the person
enters the sampled view; the previews remain excluded from all inference.

For every previously saved prediction, keep exactly the same frames and
pixels as in the canonical evaluation. Before reading any candidate-specific
stratified scores, define three reporting sets:

* All: the standard red heuristic.
* Transient core: a full 5x5 footprint inside the standard mask, plausible
  tinted RGB values (R >= 108 and both G,B <= 150; nominal clipping limits
  are 115 and 140, relaxed for compression), red at this screen coordinate
  in <=75% of scored input frames, and mean absolute overlay-to-baseline
  difference >16. These are approximate cues, not annotations. A tracking
  camera can make a stationary red object seem transient. Conditioning on
  an input-output difference can favor some kinds of edit and is not a
  replacement for original masks.
* Uncertain remainder: all other estimated red-mask pixels, including
  boundaries, persistent regions, and weak changes. Not necessarily errors.

Report MAE over each subset and horizontal/vertical RGB edge residual L1
over neighboring pixels with both endpoints inside that subset. Also report
the ratio of predicted to reference absolute gradient energy. A gradient
ratio close to one does not ensure edges are in the correct place; excessively
sharp or blurred outputs can both be wrong. Average equally over clips with
support and report the denominator, never assign a no-support clip a zero
score. None of these statistics can justify dropping a frame or altering
the candidate-selection or promotion rules.
