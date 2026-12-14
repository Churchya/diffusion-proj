# Post-archive protocol / independent evaluator

The Stage 2 holdout has already been scored. Preserve its exact frame IDs,
source exclusion, input masks and V1/V2 definitions, with the decoder
correction in STAGE2_PROTOCOL.md applied to all branches. Call these nine
clips a *regression panel*, never new scenes or original PROVE-M. No per-clip
parameter changes. The two historical development clips (8,17), plus
validation controls below, are available for training-free design. Freeze
each candidate implementation with SHA-256 before measuring on the nine.
If multiple versions are run, record them as exploratory and use independent
confirmation controls only once after selection. No clean references or IDs
to the candidate. Every method must operate on the same unmodified arrays
(overlay RGB, Boolean mask, archived output or synthetic fallback). Score
after inference, all fallback pixels included.

Geometry: per clip, mask RGB L1 mean over all channels and pixels across
frames, temporal mean L1 of signed residual differences at same pixel on
adjacent-frame mask intersections; skip gaps. Same-pixel residual change
is not warped flow error, perceptual quality or a flicker rate. Report
outside-mask channel changes and outside-mask MAE vs reference separately.
For the ghost diagnostic, reconstruct estimated source using inverse of
published red tint (subtract 115 from red; divide all by 0.55 and clip).
Use two-pixel-eroded masks with input-to-reference RGB Euclidean contrast
at least 45. Per valid pixel project (prediction-reference) on estimated
(source-reference), divide by the latter's squared norm, clamp to [0,1].
Report mean and support; never score zero support as a successful zero.
This is a foreground-color residual proxy, not semantic ghost detection.
Report signed per-clip deltas, worst frame and threshold failures, plus
leave-one-clip-out gains against B for concentration. All across-clip
means equally weighted, not pooled by pixels. No manual crop choice based
on gain beyond clearly marked best/worst cases. Use paired views with
the same origin, dimensions, frame and magnification, no retouching.

Archive advancement gate: all frozen Stage 2 gates against B and V1,
plus at least 2% lower equal-clip MAE than corrected V2, mean temporal
not worse than V2 and mean ghost proxy no worse than V2 (common valid
support). No clip may regress >5% vs B; no clip may have >10% scored
frames regressing by >1 MAE vs B; any outside-mask channel change fails.
Do not call improvement robust if dropping a single clip reverses it.
Choose for confirmation among valid candidates by lowest equal-clip
MAE (tie: temporal, then ghost). If none qualifies, label best failure
explicitly and do not promote it. Never use synthetic success to clear
a failed archive gate.

Fresh sanity data (not real videos, no new model inference). Exclude the
first 18 CORNE input filenames by SHA-256 filename order used for prior
controls. From the remainder, sort by SHA-256 of "diff-eval-3:" plus the
filename. Pair this sequence without overlap: one bg image and one
different photo's shot + mask_sam per sequence. First 8 pairs are
validation, next 24 are one-shot confirmation, next 2 are permanently
masked controls. Use the first four camera/occluder schedules cyclically:
wide pan, zoom/rotation, layered parallax, limited exposure. Fit foreground
mask and object from the second photo to a moving box. Generate 13 frames
per sequence, using the exact generated mask, not detector estimates. For
the fallback, fill by nearest visible pixel with mild spatial smoothing
and simulated residual foreground (alternate groups of four: 0% or 20%).
No clean target pixels may be copied into fallback behind the mask.
Ablate V1, V2 and a frozen challenger on identical controls, report
metrics per motion condition and across 24 equal-weight scenes. Independent
transfer check: at least tie V2 on overall MAE, no temporal or ghost-proxy
increase over V2, no changes to the permanent controls or outside masks.
These are auxiliary *synthetic* checks only. They cannot establish
performance on an actual model rerun or substitute for unseen raw scenes.
