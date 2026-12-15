# Illustration sample rule (not part of method selection)

Set before starting the first transfer run; chosen to illustrate a mechanism
and its limits, not to approximate the mean, guarantee a visually perfect
frame, or claim general superiority. Use Local Witness Transfer (LWT), the
candidate with lowest public exact-mask MAE. Keep frame 8 (the middle frame,
zero based), the entire field of view and the same RGB scale for each panel.

1. Among confirmation scenes with an independently moving panel and positive
   exact-mask improvement over their own input fill, order by absolute
   improvement in masked scene MAE, ascending, tie by scene ID. Use index
   (n-1)//2, zero based. If none exist, report this instead of a success panel.
2. Show the largest exact-mask regression by absolute scene MAE if above one
   RGB unit. Otherwise show the lower-median scene by remaining true-mask
   MAE on eroded-mask inputs, and call this specifically a mask-omission failure,
   not an algorithmic regression. Use the same (n-1)//2 rule. For maximum
   ties prefer the earliest ID. Report *all* exact-mask regressions and
   their absolute magnitudes separately, even below one or below 5 percent.

Re-render only for diagnostics. Require byte-identical observations, erasures,
masks, reference and predictions against the original run. The evaluation
uses synthetic clips constructed from third-party photos; no full or cropped
source image is needed to verify numerical results. Do not redistribute
photographs or their derivatives without confirmed rights.
