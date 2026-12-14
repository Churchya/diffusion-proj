# Independent post hoc proposal

This route was conceived after learning that compositor and donor can
both retrieve useful images yet have individual regression failures.
It uses no per-case gates. Both branches use a common middle frame but
different registration fits; test 5x5 agreement of their coordinate maps
and shrink incompatible RGB proposals toward the original result. This is
a post hoc *candidate*, never a prospectively blind model.

Freeze the defaults now. First check the two development clips and all
eight validation sequences. Require aggregate dev MAE < original B,
no >5% clip regression on dev, zero changes off mask, and mean validation
MAE not worse than V2. Only then run the nine regression sequences. No
threshold or algorithm changes after any evaluation. Apply the identical
published archive guard as for other candidates. Confirmatory synthetic
controls remain sealed until a cross-method decision is frozen.
