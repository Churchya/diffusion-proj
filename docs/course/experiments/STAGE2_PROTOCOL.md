# Frozen comparison / visible sources, stage 2

**Scope.** All eleven available compressed clips are identified by Git blob in
`archived_clips.py` at the aa291785 archive. They are *not* raw PROVE-M.
Both branches process the same displayed input with estimated masks. The
archived Video-OSOR bottom-middle panel is the common baseline and fallback.
Only the lower-right reference is used for scoring, never to register, fill,
choose a donor, select a clip or dispatch a different method.

**Split.** M_0008 and M_0017 are development only. We already inspected five
PNG thumbnails per clip in stage 1; no unseen source video remains. For the
other nine videos (1, 2, 3, 4, 5, 6, 7, 13, 38), discard frames 0, 20, 40,
60 and 80 from *all* inputs including possible donors. Test on the remaining
76 frames per video (684 frames total). These are held-out time points, not
independent scenes. Adjacent-frame metrics skip gaps. No comparison-grid test
frame may be examined before both candidates and the scoring code are frozen.

**Methods.** B = archived output; V1 = the unchanged integer translation and
observed-color agreement pilot; V2 = align visible texture at subpixel accuracy
and reject inconsistent neighborhoods. No new training, model inference,
test-time threshold selection or ground-truth-dependent gating. The V1 and V2
pools use the same nearby and distant frame indices. All clips use raw YUV420p
planes converted identically to RGB via integer BT.601, including development.
This removes differences between FFmpeg's RGB conversion paths. It is a new
paired evaluation, not a concatenation with the RGB scores in video.json.

**Measures.** Report all videos and aggregate with one vote per video.
- Primary: per-video, estimated-mask RGB absolute error / (3 x mask pixels),
  including fallback pixels. Report equal-video mean, changes from B and V1.
- Temporal diagnostic: same RGB absolute metric applied to differences of
  consecutive signed residuals (prediction minus reference) on the intersection
  of adjacent estimated masks. This tracks changes in error at fixed image
  positions; it is *not* optical-flow warping error or perceived flicker.
- Report reuse among estimated masked pixels, exact outside-mask equality
  with B, better/tied/worse frames, and counts worse than B by >1 MAE unit.
  Never drop empty or rejected clips silently; mark undefined scores explicitly.

**Pass only for a future raw study**, not deployment. On the nine videos V2
must reduce equal-video mean MAE by at least 5% against B and be better than
V1; improve over B by at least 1% in >=5 of 9 videos; not worsen either
equal-video mean temporal diagnostic against B or V1; not worsen any clip
by more than 5% MAE vs B or by >1 MAE unit on more than 10% of scored frames;
and produce zero outside-mask changes. Failing any check leaves V2 exploratory.

**Independent sanity controls.** Select the next twelve CORNE input photos by
SHA-256 filename order after the first five used in stage 1. Four integer-pan,
four rotating/zooming, four layered-parallax sequences. Insert a known moving
rectangle. A synthetic nearest-background fill, not OSOR, is the fallback.
Require V2 to beat or tie V1 on mean MAE over the eight non-translation clips.
On the independent permanently occluded control, require no reuse and no
other changes. Synthetic successes cannot compensate for real proxy failures.

**Decoder correction (no threshold or split changes).** Pixel count alone
cannot identify orientation. Use the pinned MP4 track dimensions and AVC
sample description, verified against the expected grid shape. M_0005,
M_0013 and M_0038 are portrait 768 x 912, each panel 256 x 456; the other
eight grids are 1368 x 512, each panel 456 x 256. Exclude the first 33 rows
of each panel in either orientation. Recompute B, V1 and V2 on all clips.
Earlier aggregate figures computed with one shared width are invalid.
