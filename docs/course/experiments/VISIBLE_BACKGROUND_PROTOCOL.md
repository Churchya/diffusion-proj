# Visible background return: frozen pilot protocol

Experimental only. Do not change the default video path, demonstration, or historical results.

Before viewing the two complete compressed proxies we froze:
- Baseline aa291785: lower middle panel of each comparison grid; never regenerate.
- Method file SHA-256: 395f75339e11316cccf10fe4de0eca5f960fab445f121bf2901168662e2f70de.
- M_0008 and M_0017, all 81 frames, 456x256 pixels per panel. Remove the top
  33 rows of every panel identically to exclude labels. Derive an estimated
  foreground from the top-left display tint: R > 102, R-G > 64, R-B > 64.
  This can miss foreground and label naturally red objects. No alpha maps.
- Process the input and baseline only. Read the bottom-right GT independently
  for *scoring* after recovery. All rejection/fallback pixels remain in the
  denominator. MAE = sum RGB absolute error / (3 x estimated masked pixels).
- Both clips must individually reduce that MAE at least 10%, use a visible
  source for at least 25% of estimated mask pixels, change zero channels
  outside the mask and degrade by >1 on the 0-255 MAE scale on at most 10%
  of frames with a nonempty mask. A pass is permission for raw trials only,
  not a production claim. A fail means keep the method out of the main demo.
- The five-frame strips helped choose the cases. These two montages are not a
  holdout and cannot estimate average performance on the real benchmark.
- The independent synthetic control uses five photos selected by filename
  SHA-256 ranking, a known integer camera pan and a moving rectangle. Require
  coverage >=60%, MAE at most half the masked mean fallback and zero outside
  changes. Permanent occlusion, cuts and incompatible donors must abstain.

Packaging note (after scoring): the script was copied without the extra
blank line at EOF. The distributed LF script hashes to SHA-256
8dc99f989bc561f1c9b1598d6124500ae163addfca1ffa41fe496116ea11b219.
Append one LF byte to reproduce the original hash above. No code changed.
