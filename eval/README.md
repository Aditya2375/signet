# Browser pipeline check

Needs: WLASL metadata, downloadable test clips (about 61 of 258 still work), Chrome, Playwright.
1. Decode each clip: `ffmpeg -i clip.mp4 -vf fps=30,scale=-2:540 -q:v 3 frames/<id>/%04d.jpg`
2. `python3 run.py fixed` serves the repo and runs `harness.html` per clip.
3. `python3 score.py fixed` prints top-1, top-5 and tape accuracy.
`variants.py` compares input encodings offline from saved landmarks. The paths in the scripts point at /tmp; edit them for your machine.
`run.py` variants: `fixed` (shipped code), `base` (labels as-is, -2 for every missing slot; an approximation of the old site code, not an exact replica: on 25 clips its tick words matched the original pre-fix run on 18), `swap`, `fill0`. The harness reads `window.__swap` (default 1) and `window.__fill` (default 0). The published before-number (3.3% best-tick) comes from the original pre-fix run, made before the harness had these flags, not from `run.py base`.
Results: `webcam_eval_fixed.json`; `webcam_eval_base.json` holds the pre-fix run with per-frame features, used by `variants.py`.
