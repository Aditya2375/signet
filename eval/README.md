# Browser pipeline check

Needs: WLASL metadata, downloadable test clips (about 61 of 258 still work), Chrome, Playwright.
1. Decode each clip: `ffmpeg -i clip.mp4 -vf fps=30,scale=-2:540 -q:v 3 frames/<id>/%04d.jpg`
2. `python3 run.py fixed` serves the repo and runs `harness.html` per clip.
3. `python3 score.py fixed` prints top-1, top-5 and tape accuracy.
`variants.py` compares input encodings offline from saved landmarks. The paths in the scripts point at /tmp; edit them for your machine.
Results: `webcam_eval_fixed.json`.
