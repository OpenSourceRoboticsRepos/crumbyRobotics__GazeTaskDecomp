# CLAUDE.md

## What this is
Code of "Gaze-Guided Task Decomposition for Imitation Learning in Robotic Manipulation" (IROS 2025): one
notebook, `task_decomp.ipynb`. It splits teleoperated demonstrations into sub-tasks where the operator's gaze jumps.
No training; only inference with a pretrained CLIP (open_clip ViT-B-32, laion2b_s34b_b79k).

## Method (notebook cells)
- 8: parameters (window 20, thresholds 50 px and 0.04, minimum segment 30 steps, crop 256 px of 1280; 10 Hz data)
- 10: gaze -> running median over t-20..t+20 -> crops around the gaze -> CLIP features; 11: change scores
- 14: a cut where both scores exceed their thresholds, then removal of cuts that are too close
- 18: number of sub-tasks = most frequent count; 20: thresholds moved in 1 % steps until each demo has that count
- 22 writes `change_steps` INTO the .h5 files; 24 displays them

## Docker (replication files)
- `Dockerfile`: Python 3.10, torch 2.3.0 cu118, CLIP weights (MIT) inside. Runs offline.
- `docker/nb.py` runs notebook cells unmodified; `docker/run_notebook.py` the notebook on the .h5 files (read only,
  cells 2, 22 and 24 skipped); `docker/own.py` an independent implementation; `docker/analyse.py` ablations, sweeps and
  synthetic gaze; `docker/demo.py` the default demo, on `docker/signals.npz` (change scores and cuts only; no images, no raw gaze).

    docker build -t gazetaskdecomp:demo .
    docker run --rm --init --network none gazetaskdecomp:demo

The recordings (7 GB, link in README.md) are not included.
